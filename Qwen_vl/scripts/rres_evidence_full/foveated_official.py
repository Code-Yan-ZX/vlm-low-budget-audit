"""Single-GPU transfer of Han et al.'s released merger and selector training.

Run each stage as a separate process. Both learned modules use the author's
objectives. The training roster uses two local official TRAIN splits, with a
shorter warmup and SDPA. All nine spatial interventions use real generations.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image


PROJECT = Path("/media/disk2/YZX/research/EADP")
BASE = PROJECT / "Qwen_vl/outputs/rres_evidence_full"
ASSETS = BASE / "assets/Foveated-Compression"
SOURCE = PROJECT / "Qwen_vl/outputs/rres_repair/run_20261119/data"
MODEL = Path("/data/models/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/"
             "snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5")
REVISION = "d3feaa6701f8b4ab815e8fcbc81f2bcfc28bc1c6"
TRAIN_TASKS = {"TextVQA_TRAIN": "train_textvqa", "ChartQA_TRAIN": "train_chartqa"}


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def author_imports(repo):
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Unexpected author revision {revision}")
    if subprocess.check_output(["git", "-C", repo, "status", "--porcelain",
                                "--untracked-files=no"], text=True).strip():
        raise RuntimeError("Modified files in the author checkout")
    sys.path.insert(0, str(repo.resolve()))
    import config
    if Path(config.__file__).resolve().parent != repo.resolve():
        raise RuntimeError("Author imports require a dedicated interpreter")
    return config


def training_plan(count):
    train = read(SOURCE / "train_manifest.json")["splits"]["fit"]
    targets = read(SOURCE / "train_targets_private.json")["targets"]
    evaluation = read(SOURCE / "manifest.json")["items"]
    eval_files = {x["image_sha256"] for x in evaluation}
    eval_rgb = {x["pixel_sha256"] for x in evaluation}
    items = []
    for domain, task in TRAIN_TASKS.items():
        candidates = sorted((r for r in train if r["dataset"] == domain),
                            key=lambda r: hashlib.sha256(("fc64-v1/" + r["id"]).encode()).digest())
        if len(candidates) < count or count < 2:
            raise ValueError("Insufficient distinct training parents")
        for row in candidates[:count]:
            if row["image_sha256"] in eval_files or row["pixel_sha256"] in eval_rgb:
                raise ValueError(f"Training image overlaps an evaluation row: {row['id']}")
            if row["original_split"] != "train" or sha(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError(f"Invalid TRAIN reference {row['id']}")
            items.append({k: row[k] for k in ("id", "dataset", "question", "image_path",
                                                "image_sha256", "pixel_sha256", "parent_id")})
            items[-1].update(name=task + "_" + row["id"], answers=targets[row["id"]]["answers"])
    if len({r["parent_id"] for r in items}) != len(items):
        raise ValueError("Repeated training parents")
    items.sort(key=lambda r: hashlib.sha256(("fc-order/" + r["id"]).encode()).digest())
    return {
        "upstream_commit": REVISION, "model": str(MODEL), "encoder": "sdpa",
        "counts": Counter(r["dataset"] for r in items), "items": items,
        "merger": {"epochs": 1, "grad_accum": 1, "warmup_steps": 8, "max_visual_tokens": 900},
        "selector": {"epochs": 4, "warmup_steps": 8}, "label_max_visual_tokens": 1600,
        "source_sha": {name: sha(SOURCE / name) for name in
                       ("train_manifest.json", "train_targets_private.json", "manifest.json")},
    }


def load_items(rows):
    items = []
    for row in rows:
        path = Path(row["image_path"])
        if sha(path) != row["image_sha256"]:
            raise ValueError(f"Changed image {path}")
        with Image.open(path) as im:
            rgb = im.convert("RGB")
        items.append((row["name"], rgb, row["question"], row["answers"]))
    return items


def backbone(device):
    from models.qwen2_5_vl import load_qwen2_5_vl

    mw = load_qwen2_5_vl(device=device, pretrained=str(MODEL), attn_implementation="sdpa")
    mw.model.eval().requires_grad_(False)
    return mw


def train(stage, out, protocol, config, device):
    from data import teacher_cache
    from data.selector_labels import load_winner_sets
    from evaluation.interventions import label_cells
    from models import foveated_merger as fm
    from models.token_injection import TokenInjector
    from training.train_merger import train_merger
    from training.train_selector import train_selector

    import torch
    config.seed_everything(42)
    items = load_items(protocol["items"])
    merger_cfg = {**config.MERGER_TRAIN, **protocol["merger"]}
    selector_cfg = {**config.SELECTOR_TRAIN, **protocol["selector"]}
    teacher_file = out / "teacher.npz"
    merger_file = out / "merger.pt"
    label_file = out / "labels.json"
    selector_file = out / "selector.pt"
    dependencies = {"teacher": [], "merger": ["teacher"], "labels": ["merger"],
                    "selector": ["merger", "labels"]}
    for dep in dependencies[stage]:
        receipt = read(out / (dep + ".complete.json"))
        if receipt["protocol_sha256"] != sha(out / "training.json"):
            raise RuntimeError(f"Protocol changed after stage {dep}")
        for name, digest in receipt["artifacts"].items():
            if sha(out / name) != digest:
                raise RuntimeError(f"Changed dependency {name}")
    mw = backbone(device)
    note = {}
    if stage == "teacher":
        teacher_cache.dump(mw, items, str(teacher_file), merger_cfg["teacher_topk"],
                           merger_cfg["max_visual_tokens"], config.MERGER["merge"],
                           checkpoint_every=8)
        if len(teacher_cache.TeacherCache(str(teacher_file))) != len(items):
            raise RuntimeError("Incomplete teacher cache")
        artifact = teacher_file
    elif stage == "merger":
        cache = teacher_cache.TeacherCache(str(teacher_file))
        with torch.inference_mode(False), torch.enable_grad():
            trained = train_merger(mw, items, cache, str(merger_file), cfg=merger_cfg,
                                   log_every=4, save_every=len(items))
        if not trained.head.weight.isfinite().all() or not trained.head.weight.count_nonzero():
            raise RuntimeError("Merger head failed to learn a finite nonzero update")
        note = {"updates": len(items) // merger_cfg["grad_accum"]}
        artifact = merger_file
    elif stage == "labels":
        merger = fm.load(str(merger_file)).to(device).eval()
        injector = TokenInjector(mw.model.model.visual, capture_patch=True)
        with torch.inference_mode():
            records = label_cells(mw, injector, merger, items, str(label_file),
                                  checkpoint_every=1, max_visual_tokens=protocol["label_max_visual_tokens"])
        if {r["name"] for r in records} != {it[0] for it in items} or any(
                len(r["cell_answers"]) != 9 or len(r["cell_scores"]) != 9 for r in records):
            raise RuntimeError("Incomplete nine-cell interventions")
        note = {"generations": 9 * len(items)}
        artifact = label_file
    else:
        labels = load_winner_sets(str(label_file))
        if len(labels) < 2:
            raise RuntimeError("Fewer than two informative training images")
        merger = fm.load(str(merger_file))
        with torch.inference_mode(False), torch.enable_grad():
            selector = train_selector(mw, merger, items, labels, str(selector_file),
                                      cfg=selector_cfg, seed=42, log_every=5)
        if not selector.mlp[-1].weight.isfinite().all() or not selector.mlp[-1].weight.count_nonzero():
            raise RuntimeError("Selector readout failed to learn a finite nonzero update")
        note = {"informative_items_before_image_split": len(labels)}
        artifact = selector_file
    save(out / (stage + ".complete.json"), {
        "stage": stage, "protocol_sha256": sha(out / "training.json"),
        "artifacts": {artifact.name: sha(artifact)}, **note,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "teacher", "merger", "labels", "selector"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=ASSETS)
    parser.add_argument("--per-domain", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    config = author_imports(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "training.json"
    if args.stage == "prepare":
        plan = training_plan(args.per_domain)
        if path.exists() and read(path) != plan:
            raise FileExistsError(f"Different protocol already bound to {path}")
        if not path.exists():
            save(path, plan)
        return
    if (args.out / (args.stage + ".complete.json")).exists():
        raise FileExistsError(f"Completed stage {args.stage}")
    train(args.stage, args.out, read(path), config, args.device)


if __name__ == "__main__":
    main()
