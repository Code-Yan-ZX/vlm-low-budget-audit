"""Check native input geometry and freeze the bounded experiment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import sys

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha

from .experiment import ACTIONS, TIMED_ARMS, TIMING_REPEATS, geometry, ordered


PRIOR = ROOT / "Qwen_vl/outputs/rres_repair/run_20261119"
REGION = ROOT / "Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2"
FIELD = ROOT / "Qwen_vl/outputs/rres_field_readout/run_20261120_v3"
PRIOR_CONTRACT = "0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7"
DOC = "rres_resolution_routing_prereg_20261120.md"


def qualify(items):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    checks = {}
    for item in items:
        checks[item["id"]] = {}
        for arm, value in geometry(smart_resize, item["source_wh"]).items():
            pixels = value["pixels"]
            messages = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + item["image_path"],
                 "min_pixels": pixels, "max_pixels": pixels},
                {"type": "text", "text": item["prompt"]}]}]
            images, videos = process_vision_info([messages])
            rendered = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            encoded = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
            thw = encoded.image_grid_thw.tolist()[0]
            w, h = value["wh"]
            if list(images[0].size) != [w, h] or thw != [1, h // 14, w // 14]:
                raise RuntimeError(f"Stock grid differs from routing grid for {item['id']}/{arm}")
            checks[item["id"]][arm] = thw
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU qualification unexpectedly initialized CUDA")
    return checks


def panel_for(items):
    by_role = defaultdict(list)
    parent_roles = defaultdict(list)
    public = {"id", "parent", "dataset", "image_path", "source_wh", "prompt", "question", "role"}
    for x in items:
        if set(x) != public:
            raise ValueError("Unexpected fields in public manifest")
        by_role[x["role"]].append(x["id"])
        parent_roles[x["parent"]].append(x["role"])
    counts = Counter(x["role"] for x in items)
    pair_count = counts["pair_reader"]
    expected_roles = {"confirm": 320, "dev": 24, "transfer": 64,
                      "pair_reader": pair_count, "pair_layout": pair_count}
    if (counts != expected_roles or not 6 <= pair_count <= 48
            or len({x["id"] for x in items}) != len(items)):
        raise ValueError(f"Unexpected panel coverage {counts}")
    if any(len(roles) != 1 and sorted(roles) != ["pair_layout", "pair_reader"] for roles in parent_roles.values()):
        raise ValueError("Unexpected overlap among dataset roles")
    if sum(len(roles) == 2 for roles in parent_roles.values()) != pair_count:
        raise ValueError("Paired groups lack their matching question")
    by_parent = defaultdict(list)
    for x in items:
        if x["role"].startswith("pair_"):
            by_parent[x["parent"]].append(x["id"])
    pair_time = [i for p in ordered(by_parent, "timing-pairs")[:6] for i in by_parent[p]]
    timing = ordered(by_role["confirm"], "timing-text")[:32] + ordered(by_role["transfer"], "timing-chart")[:12] + pair_time
    gates = [ordered(by_role[role], "gates-" + role)[0] for role in ("dev", "pair_reader", "transfer")]
    main = ordered([x["id"] for x in items if x["role"] != "dev"], "main")
    return {"items": items, "main": main, "dev": ordered(by_role["dev"], "dev"), "timing": timing,
            "gates": gates, "post_load_seconds": 1650, "hard_seconds": 2150,
            "expected": {"gate": len(gates) * 3, "qa": len(main) * len(ACTIONS),
                         "timing": len(timing) * len(TIMED_ARMS) * TIMING_REPEATS,
                         "warmup": len(TIMED_ARMS)}}


def prepare(run):
    run = run.resolve()
    if (run / "freeze.json").exists() or (run / "launch.json").exists():
        raise FileExistsError("Run already frozen or launched")
    if not (run / "data/lineage.json").is_file():
        raise ValueError("Data preparation has not published lineage")
    panel = panel_for(read(run / "data/manifest.json"))
    gate_ids = set(panel["gates"] + panel["dev"])
    save(run / "cpu_gates.json", qualify([x for x in panel["items"] if x["id"] in gate_ids]))
    save(run / "panel.json", panel)

    from .report import OLD_SCORES
    from .selector import selector_dependency_files

    source = ROOT / "Qwen_vl/scripts/rres_resolution_routing"
    copied = []
    for original in [*source.glob("*.py"), ROOT / "docs" / DOC, ROOT / "docs/RESEARCH_CURRENT.md"]:
        destination = run / "snapshot" / original.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
        copied.append(destination)
    inherited = sha(PRIOR / "freeze.json")
    if inherited != PRIOR_CONTRACT:
        raise ValueError("Inherited frozen runtime contract changed")
    entries = {
        entry["path"]: entry for entry in read(PRIOR / "freeze.json")["files"]
        if Path(entry["path"]).is_relative_to(PRIOR / "snapshot/Qwen_vl")
        or Path(entry["path"]).is_relative_to(UPSTREAM)
        or Path(entry["path"]).is_relative_to(MODEL)
        or ("site-packages/vlmeval/" in entry["path"]
            and entry["path"].endswith(("vqa_eval.py", "misc.py", "matching_util.py",
                                        "multiple_choice.py", "image_mcq.py", "image_vqa.py")))
    }
    files = set(copied + [PRIOR / "freeze.json", run / "panel.json", run / "cpu_gates.json", OLD_SCORES])
    files.update((run / "data").glob("*.json"))
    files.update(Path(x["image_path"]) for x in panel["items"])
    files.update(selector_dependency_files())
    files.update((REGION / "snapshot/Qwen_vl/scripts/rres_region_retrieval").glob("*.py"))
    entries.update({str(p): {"path": str(p), "sha256": sha(p)} for p in files})
    save(run / "freeze.json", {"schema": 1, "files": [entries[k] for k in sorted(entries)],
                               "prior_runtime_contract_sha256": inherited})
    print({"files": len(entries), "freeze_sha256": sha(run / "freeze.json"), "expected": panel["expected"]})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    prepare(parser.parse_args().run)
