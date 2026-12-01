"""Freeze a same-pixel replay of the historical R-res and +18% TextVQA comparison."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import ROOT, read, save, sha, status, verify_freeze


PRIOR = ROOT / "Qwen_vl/outputs/rres_shallow_dense/run_20261124"
RUN = ROOT / "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124"
PREREG = ROOT / "docs/rres_uniform18_same_pixel_prereg_20261124.md"
PYTHON = ROOT.parent / "envs/hawk_cvpr2026/bin/python"
PIN = {
    "freeze.json": "596458ff71548de60a102db1f9cf3dc2e04432e8fb1d484d09f52305fa214816",
    "analysis/scores.jsonl": "e9e2201496f57198a5204d4177465c920b259652c4aea8fbdd441bf5ff434c94",
    "requests.sqlite": "8d81b54d75b516d05b4246a3d2c1329a6371aa4e1a015ac062fa845c15f2dc54",
    "data/latency_choice.json": "11eb146136bedc4a2484b72a815db84d308feadf4fafdd6a75a53e8662536306",
}
TEXT = "TextVQA_VAL"
EPS = 1e-9
SALT = "rres-uniform18-same-pixel-20261124"
FIELDS = ("text", "output_token_ids", "raw_generated_ids", "input_ids_sha256", "rendered_prompt", "prompt",
          "image_grid_thw", "actual_keep_tokens", "initial_visual_tokens", "original_prompt_tokens",
          "source_image_size", "min_pixels", "max_pixels", "seed", "truncated", "pixel_values_shape")


def require_hash(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Frozen dependency changed: {path}")


def order(ids, role):
    return sorted(ids, key=lambda uid: hashlib.sha256(f"{SALT}/{role}/{uid}".encode()).digest())


def known_files():
    for name, digest in PIN.items():
        require_hash(PRIOR / name, digest)
    frozen = {Path(entry["path"]): entry for entry in read(PRIOR / "freeze.json")["files"]}
    for name in ("panel.json", "data/manifest.json", "data/geometry.json", "data/reference_index.json",
                 "data/targets_private.json", "data/source_sizes.json"):
        path = PRIOR / name
        require_hash(path, frozen[path]["sha256"])
    choice = read(PRIOR / "data/latency_choice.json")
    if (choice["arm"], choice["resize_arm"], choice["factor"]) != ("uniform_matched", "uniform118", 1.18):
        raise ValueError("Prior formal +18% comparator changed")
    return frozen


def load_ledger(path, arms, items):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Historical ledger has pending WAL: {path}")
    records = {arm: {} for arm in arms}
    placeholders = ",".join("?" for _ in arms)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        sql = ("SELECT record_id,id,parent,arm,cap,repeat,payload_json FROM records "
               f"WHERE kind='qa' AND dataset=? AND arm IN ({placeholders})")
        for record_id, uid, parent, arm, cap, repeat, payload in db.execute(sql, (TEXT, *arms)):
            row = json.loads(payload)
            item = items[uid]
            if (cap != 2048 or repeat != 0 or parent != item["parent"] or row["status"] != "complete"
                    or row["force_length"] or row["truncated"] or row["prompt"] != item["prompt"]
                    or row["image_path"] != item["image_path"] or uid in records[arm]
                    or not all(row["runtime_integrity"].values()) or not row["output_token_ids"]):
                raise ValueError(f"Historical request mismatch: {uid}/{arm}")
            compact = {key: row[key] for key in FIELDS}
            compact.update(record_id=record_id, payload_sha256=hashlib.sha256(payload.encode()).hexdigest())
            if "view" in row:
                view = row["view"]
                if (view["low_rgb_sha256"] != view["delivered_sha256"] or view["low_size"] != view["delivered_size"]
                        or view["requested_pixels"] != row["max_pixels"] or view["vision_calls"] != 1):
                    raise ValueError(f"Prior R-res input view differs: {uid}/{arm}")
                compact.update(rgb_sha256=view["low_rgb_sha256"], delivered_size=view["low_size"])
            records[arm][uid] = compact
    if any(rows.keys() != items.keys() for rows in records.values()):
        raise ValueError("Incomplete historical request coverage")
    return records


def combine(items, labels, baseline, recent, scoring):
    prior_geometry = read(PRIOR / "data/geometry.json")
    sizes = read(PRIOR / "data/source_sizes.json")
    metrics = official_metrics()
    geometry, references = {}, {}
    for uid, item in items.items():
        a, c = baseline[uid], recent["uniform_matched"][uid]
        witness = recent["shallow_dense"][uid]
        original = scoring[uid]
        plan_a = prior_geometry[uid]["rres20"]
        if (original["parent"] != item["parent"] or original["dataset"] != TEXT
                or a["source_image_size"] != c["source_image_size"] or sizes[uid] != a["source_image_size"]
                or a["rendered_prompt"] != c["rendered_prompt"] or a["seed"] != c["seed"]
                or a["input_ids_sha256"] != witness["input_ids_sha256"]
                or a["image_grid_thw"] != witness["image_grid_thw"]):
            raise ValueError(f"Historical ancestor/canvas mismatch: {uid}")
        a.update(rgb_sha256=witness["rgb_sha256"], delivered_size=witness["delivered_size"],
                 rgb_witness_record_id=witness["record_id"])
        grid_c = c["image_grid_thw"][0]
        expected_c_pixels = math.ceil((plan_a["pixels"] // 784) * 1.18) * 784
        plan_c = {"grid": grid_c, "pixels": expected_c_pixels, "tokens": grid_c[1]*grid_c[2]//4}
        geometry[uid] = {"A": plan_a, "C": plan_c}
        references[uid] = {"A": a, "C": c}
        for label, arm, row, plan in (("A", "rres20", a, plan_a), ("C", "uniform_matched", c, plan_c)):
            _, h, w = plan["grid"]
            score = metrics.score(TEXT, row["text"], labels[uid])["raw_score"]
            if (row["image_grid_thw"] != [plan["grid"]] or h%2 or w%2 or h*w//4 != plan["tokens"]
                    or row["actual_keep_tokens"] != plan["tokens"] or row["initial_visual_tokens"] != plan["tokens"]
                    or row["min_pixels"] != plan["pixels"] or row["max_pixels"] != plan["pixels"]
                    or row["delivered_size"] != [w*14,h*14] or row["text"] != original["predictions"][arm]
                    or row["output_token_ids"] != original["output_ids"][arm]
                    or row["actual_keep_tokens"] != original["visual_tokens"][arm]
                    or row["image_grid_thw"] != original["grids"][arm]
                    or abs(score-original["scores"][arm]) > EPS):
                raise ValueError(f"Baseline score or geometry mismatch: {uid}/{label}")
            row["score"] = score
        for label, arm in (("U106", "uniform106"), ("U112", "uniform112")):
            references[uid][label] = {"text": original["predictions"][arm], "score": original["scores"][arm],
                                      "output_token_ids": original["output_ids"][arm]}
        item.update(A_grid=plan_a["grid"], C_grid=plan_c["grid"], A_pixels=plan_a["pixels"],
                    C_pixels=plan_c["pixels"], source_wh=sizes[uid])
    return references, geometry


def make_panel(items, refs):
    gains, losses, flat = [], [], []
    strict = []
    for uid, pair in refs.items():
        a, c = pair["A"]["score"], pair["C"]["score"]
        delta = c - a
        if delta > EPS:
            gains.append(uid)
        elif delta < -EPS:
            losses.append(uid)
        else:
            flat.append(uid)
        if {a,c} == {0.,1.}:
            strict.append(uid)
    changed_parents = {items[uid]["parent"] for uid in gains+losses}
    by_parent = {}
    for uid in order(flat, "flat-question"):
        parent = items[uid]["parent"]
        if parent not in changed_parents:
            by_parent.setdefault(parent, uid)
    flat_sample = [by_parent[parent] for parent in order(by_parent, "flat-parent")[:192]]
    if len(flat_sample) != 192:
        raise ValueError("Too few eligible distinct flat parents")
    groups = {"gain": sorted(gains), "loss": sorted(losses), "flat": flat_sample}
    prior_timing = [uid for uid in read(PRIOR / "panel.json")["timing"] if uid in items]
    if len(prior_timing) != 24 or len({items[uid]["parent"] for uid in prior_timing}) != 24:
        raise ValueError("Expected 24 prior TextVQA timing parents")
    def timing_rank(uid):
        salt = "rres-shallow-supplement-20261124/supplement-timing"
        return hashlib.sha256(f"{salt}/{items[uid]['parent']}/{uid}".encode()).digest()
    timing = sorted(prior_timing, key=timing_rank)[:12]
    gains_set, losses_set = set(gains), set(losses)
    strict_gain = [uid for uid in strict if uid in gains_set]
    strict_loss = [uid for uid in strict if uid in losses_set]
    gates = [max(sorted(items), key=lambda uid: refs[uid]["C"]["actual_keep_tokens"])]
    for candidates, role in ((strict_gain, "gate-gain"), (strict_loss, "gate-loss"), (flat_sample, "gate-flat")):
        gates.append(next(uid for uid in order(candidates, role) if items[uid]["parent"]
                          not in {items[g]["parent"] for g in gates}))
    return {"groups": groups, "main": order(gains+losses+flat_sample, "main"), "nearest_ids": sorted(strict),
            "timing": timing, "gates": gates}, {
                "all_flat_questions": len(flat), "all_score_change_parents": len(changed_parents),
                "eligible_flat_questions": sum(items[uid]["parent"] not in changed_parents for uid in flat),
                "eligible_flat_parents": len(by_parent),
                "strict_gain": len(strict_gain), "strict_loss": len(strict_loss),
            }


def raster_check(item, pair):
    with Image.open(item["image_path"]) as source:
        if source.mode == "RGBA":
            rgb = Image.new("RGB", source.size, (255,255,255))
            rgb.paste(source, mask=source.getchannel("A"))
        else:
            rgb = source.convert("RGB")
    low = rgb.resize(tuple(pair["A"]["delivered_size"]), Image.Resampling.BICUBIC)
    high = rgb.resize(tuple(pair["C"]["delivered_size"]), Image.Resampling.BICUBIC)
    if (hashlib.sha256(low.tobytes()).hexdigest() != pair["A"]["rgb_sha256"]
            or hashlib.sha256(high.tobytes()).hexdigest() != pair["C"]["rgb_sha256"]):
        raise ValueError(f"Direct R-res/+18 views differ from frozen RGB: {item['id']}")
    return {mode: hashlib.sha256(low.resize(high.size, kernel).tobytes()).hexdigest()
            for mode,kernel in (("B",Image.Resampling.BICUBIC), ("N",Image.Resampling.NEAREST))}


def prepare_data(run, frozen):
    items = {item["id"]: item for item in read(PRIOR/"data/manifest.json")["items"] if item["dataset"] == TEXT}
    labels = read(PRIOR/"data/targets_private.json")["targets"]
    with (PRIOR/"analysis/scores.jsonl").open(encoding="utf-8") as stream:
        scored = {row["id"]: row for row in map(json.loads, stream) if row["dataset"] == TEXT}
    if len(items) != 5000 or scored.keys() != items.keys():
        raise ValueError("Prior full TextVQA roster or scores differ")
    index = read(PRIOR/"data/reference_index.json")
    ledger = Path(index["raw_ledgers"]["rres20"])
    require_hash(ledger, frozen[ledger]["sha256"])
    baseline = load_ledger(ledger, ("rres20",), items)["rres20"]
    recent = load_ledger(PRIOR/"requests.sqlite", ("shallow_dense","uniform_matched"), items)
    refs, geometry = combine(items, labels, baseline, recent, scored)
    panel, coverage = make_panel(items, refs)
    selected = sorted(set(panel["main"]+panel["timing"]+panel["gates"]))
    images, rgb_by_path = {}, {}
    for uid in selected:
        item = items[uid]
        path = Path(item["image_path"])
        if path not in images:
            images[path] = item["image_sha256"]
            require_hash(path, images[path])
            rgb_by_path[path] = raster_check(item, refs[uid])
        if frozen[path]["sha256"] != item["image_sha256"]:
            raise ValueError(f"Prior frozen source image mismatch: {uid}")
        refs[uid]["expected_rgb_sha256"] = {"A": refs[uid]["A"]["rgb_sha256"], "C": refs[uid]["C"]["rgb_sha256"],
                                           **rgb_by_path[path]}
    data = run/"data"
    panel.update(items_manifest=str(data/"manifest.json"), targets=str(data/"targets_private.json"),
                 references=str(data/"references.json"))
    with TemporaryDirectory(prefix=".prepare-",dir=run) as scratch:
        staged = Path(scratch)/"data"
        save(staged/"manifest.json", {"items": list(items.values())})
        save(staged/"targets_private.json", {"targets": {uid:labels[uid] for uid in items}})
        save(staged/"geometry.json", geometry)
        save(staged/"references.json", refs)
        if data.exists():
            for path in staged.iterdir():
                require_hash(data/path.name, sha(path))
        else:
            staged.rename(data)
    save(run/"panel.json", panel)
    axes = Counter()
    def direction(a, b):
        return "grow" if b > a else "shrink" if b < a else "equal"
    for plan in geometry.values():
        low, high = plan["A"]["grid"][1:], plan["C"]["grid"][1:]
        axes[f"height_{direction(low[0],high[0])}/width_{direction(low[1],high[1])}"] += 1
    save(run/"cpu_gates.json", {
        "passed": True, "scope": "Previously evaluated full public TextVQA VAL roster",
        "total_pairs_checked": len(refs), "score_epsilon": EPS, "groups": {k:len(v) for k,v in panel["groups"].items()},
        "nearest": len(panel["nearest_ids"]), "selected_roles_union": len(selected), "selected_source_images": len(images),
        "timing": len(panel["timing"]), "gates": len(panel["gates"]),
        "same_grid_full": sum(pair["A"]["image_grid_thw"]==pair["C"]["image_grid_thw"] for pair in refs.values()),
        "full_grid_axis_change_counts": dict(axes),
        "gate_max_low_tokens": max(refs[uid]["A"]["actual_keep_tokens"] for uid in panel["gates"]),
        "gate_max_target_tokens": max(refs[uid]["C"]["actual_keep_tokens"] for uid in panel["gates"]),
        "ledger_rres20": str(ledger), "ledger_plus18_and_rgb_witness": str(PRIOR/"requests.sqlite"), **coverage,
    })
    return images, ledger


def freeze(run, images, ledger, frozen):
    package = Path(__file__).resolve().parent
    current = {p.name:p for p in package.glob("*.py")}
    required = {"prepare.py", "protocol.py", "worker.py", "launch.py", "report.py"}
    if missing := required-current.keys():
        raise FileNotFoundError(f"Incomplete new source: {sorted(missing)}")
    copies = {Path("Qwen_vl/scripts/rres_uniform18_same_pixel")/k:p for k,p in current.items()}
    prior_code = PRIOR / "snapshot/Qwen_vl"
    for path in frozen:
        if path.is_relative_to(prior_code):
            relative = path.relative_to(prior_code)
            if relative.parent == Path("scripts/rres_shallow_dense"):
                continue
            require_hash(path, frozen[path]["sha256"])
            copies[Path("Qwen_vl")/relative] = path
    for nav in (PREREG, ROOT/"docs/RESEARCH_CURRENT.md", ROOT/"AGENTS.md"):
        copies[Path("navigation")/nav.relative_to(ROOT)] = nav
    with TemporaryDirectory(prefix=".snapshot-",dir=run) as scratch:
        staged = Path(scratch)/"snapshot"
        for rel, source in copies.items():
            dst = staged/rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dst)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(staged/"Qwen_vl"),
                   PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
        for module in ("launch","worker","report"):
            command = [str(PYTHON),"-B","-m","scripts.rres_uniform18_same_pixel."+module,"--help"]
            subprocess.run(command, cwd=staged/"Qwen_vl", env=env, check=True, stdout=subprocess.DEVNULL)
        staged.rename(run/"snapshot")
    entries = {p:row for p,row in frozen.items() if p in images or p==ledger or
               (row.get("roles") and row["roles"]!=["full_data"])}
    paths = [run/"snapshot"/rel for rel in copies] + [PRIOR/name for name in PIN]
    paths.extend([run/"panel.json",run/"cpu_gates.json",*(run/"data").iterdir()])
    for path in paths:
        entries[path] = {"path":str(path),"size":path.stat().st_size,"sha256":sha(path)}
    save(run/"freeze.json", {"schema":1,"files":[entries[p] for p in sorted(entries)], "navigation":"snapshot only"})
    digest = verify_freeze(run)
    status(run,"prepared",freeze_sha256=digest,dependencies=len(entries))
    return digest


def prepare(run, data_only=False):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run/"prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if any((run/name).exists() for name in ("freeze.json","snapshot","launch.json","requests.sqlite")):
            raise FileExistsError("Preserving previous execution or freeze")
        frozen = known_files()
        images, ledger = prepare_data(run, frozen)
        return read(run/"cpu_gates.json") if data_only else freeze(run,images,ledger,frozen)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    parser.add_argument("--data-only",action="store_true")
    args = parser.parse_args()
    print(prepare(args.run_dir,args.data_only),flush=True)
