"""Prepare an exposed, static-photo, two-question visual reuse panel."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_repair.common import ROOT, read, save, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
HISTORY = OUTPUTS / "rres_uniform18_same_pixel/run_20261124"
PLAN = OUTPUTS / "rres_budget_replay/shared_pair_plan_20261127"
RUN = OUTPUTS / "rres_budget_replay/shared_pair_20261127_v2"
SALT = "rres-shared-two-question-20261127"
NATIVE, HIGH = "rres20", "uniform118"
BASELINE, SHARED = "question_uniform118_cached", "shared_uniform118"
ARMS = (BASELINE, SHARED)
COUNTS = {"mixed": 48, "both_readout": 8, "both_native": 8}
TIMING_COUNTS = {"mixed": 12, "both_readout": 2, "both_native": 2}
EXPECTED = {"gate": 8, "gate_reference": 4, "warmup": 2, "qa": 128, "timing": 64}


def rank(category, key):
    return sha256(f"{SALT}/{category}/{key}".encode()).digest(), key


def frozen_history():
    freeze = HISTORY / "freeze.json"
    sources = [HISTORY / "data" / name for name in ("manifest.json", "geometry.json", "targets_private.json")]
    entries = {row["path"]: row["sha256"] for row in read(freeze)["files"] if not row.get("verified_weight_stat")}
    inputs = {str(path): sha(path) for path in sources}
    if any(entries[path] != checksum for path, checksum in inputs.items()):
        raise ValueError("A frozen exposed source roster, geometry or annotation changed")
    return sources, inputs | {str(freeze): sha(freeze)}


def frozen_question(row):
    return {key: row[key] for key in ("id", "question", "prompt")} | {
        "stock_action": HIGH if question_hints(row["question"])["text_readout"] else NATIVE}


def source_pairs(manifest, geometry):
    groups = defaultdict(list)
    for row in manifest["items"]:
        groups[row["parent"]].append(row)
    roster = defaultdict(list)
    for parent, rows in groups.items():
        if len(rows) != 2 or rows[0]["question"] == rows[1]["question"]:
            continue
        a, b = sorted(rows, key=lambda row: rank("question-order", row["id"]))
        if any(a[key] != b[key] for key in ("image_path", "image_sha256", "pixel_sha256", "source_wh", "dataset")):
            raise ValueError(f"A repeated question parent does not share the same source raster: {parent}")
        if geometry[a["id"]] != geometry[b["id"]]:
            raise ValueError(f"Stock geometry is question-specific for a repeated photo: {parent}")
        menus = {action: geometry[a["id"]][tag] for action, tag in ((NATIVE, "A"), (HIGH, "C"))}
        questions = [frozen_question(row) for row in (a, b)]
        stock = {row["stock_action"] for row in questions}
        if len(stock) == 2:
            if menus[NATIVE]["grid"] == menus[HIGH]["grid"]:
                continue
            stratum = "mixed"
        else:
            stratum = "both_readout" if stock == {HIGH} else "both_native"
        roster[stratum].append({key: a[key] for key in ("parent", "dataset", "image_path", "image_sha256", "source_wh")}
                               | {"id": parent, "stratum": stratum, "geometry": menus, "questions": questions})
    return roster


def order_arms(pair_ids, repeat=0):
    return {uid: list(ARMS if (index + repeat) % 2 == 0 else ARMS[::-1]) for index, uid in enumerate(pair_ids)}


def build(run):
    data = run / "data"
    if data.exists():
        raise FileExistsError(f"Preserving prior pair enrollment: {data}")
    (manifest_path, geometry_path, label_path), sources = frozen_history()
    pool = source_pairs(read(manifest_path), read(geometry_path))
    picked = {name: sorted(pool[name], key=lambda row: rank(name, row["id"]))[:count]
              for name, count in COUNTS.items()}
    if {name: len(rows) for name, rows in picked.items()} != COUNTS:
        raise ValueError("The prior stock study does not provide 64 frozen two-question parents")
    qa = sorted([row for rows in picked.values() for row in rows], key=lambda row: rank("qa", row["id"]))
    qa_ids = {row["id"] for row in qa}
    timing = sorted([row for name, count in TIMING_COUNTS.items()
                     for row in sorted(picked[name], key=lambda row: rank("timing", row["id"]))[:count]],
                    key=lambda row: rank("timing-order", row["id"]))
    spare = {name: [row for row in sorted(rows, key=lambda row: rank("gate", row["id"])) if row["id"] not in qa_ids]
             for name, rows in pool.items()}
    mixed = [row | {"questions": sorted(row["questions"], key=lambda q: q["stock_action"] != first)}
             for row, first in zip(spare["mixed"][:2], (NATIVE, HIGH), strict=True)]
    gates = [*mixed, spare["both_readout"][0], spare["both_native"][0]]
    items = [row | {"role": role} for role, rows in (("mechanism", qa), ("gate", gates)) for row in rows]
    if len({row["image_sha256"] for row in items}) != 68 or len({row["id"] for row in items}) != 68:
        raise ValueError("Primary and gate photos must be distinct frozen parents")
    for row in items:
        if sha(row["image_path"]) != row["image_sha256"]:
            raise ValueError(f"An exposed input changed: {row['id']}")
    labels = read(label_path)["targets"]
    targets = {question["id"]: {"answers": labels[question["id"]]["answers"]}
               for row in qa for question in row["questions"]}
    if len(targets) != 128 or any(len(row["answers"]) != 10 for row in targets.values()):
        raise ValueError("Each of the 128 prior QA questions requires ten official answers")
    gate_ids, quality_ids, timing_ids = ([row["id"] for row in rows] for rows in (gates, qa, timing))
    save(data / "targets_private.json", {"targets": targets})
    save(data / "schedule.json", {"gates": gate_ids, "qa": quality_ids, "timing": timing_ids,
                                  "qa_arms": order_arms(quality_ids),
                                  "timing_arms": [order_arms(timing_ids, repeat) for repeat in range(2)],
                                  "expected_counts": EXPECTED})
    save(data / "selection_audit.json", {"selection_salt": SALT, "source_sha256": sources,
                                         "eligible_exposed_parent_counts": {key: len(rows) for key, rows in pool.items()},
                                         "labels_loaded_after_selection": True,
                                         "scope": "Only historically exposed static photos with both official questions provided at start"})
    save(data / "manifest.json", {"items": items, "counts": COUNTS, "gates": gate_ids, "timing": timing_ids})
    print("Prepared 64 exposed photos, 4 separate gates and a stratified 16-photo paired timing subset", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PLAN)
    build(parser.parse_args().run_dir.resolve())
