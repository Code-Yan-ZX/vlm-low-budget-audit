"""Freeze, replay, and run the independent four-arm VizWiz transfer."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.operational_launch import ARMS


PREP = OUTPUT / "cpu_vizwiz_transfer_20261202"
RUN = OUTPUT / "vizwiz_transfer_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_vizwiz_transfer_design_20261202.md"
RUNTIME_REFERENCE = OUTPUT / "operational_confirm_20261202/runtime.json"
METRIC_SOURCE = OUTPUT / "cpu_vizwiz_transfer_metric_20261202/vqaEval.py"
METRIC_SHA = "d26ef7ac2db06351444c3531f8d95fd9c454423fbcb9fd5dd984f12281146694"
COUNTS = {"gate": 8, "qa": 256, "timing": 96}
SECONDS = 1200


def ranking(items, purpose):
    return sorted(items, key=lambda item: sha256(
        f"rres-vizwiz-transfer-20261202/{purpose}/{item['id']}".encode()).hexdigest())


def native_budget(item):
    return item["arms"]["native"]["actual_visual_k"]


def make_panel(run, manifest, items):
    if not len(items) == len({item["id"] for item in items}) == len({item["parent"] for item in items}) == 64:
        raise ValueError("Expected 64 independently reviewed VizWiz parents")
    for item in items:
        arms = item["arms"]
        if set(arms) != set(ARMS) or len(item["answers"]) != 10:
            raise ValueError(f"VizWiz four-arm or answer contract differs for {item['id']}")
        native, uniform, low, original = (arms[arm]["actual_visual_k"] for arm in ARMS)
        if (native not in {234, 266, 494} or uniform <= native or low != original or not 0 <= native - low <= 3
                or arms[ARMS[2]]["grid_thw"] != arms[ARMS[3]]["grid_thw"]
                or arms[ARMS[2]]["grid_thw"][1] != [1, 8, 8]
                or arms[ARMS[2]]["views"][0] != arms[ARMS[3]]["views"][0]):
            raise ValueError(f"VizWiz matched crop and unconditional whole control differ for {item['id']}")
    groups = [[item for item in items if (native_budget(item) < 400) == low] for low in (True, False)]
    gates = [ranking(group, "gate")[0]["id"] for group in groups if group]
    timing = [item["id"] for group in groups for item in ranking(group, "timing")[:6]]
    gates += [item["id"] for item in ranking(items, "gate") if item["id"] not in gates][:2 - len(gates)]
    timing += [item["id"] for item in ranking(items, "timing") if item["id"] not in timing][:12 - len(timing)]
    panel = {"manifest_sha256": sha(manifest), "independent": True, "counts": COUNTS,
             "gate_ids": gates, "timing_ids": timing, "timing_repeats": 2,
             "native_budget_counts": dict(Counter(str(native_budget(item)) for item in items)),
             "whole_plus18_policy": "unconditional"}
    save(run / "panel.json", panel)
    return panel


def freeze(run, prep, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    preparation = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Frozen model and runtime reference changed")
    if sha(METRIC_SOURCE) != METRIC_SHA:
        raise ValueError("The pinned official VizWiz evaluation source changed")
    manifest = prep / "manifest.json"
    data = read(manifest)
    if (data["outcome_exposure"] != "previously_unanswered_in_project" or
            data["review_receipt_sha256"] != sha(prep / "review_receipt.json")):
        raise ValueError("Expected the outcome-blind VizWiz review receipt")
    panel = make_panel(run, manifest, data["items"])
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != panel["manifest_sha256"]
            or receipt["panel_sha256"] != sha(run / "panel.json") or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["gpu_requests"] != 0 or receipt["independent"] is not True or receipt["expected_counts"] != COUNTS):
        raise ValueError("The pinned original VizWiz JPEGs failed four-arm CPU replay")
    stage = run / "stage.json"
    save(stage, {"scope": "independent human-grounded VizWiz TRAIN transfer", "training": False,
                 "manifest_sha256": panel["manifest_sha256"], "preparation_freeze_sha256": preparation,
                 "review_receipt_sha256": data["review_receipt_sha256"], "post_load_seconds": SECONDS,
                 "independent": True, "counts": COUNTS, "whole_plus18_policy": "unconditional"})
    paths = {prep / "freeze.json", REFERENCE / "freeze.json", RUNTIME_REFERENCE, METRIC_SOURCE, METRIC_SOURCE.with_name("source.json"),
             preflight, stage, run / "panel.json"}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"vizwiz_transfer_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Frozen checkpoint shards are missing from the reference identity")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run, prep = args.run_dir.resolve(), args.prep_dir.resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or prep.parent != OUTPUT or not prep.name.startswith("cpu_"):
        parser.error(f"Use separate preparation and run directories under {OUTPUT}")
    manifest = prep / "manifest.json"
    common = ["--manifest", str(manifest), "--run-dir", str(run), "--panel", str(run / "panel.json")]
    worker = [*BASE, f"scripts.{PACKAGE}.vizwiz_transfer_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.vizwiz_transfer_report", *common, "--metric-source", str(METRIC_SOURCE)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if (stage["manifest_sha256"] != sha(manifest) or stage["preparation_freeze_sha256"] != verify_freeze(prep)
                or stage["counts"] != COUNTS or stage["whole_plus18_policy"] != "unconditional"):
            raise ValueError("The selected inputs differ from the frozen VizWiz run")
    else:
        digest = freeze(run, prep, worker)
    print(f"Frozen independent VizWiz transfer {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "VizWiz source-detail transfer", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
