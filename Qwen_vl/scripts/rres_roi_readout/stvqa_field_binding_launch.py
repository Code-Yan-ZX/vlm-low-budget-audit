"""Freeze the same-carrier ST-VQA input and run its six-arm test."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE, RUNTIME_REFERENCE


PREP = OUTPUT / "cpu_stvqa_field_pair_confirm_20261202/admitted"
RUN = OUTPUT / "stvqa_field_binding_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_stvqa_field_binding_20261202.md"
ADJACENT_PROTOCOL = PROTOCOL.with_name("rres_roi_stvqa_field_binding_adjacent_20261202.md")
ADJACENT_PREP = OUTPUT / "cpu_stvqa_field_binding_adjacent_20261202/admitted"
ADJACENT_RUN = OUTPUT / "stvqa_field_binding_adjacent_20261202"
SECONDS = 1800


def entry(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def freeze(run, prep, worker, adjacent):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    prep_pin = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA or sha(METRIC_SOURCE) != METRIC_SHA:
        raise ValueError("Pinned model or official metric changed")
    names = read(METRIC_SOURCE)["files_sha256"]
    metric_paths = {METRIC_SOURCE.parent / name for name in names}
    if any(sha(METRIC_SOURCE.parent / name) != value for name, value in names.items()):
        raise ValueError("An official ST-VQA scoring dependency changed")
    manifest, panel = prep / "manifest.json", run / "panel.json"
    cpu = dict(environment(SOURCE), CUDA_VISIBLE_DEVICES="")
    if not panel.exists():
        subprocess.run([*worker, "--make-panel"], cwd=SOURCE, env=cpu, check=True)
    counts = read(panel)["counts"]
    if counts not in ({"qa": 240, "gate": 12, "timing": 96}, {"qa": 288, "gate": 12, "timing": 96}):
        raise ValueError("The planned 40/48-parent counts changed")
    subprocess.run([*worker, "--preflight"], cwd=SOURCE, env=cpu, check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != sha(manifest) or receipt["panel_sha256"] != sha(panel)
            or receipt["rgb_replays"] != counts["qa"] or receipt["packed_replays"] != counts["qa"]
            or receipt["expected_counts"] != counts or receipt["gpu_requests"] != 0):
        raise ValueError("Every six-arm RGB and processor input must pass the CPU replay")
    stage = run / "stage.json"
    save(stage, {"scope": "Same-carrier target-vs-decoy ST-VQA field intervention", "training": False, "adjacent_supplement": adjacent,
                 "manifest_sha256": sha(manifest), "preparation_freeze_sha256": prep_pin, "counts": counts,
                 "post_load_seconds": SECONDS})
    paths = {stage, preflight, panel, prep / "freeze.json", REFERENCE / "freeze.json", RUNTIME_REFERENCE, METRIC_SOURCE, *metric_paths}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    protocols = (PROTOCOL, ADJACENT_PROTOCOL) if adjacent else (PROTOCOL,)
    for source in (*protocols, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"stvqa_field_binding_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Frozen Qwen checkpoint shards are required")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): entry(path) for path in paths})
    save(run / "freeze.json", {"files": [rows[key] for key in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--prep-dir", type=Path)
    parser.add_argument("--adjacent-supplement", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    adjacent = args.adjacent_supplement
    run = (args.run_dir or (ADJACENT_RUN if adjacent else RUN)).resolve()
    prep = (args.prep_dir or (ADJACENT_PREP if adjacent else PREP)).resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or not prep.is_relative_to(OUTPUT):
        parser.error(f"Use an isolated run and an admitted preparation under {OUTPUT}")
    manifest = prep / "manifest.json"
    if any(row.get("field_pair_layout") == "adjacent_line" for row in read(manifest)["items"]) is not adjacent:
        raise ValueError("Selected experiment does not match the admitted field layouts")
    common = ["--manifest", str(manifest), "--run-dir", str(run), "--panel", str(run / "panel.json")]
    worker = [*BASE, f"scripts.{PACKAGE}.stvqa_field_binding_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.stvqa_field_binding_report", *common, "--metric-source", str(METRIC_SOURCE)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if (stage.get("adjacent_supplement", False) is not adjacent or stage["manifest_sha256"] != sha(manifest)
                or stage["preparation_freeze_sha256"] != verify_freeze(prep)):
            raise ValueError("Requested preparation differs from the frozen inputs")
    else:
        digest = freeze(run, prep, worker, adjacent)
    print(f"Frozen ST-VQA same-carrier comparison {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "ST-VQA same-carrier fields", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
