"""Freeze the CORD digit-transposition pilot and run it on the shared A40."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import cord_digit_swap_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_paired_field_launch import RUNTIME_JSON_SHA, RUNTIME_RUN_SHA
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import RUNTIME_REFERENCE


PREP = OUTPUT / "cpu_cord_digit_swap_panel_20261202"
RUN = OUTPUT / worker.STUDY
PROTOCOL = SOURCE.parent / "docs/rres_cord_digit_swap_pilot_20261202.md"
PILOT_PROTOCOL = SOURCE.parent / "docs/rres_cord_price_binding_20261202.md"
WORKER = f"scripts.{PACKAGE}.cord_digit_swap_worker"
REPORT = f"scripts.{PACKAGE}.cord_digit_swap_report"


def freeze(prep, run, protocol):
    _, panel = worker.load_manifest(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("The Qwen reference checkpoint freeze has changed")
    historical_run = RUNTIME_REFERENCE.parent
    if (verify_freeze(historical_run) != RUNTIME_RUN_SHA or sha(RUNTIME_REFERENCE) != RUNTIME_JSON_SHA
            or read(historical_run / "status.json")["stage"] != "complete"):
        raise ValueError("Expected the completed Qwen operational runtime lineage")

    run.mkdir(parents=True, exist_ok=False)
    subprocess.run([*BASE, WORKER, "--prep-dir", str(prep), "--run-dir", str(run), "--preflight"],
                   cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    if worker.load_inputs(prep, run)[1] != panel:
        raise ValueError("The prepared parent roster changed during CPU replay")

    snapshot = run / "snapshot" / "Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    protocol_copy = Path(copy2(protocol, navigation / protocol.name))
    runtime_copy = Path(copy2(RUNTIME_REFERENCE, snapshot.parent / "runtime_reference.json"))
    files = {protocol_copy, runtime_copy, prep / "freeze.json", REFERENCE / "freeze.json",
             historical_run / "freeze.json", historical_run / "status.json", run / "preflight.json"}
    for source in (PILOT_PROTOCOL, SOURCE.parent / "docs/RESEARCH_CURRENT.md"):
        files.add(Path(copy2(source, navigation / source.name)))
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / f"cord_digit_swap_{part}.py" for part in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))

    panel_file, stage = run / "panel.json", run / "stage.json"
    save(panel_file, panel)
    save(stage, {"study_kind": worker.STUDY, "scope": "development receipts with two fixed questions and a localized price edit",
                 "training": False, "post_load_seconds": worker.SECONDS, "expected_counts": panel["counts"],
                 "source_freeze_sha256": panel["source_freeze_sha256"], "gate_ids": panel["gate_ids"],
                 "panel_sha256": sha(panel_file), "preflight_sha256": sha(run / "preflight.json"),
                 "runtime_reference_sha256": sha(runtime_copy), "protocol_sha256": sha(protocol_copy)})
    files.update((panel_file, stage))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("The pinned Qwen checkpoint lineage has no verified weight shards")
    pins.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[name] for name in sorted(pins)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    prep, run = args.prep_dir.resolve(strict=True), args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith("cord_digit_swap_"):
        parser.error(f"Use an isolated CORD digit-swap run beneath {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(prep, run, args.protocol.resolve(strict=True))
    print(f"Frozen CORD digit transposition {digest}", flush=True)
    if not args.freeze_only:
        data = ["--prep-dir", str(prep), "--run-dir", str(run)]
        cmd, report = [*BASE, WORKER, *data, "--seconds", str(worker.SECONDS)], [*BASE, REPORT, *data]
        execute_bound(run, digest, cmd, report, "CORD digit transposition", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
