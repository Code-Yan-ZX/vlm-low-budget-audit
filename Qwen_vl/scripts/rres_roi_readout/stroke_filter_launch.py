"""Freeze the TextVQA stroke-filter experiment and run it on the shared A40."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_filter_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_paired_field_launch import RUNTIME_JSON_SHA, RUNTIME_RUN_SHA
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import RUNTIME_REFERENCE


PREP = OUTPUT / "cpu_stroke_filter_gray_20261202"
OCR = OUTPUT / "cpu_stroke_filter_gray_ocr_20261202"
RUN = OUTPUT / "stroke_filter_gray_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_stroke_filter_shifted_20261202.md"
ORIGINAL_PROTOCOL = SOURCE.parent / "docs/rres_roi_stroke_filter_20261202.md"
WORKER = f"scripts.{PACKAGE}.stroke_filter_worker"
REPORT = f"scripts.{PACKAGE}.stroke_filter_report"


def bind_ocr(ocr, panel, items):
    digest = verify_freeze(ocr)
    predictions_path = ocr / "predictions.json"
    report_path = ocr / "report.json"
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in read(ocr / "freeze.json")["files"]}
    predictions, report = read(predictions_path), read(report_path)
    if (any(bound.get(path) != sha(path) for path in (predictions_path, report_path))
            or predictions["prep_manifest_sha256"] != panel["manifest_sha256"]
            or predictions["prep_freeze_sha256"] != panel["source_freeze_sha256"]
            or predictions["gpu_requests"] != 0 or report["prediction_sha256"] != sha(predictions_path)
            or len(predictions["rows"]) != len(items)
            or {row["id"] for row in predictions["rows"]} != items.keys()):
        raise ValueError("The independent OCR evidence must match the enrolled TextVQA inputs")
    return digest


def freeze(prep, ocr, run, protocol):
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("The frozen Qwen reference checkpoint has changed")
    historical_run = RUNTIME_REFERENCE.parent
    if (verify_freeze(historical_run) != RUNTIME_RUN_SHA or sha(RUNTIME_REFERENCE) != RUNTIME_JSON_SHA
            or read(historical_run / "status.json")["stage"] != "complete"):
        raise ValueError("Expected the completed operational Qwen runtime lineage")
    items, panel, assets = worker.load_manifest(prep)
    ocr_pin = bind_ocr(ocr, panel, items)
    run.mkdir(parents=True, exist_ok=False)
    subprocess.run([*BASE, WORKER, "--prep-dir", str(prep), "--run-dir", str(run), "--preflight"],
                   cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    if worker.load_inputs(prep, run)[1] != panel:
        raise ValueError("The prepared roster changed during CPU replay")

    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    protocol_copy = Path(copy2(protocol, navigation / protocol.name))
    runtime_copy = Path(copy2(RUNTIME_REFERENCE, snapshot.parent / "runtime_reference.json"))
    current_copy = Path(copy2(SOURCE.parent / "docs/RESEARCH_CURRENT.md", navigation / "RESEARCH_CURRENT.md"))
    original_copy = Path(copy2(ORIGINAL_PROTOCOL, navigation / ORIGINAL_PROTOCOL.name)) if protocol != ORIGINAL_PROTOCOL else protocol_copy
    files = {protocol_copy, original_copy, runtime_copy, current_copy, prep / "freeze.json", ocr / "freeze.json", REFERENCE / "freeze.json",
             historical_run / "freeze.json", historical_run / "status.json", run / "preflight.json", *assets}
    source_manifest = Path(read(prep / "manifest.json")["source_manifest_path"])
    files.add(source_manifest)
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / f"stroke_filter_{part}.py" for part in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))

    panel_path, stage = run / "panel.json", run / "stage.json"
    save(panel_path, panel)
    save(stage, {"study_kind": worker.STUDY, "scope": "localized stroke filtering on previously answered TextVQA questions",
                 "training": False, "post_load_seconds": worker.SECONDS, "expected_counts": panel["counts"],
                 "source_freeze_sha256": panel["source_freeze_sha256"], "gate_ids": panel["gate_ids"],
                 "ocr_freeze_sha256": ocr_pin, "panel_sha256": sha(panel_path), "preflight_sha256": sha(run / "preflight.json"),
                 "runtime_reference_sha256": sha(runtime_copy), "protocol_sha256": sha(protocol_copy)})
    files.update((panel_path, stage))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("The pinned checkpoint reference has no verified weight shards")
    for source in (prep, ocr):
        pins.update({row["path"]: row for row in read(source / "freeze.json")["files"]})
    for path in files:
        entry = bind(path)
        if str(path) in pins and entry["sha256"] != pins[str(path)].get("sha256"):
            raise ValueError(f"Conflicting frozen input identity: {path}")
        pins[str(path)] = entry
    save(run / "freeze.json", {"files": [pins[name] for name in sorted(pins)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    parser.add_argument("--ocr-dir", type=Path, default=OCR)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    prep, ocr, run = args.prep_dir.resolve(strict=True), args.ocr_dir.resolve(strict=True), args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith("stroke_filter_"):
        parser.error(f"Use an independent stroke-filter run directory beneath {OUTPUT}")
    if args.start_frozen:
        digest = verify_freeze(run)
        if (worker.load_inputs(prep, run)[1] != read(run / "panel.json")
                or verify_freeze(ocr) != read(run / "stage.json")["ocr_freeze_sha256"]):
            raise ValueError("Supplied data or OCR witness differs from the frozen execution inputs")
    else:
        digest = freeze(prep, ocr, run, args.protocol.resolve(strict=True))
    print(f"Frozen TextVQA stroke filtering {digest}", flush=True)
    if not args.freeze_only:
        inputs = ["--prep-dir", str(prep), "--run-dir", str(run)]
        command = [*BASE, WORKER, *inputs, "--seconds", str(worker.SECONDS)]
        report = [*BASE, REPORT, *inputs, "--ocr-dir", str(ocr)]
        execute_bound(run, digest, command, report, "TextVQA stroke filtering", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
