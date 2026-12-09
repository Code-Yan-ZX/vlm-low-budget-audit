"""Bind the ring development assay and run it on the existing A40 runtime."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_ring_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE


PROTOCOL = SOURCE.parent / "docs/rres_roi_stroke_ring_witnesses_20261202.md"
GRID_PROTOCOL = PROTOCOL.with_name("rres_roi_stroke_ring_grid_20261202.md")
FRESH_PROTOCOL = PROTOCOL.with_name("rres_roi_stroke_ring_fresh_pilot_20261202.md")
WORKER = f"scripts.{PACKAGE}.stroke_ring_worker"


def freeze(prep, ocr, run, study=worker.STUDY):
    _, panel = worker.load_manifest(prep)
    if study != panel["study_kind"]:
        raise ValueError("Requested assay does not match the frozen raster panel")
    if study == worker.FRESH_STUDY:
        archive_name, archive_pin, protocol_file = worker.FRESH_ARCHIVE, worker.FRESH_ARCHIVE_FREEZE, FRESH_PROTOCOL
        ocr_digest = None
    elif study == worker.GRID_STUDY:
        archive_name, archive_pin, protocol_file = worker.GRID_ARCHIVE, worker.GRID_ARCHIVE_FREEZE, GRID_PROTOCOL
        ocr_digest = None
    else:
        archive_name, archive_pin, protocol_file = worker.ARCHIVE, worker.ARCHIVE_FREEZE, PROTOCOL
        ocr_digest = verify_freeze(ocr)
        prediction = read(ocr / "predictions.json")
        if (prediction["prep_manifest_sha256"] != panel["manifest_sha256"]
                or prediction["prep_freeze_sha256"] != panel["source_freeze_sha256"] or prediction["gpu_requests"] != 0):
            raise ValueError("OCR evidence does not bind this ring panel")
    archived = OUTPUT / archive_name
    archived_status = read(archived / "status.json")
    archived_report, archived_ledger = archived / "analysis/report.json", archived / "requests.jsonl"
    archived_runtime = archived / "runtime.json"
    if (verify_freeze(REFERENCE) != REFERENCE_SHA or verify_freeze(archived) != archive_pin
            or archived_status["stage"] != "complete" or sha(archived_ledger) != read(archived_report)["audit"]["ledger_sha256"]
            or sha(METRIC_SOURCE) != METRIC_SHA):
        raise ValueError("The stock model, exact historical anchor ledger or publisher metric changed")
    run.mkdir(parents=True, exist_ok=False)
    preflight, panel_path, stage = (run / name for name in ("preflight.json", "panel.json", "stage.json"))
    subprocess.run([*BASE, WORKER, "--prep-dir", str(prep), "--out", str(preflight)], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    if worker.load_inputs(prep, run)[1] != panel:
        raise ValueError("CPU witness did not bind the admitted roster")
    snapshot = run / "snapshot"
    nav, metric = (snapshot / name for name in ("navigation", "metric"))
    nav.mkdir(parents=True)
    metric.mkdir()
    protocol = Path(copy2(protocol_file, nav / protocol_file.name))
    runtime = Path(copy2(archived_runtime, snapshot / "runtime_reference.json"))
    current = PROTOCOL.with_name("RESEARCH_CURRENT.md")
    files = {protocol, Path(copy2(current, nav / current.name)), runtime, preflight, panel_path, stage,
             prep / "freeze.json", REFERENCE / "freeze.json",
             archived_report, archived_ledger, archived_runtime, archived / "freeze.json", archived / "status.json",
             Path(copy2(METRIC_SOURCE, metric / METRIC_SOURCE.name))}
    if study != worker.FRESH_STUDY:
        files.update({OUTPUT / "cpu_stroke_actual_transfer_followup_20261202/freeze.json",
                      OUTPUT / "cpu_stroke_actual_transfer_followup_20261202/report.json"})
    if ocr is not None:
        files.add(ocr / "freeze.json")
    for name, expected in read(METRIC_SOURCE)["files_sha256"].items():
        path = METRIC_SOURCE.with_name(name)
        if sha(path) != expected:
            raise ValueError(f"Metric evidence differs: {path}")
        files.add(Path(copy2(path, metric / name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"stroke_ring_{name}.py" for name in ("worker", "report", "launch")]
    if study == worker.FRESH_STUDY:
        entries.append(SOURCE / "scripts" / PACKAGE / "stroke_ring_fresh_report.py")
    elif study == worker.GRID_STUDY:
        entries.append(SOURCE / "scripts" / PACKAGE / "stroke_ring_grid_report.py")
    for path in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / "Qwen_vl" / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    save(panel_path, panel)
    save(stage, {"training": False, "source_freeze_sha256": panel["source_freeze_sha256"],
                 "preflight_sha256": sha(preflight), "panel_sha256": sha(panel_path),
                 "runtime_reference_sha256": sha(runtime), "ocr_freeze_sha256": ocr_digest,
                 "protocol_sha256": sha(protocol), "expected_counts": panel["counts"],
                 "archive_run": str(archived), "archive_requests_sha256": sha(archived_ledger)})
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("Checkpoint shards not bound")
    for directory in ((prep,) if ocr is None else (prep, ocr)):
        pins.update({row["path"]: row for row in read(directory / "freeze.json")["files"]})
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path)
    parser.add_argument("--ocr-dir", type=Path, default=OUTPUT / "cpu_stroke_ring_witnesses_ocr_20261202")
    parser.add_argument("--run-dir", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--grid", action="store_true")
    variants.add_argument("--fresh", action="store_true")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.fresh:
        study, name, module = worker.FRESH_STUDY, "stroke_ring_fresh_pilot_20261202", "stroke_ring_fresh_report"
        default_prep = OUTPUT / "cpu_stroke_ring_fresh_prepared_20261202"
    elif args.grid:
        study, name, module = worker.GRID_STUDY, "stroke_ring_grid_witnesses_20261202", "stroke_ring_grid_report"
        default_prep = OUTPUT / f"cpu_{name}"
    else:
        study, name, module = worker.STUDY, "stroke_ring_witnesses_20261202", "stroke_ring_report"
        default_prep = OUTPUT / f"cpu_{name}"
    prep = (args.prep_dir or default_prep).resolve(strict=True)
    ocr = args.ocr_dir.resolve(strict=True) if study == worker.STUDY else None
    run = (args.run_dir or OUTPUT / name).resolve()
    if run.parent != OUTPUT or not run.name.startswith("stroke_ring_"):
        parser.error(f"Use a new ring run directory beneath {OUTPUT}")
    digest = freeze(prep, ocr, run, study)
    print(f"Frozen ring assay {digest}", flush=True)
    if not args.freeze_only:
        launch = [*BASE, WORKER, "--prep-dir", str(prep), "--out", str(run), "--run"]
        report = [*BASE, f"scripts.{PACKAGE}.{module}", "--prep-dir", str(prep), "--run-dir", str(run)]
        if ocr is not None:
            report += ["--ocr-dir", str(ocr)]
        execute_bound(run, digest, launch, report, "ST-VQA ring assay", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
