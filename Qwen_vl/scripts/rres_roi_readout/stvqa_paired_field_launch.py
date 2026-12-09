"""Freeze the paired field restoration pilot and admit its single-A40 inference."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_paired_field_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE, RUNTIME_REFERENCE
from scripts.rres_roi_readout.stvqa_transfer_report import load_metric_source
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


STUDY = "stvqa_paired_field_source_20261202"
RUN = OUTPUT / STUDY
PREP = OUTPUT / f"cpu_{STUDY}"
RASTERS = OUTPUT / "cpu_stvqa_paired_field_rasters_20261202"
PREFLIGHT = OUTPUT / "cpu_stvqa_paired_field_preflight_20261202"
OCR = OUTPUT / "cpu_stvqa_paired_field_ocr_20261202"
PROTOCOL = f"rres_roi_{STUDY}.md"
SECONDS = 1200
RUNTIME_RUN_SHA = "443777756517e01d96e5a37a8d5c8dcd8a9d73a65492e642160dc654a2cc779c"
RUNTIME_JSON_SHA = "96c82d862107f5cd42105dcc4dac34acf169648d53e761572e27cbb5d9bcf4cd"
SOURCE_PINS = {
    PREP.name: "601e8f998fc8c4692dd324696fa8a98b047149a41a0568745ec398d960929fd1",
    RASTERS.name: "7ae49c80afdb34fa75ff9d928708495906c9b00f7d2ee3d13be7560374386af3",
    PREFLIGHT.name: "370e3c96bd9a6221bb9a0f949845629b4f133e5cffd8cca2336a314e60b53e9f",
    OCR.name: "6f53bb329f0d5231b9427f6fbd8c1b808ecae013551e23dcee14c12bc4cee332",
}


def freeze(run):
    photos, panel, _ = worker.load_inputs(PREP, RASTERS, PREFLIGHT)
    sources = (PREP, RASTERS, PREFLIGHT, OCR)
    if {source.name: verify_freeze(source) for source in sources} != SOURCE_PINS:
        raise ValueError("Paired field inputs or pre-outcome OCR are different from their frozen receipts")
    if verify_freeze(REFERENCE) != REFERENCE_SHA or sha(METRIC_SOURCE) != METRIC_SHA:
        raise ValueError("The Qwen checkpoint or official ST-VQA metric changed")
    runtime = RUNTIME_REFERENCE.parent
    if (verify_freeze(runtime) != RUNTIME_RUN_SHA or sha(RUNTIME_REFERENCE) != RUNTIME_JSON_SHA
            or read(runtime / "status.json")["stage"] != "complete"):
        raise ValueError("Expected the completed operational-confirm runtime lineage")
    metric = load_metric_source(METRIC_SOURCE)
    ocr = read(OCR / "report.json")
    if (ocr["phase"] != "frozen before model results" or ocr["gpu_requests"] != 0
            or ocr["parents"] != len(photos) or {row["id"] for row in ocr["rows"]} != set(photos)
            or ocr["source_freezes"] != {name: SOURCE_PINS[name] for name in (PREP.name, RASTERS.name)}):
        raise ValueError("OCR must address the identical admitted roster and intervention images")
    protocol = PREP / "protocol.md"
    if sha(protocol) != sha(SOURCE.parent / "docs" / PROTOCOL):
        raise ValueError("The current experiment protocol differs from the assembled snapshot")

    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "snapshot" / "Qwen_vl"
    navigation, metric_dir = snapshot.parent / "navigation", snapshot.parent / "metric"
    navigation.mkdir(parents=True)
    metric_dir.mkdir()
    files = {source / "freeze.json" for source in (*sources, REFERENCE, runtime)}
    files.add(runtime / "status.json")
    files.add(Path(copy2(protocol, navigation / PROTOCOL)))
    files.add(Path(copy2(SOURCE.parent / "docs/RESEARCH_CURRENT.md", navigation)))
    runtime_copy = Path(copy2(RUNTIME_REFERENCE, snapshot.parent / "runtime_reference.json"))
    files.add(runtime_copy)
    files.update(Path(copy2(path, metric_dir)) for path in
                 (METRIC_SOURCE, *(METRIC_SOURCE.with_name(name) for name in metric["files_sha256"])))
    root = SOURCE / "scripts" / PACKAGE
    entrypoints = [root / f"stvqa_paired_field_{part}.py" for part in ("launch", "worker", "report")]
    for source in sorted(local_sources(entrypoints) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))
    panel_file, stage = run / "panel.json", run / "stage.json"
    save(panel_file, panel)
    save(stage, {"study_kind": STUDY, "scope": "two unchanged questions and four field-specific source conditions",
                 "training": False, "post_load_seconds": SECONDS, "expected_counts": panel["counts"],
                 "gate_ids": panel["gate_ids"], "panel_sha256": sha(panel_file), "source_freezes": panel["source_freezes"],
                 "ocr_freeze_sha256": SOURCE_PINS[OCR.name],
                 "metric_sha256": METRIC_SHA, "runtime_reference_sha256": sha(runtime_copy), "protocol_sha256": sha(protocol)})
    files.update((panel_file, stage))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("The hashes of all checkpoint shards must be verified")
    for source in sources:
        pins.update({row["path"]: row for row in read(source / "freeze.json")["files"]})
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)],
                               "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith(STUDY):
        parser.error(f"Use an isolated {STUDY} run under {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen ST-VQA paired-field restoration {digest}", flush=True)
    if not args.freeze_only:
        prefix = f"scripts.{PACKAGE}.stvqa_paired_field_"
        data = ["--prep-dir", str(PREP), "--raster-dir", str(RASTERS), "--preflight-dir", str(PREFLIGHT), "--run-dir", str(run)]
        cmd = [*BASE, prefix + "worker", *data, "--seconds", str(SECONDS)]
        report = [*BASE, prefix + "report", *data, "--ocr-dir", str(OCR)]
        execute_bound(run, digest, cmd, report, "ST-VQA paired fields", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
