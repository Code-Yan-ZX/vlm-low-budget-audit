"""Freeze the independent reciprocal ST-VQA panel before A40 admission."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_actual_transfer_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_paired_field_launch import RUNTIME_JSON_SHA, RUNTIME_RUN_SHA
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE, RUNTIME_REFERENCE


PROTOCOL = SOURCE.parent / "docs/rres_roi_stroke_actual_transfer_20261202.md"
WORKER = f"scripts.{PACKAGE}.stroke_actual_transfer_worker"
REPORT = f"scripts.{PACKAGE}.stroke_actual_transfer_report"


def freeze(prep, ocr, run):
    _, panel, _ = worker.load_manifest(prep)
    if min(panel["height_bands"].values()) < 12:
        raise ValueError(f"The independent study needs at least 12 admitted photos per band: {panel['height_bands']}")
    ocr_digest = verify_freeze(ocr)
    prediction = read(ocr / "predictions.json")
    if (prediction["prep_manifest_sha256"] != panel["manifest_sha256"]
            or prediction["prep_freeze_sha256"] != panel["source_freeze_sha256"] or prediction["gpu_requests"] != 0):
        raise ValueError("The independent OCR witness does not attest this reciprocal panel")
    if (verify_freeze(REFERENCE) != REFERENCE_SHA or verify_freeze(RUNTIME_REFERENCE.parent) != RUNTIME_RUN_SHA
            or sha(RUNTIME_REFERENCE) != RUNTIME_JSON_SHA or sha(METRIC_SOURCE) != METRIC_SHA):
        raise ValueError("The frozen model, runtime, or publisher metric evidence changed")
    run.mkdir(parents=True, exist_ok=False)
    preflight, panel_path, stage = (run / name for name in ("preflight.json", "panel.json", "stage.json"))
    subprocess.run([*BASE, WORKER, "--prep-dir", str(prep), "--out", str(preflight)], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    if worker.load_inputs(prep, run)[1] != panel:
        raise ValueError("The CPU witness and registered panel differ")
    snapshot = run / "snapshot"
    nav, metric = (snapshot / name for name in ("navigation", "metric"))
    nav.mkdir(parents=True)
    metric.mkdir()
    protocol = Path(copy2(PROTOCOL, nav / PROTOCOL.name))
    current = PROTOCOL.with_name("RESEARCH_CURRENT.md")
    runtime = Path(copy2(RUNTIME_REFERENCE, snapshot / "runtime_reference.json"))
    files = {protocol, Path(copy2(current, nav / current.name)), runtime, preflight, panel_path, stage,
             prep / "freeze.json", ocr / "freeze.json", REFERENCE / "freeze.json",
             Path(copy2(METRIC_SOURCE, metric / METRIC_SOURCE.name))}
    for name, expected in read(METRIC_SOURCE)["files_sha256"].items():
        original = METRIC_SOURCE.with_name(name)
        if sha(original) != expected:
            raise ValueError(f"Publisher metric dependency changed: {original}")
        files.add(Path(copy2(original, metric / name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"stroke_actual_transfer_{name}.py" for name in ("worker", "report", "launch")]
    sources = local_sources(entries) | {SOURCE / "model/pruner.py"}
    for path in sorted(sources):
        target = snapshot / "Qwen_vl" / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    save(panel_path, panel)
    save(stage, {"training": False, "source_freeze_sha256": panel["source_freeze_sha256"],
                 "preflight_sha256": sha(preflight), "panel_sha256": sha(panel_path),
                 "runtime_reference_sha256": sha(runtime), "ocr_freeze_sha256": ocr_digest,
                 "protocol_sha256": sha(protocol), "expected_counts": panel["counts"]})
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("Checkpoint shards are missing from the frozen lineage")
    for directory in (prep, ocr):
        pins.update({row["path"]: row for row in read(directory / "freeze.json")["files"]})
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[name] for name in sorted(pins)]})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prep-dir", "ocr-dir", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    prep, ocr, run = args.prep_dir.resolve(strict=True), args.ocr_dir.resolve(strict=True), args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith("stroke_actual_transfer_"):
        parser.error(f"Use an independent actual-transfer run beneath {OUTPUT}")
    digest = freeze(prep, ocr, run)
    print(f"Frozen reciprocal ST-VQA {digest}", flush=True)
    if not args.freeze_only:
        launch = [*BASE, WORKER, "--prep-dir", str(prep), "--out", str(run), "--run"]
        report = [*BASE, REPORT, "--prep-dir", str(prep), "--run-dir", str(run), "--ocr-dir", str(ocr)]
        execute_bound(run, digest, launch, report, "Reciprocal ST-VQA sampling", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
