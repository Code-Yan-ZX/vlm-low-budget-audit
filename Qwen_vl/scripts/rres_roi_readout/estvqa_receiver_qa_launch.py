"""Bind the 16 untriggered EST-VQA parents to an isolated Qwen run."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout.estvqa_receiver_qa_report import COUNTS, FORECAST_SHA, METRIC_SHA
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_transfer_launch import RUNTIME_REFERENCE


PREP = OUTPUT / "cpu_estvqa_receiver_qa_20261202"
RUN = OUTPUT / "estvqa_receiver_qa_20261202"
WITNESS = OUTPUT / "cpu_estvqa_receiver_ocr_pregate_20261202"
METRIC = OUTPUT / "cpu_estvqa_receiver_metric_20261202/source.json"
PROTOCOL = SOURCE.parent / "docs/rres_roi_estvqa_receiver_qa_20261202.md"
SECONDS = 1200


def entry(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def freeze(run, prep, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing attempt at {run}")
    prep_pin = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA or verify_freeze(WITNESS) != FORECAST_SHA or sha(METRIC) != METRIC_SHA:
        raise ValueError("Pinned model, untouched output witness, or official metric changed")
    names = read(METRIC)["files_sha256"]
    metrics = {(METRIC.parent / key).resolve() for key in names}
    if any(sha(METRIC.parent / name) != value for name, value in names.items()):
        raise ValueError("A pinned official metric file changed")
    panel, manifest = prep / "panel.json", prep / "manifest.json"
    local_panel = run / "panel.json"
    if local_panel.exists():
        if sha(local_panel) != sha(panel):
            raise ValueError("A partial attempt already has a different panel")
    else:
        run.mkdir(parents=True, exist_ok=True)
        shutil.copy2(panel, local_panel)
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["passed"] is not True or receipt["manifest_sha256"] != sha(manifest) or receipt["panel_sha256"] != sha(panel)
            or receipt["rgb_replays"] != COUNTS["qa"] or receipt["expected_counts"] != COUNTS or receipt["gpu_requests"] != 0):
        raise ValueError("All 64 registered images must pass CPU replay")
    stage = run / "stage.json"
    save(stage, {"scope": "EST-VQA official QA on the 16 predeclared OCR nontriggers", "training": False,
                 "manifest_sha256": sha(manifest), "preparation_freeze_sha256": prep_pin,
                 "forecast_freeze_sha256": FORECAST_SHA, "metric_sha256": METRIC_SHA,
                 "counts": COUNTS, "post_load_seconds": SECONDS})
    paths = {stage, local_panel, preflight, prep / "freeze.json", WITNESS / "freeze.json", REFERENCE / "freeze.json",
             RUNTIME_REFERENCE, METRIC, *metrics}
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    scripts = SOURCE / "scripts" / PACKAGE
    entries = [scripts / f"estvqa_receiver_qa_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Frozen Qwen checkpoint shards are required")
    for dependency in (prep, WITNESS):
        rows.update({row["path"]: row for row in read(dependency / "freeze.json")["files"]})
    rows.update({str(path): entry(path) for path in paths})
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
    worker = [*BASE, f"scripts.{PACKAGE}.estvqa_receiver_qa_worker", *common, "--seconds", str(SECONDS)]
    report = [*BASE, f"scripts.{PACKAGE}.estvqa_receiver_qa_report", *common, "--metric-source", str(METRIC), "--witness", str(WITNESS)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if stage["manifest_sha256"] != sha(manifest) or stage["preparation_freeze_sha256"] != verify_freeze(prep):
            raise ValueError("Requested preparation differs from the frozen inputs")
    else:
        digest = freeze(run, prep, worker)
    print(f"Frozen EST-VQA nontrigger comparison {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker, report, "EST-VQA nontrigger comparison", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
