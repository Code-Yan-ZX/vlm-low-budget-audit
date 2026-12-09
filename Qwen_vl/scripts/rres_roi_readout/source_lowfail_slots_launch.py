"""Freeze the three witnessed position cases and run visual slot transfers."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_slots_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


ARCHIVE = OUTPUT / "source_lowfail_positions_20261202"
PREP = OUTPUT / "cpu_source_lowfail_positions_20261202"
PROTOCOL = "rres_roi_source_lowfail_slots_20261202.md"
PREFIX = f"scripts.{PACKAGE}.source_lowfail_slots_"
PRIOR = OUTPUT / "source_lowfail_slots_20261202"
EARLY = OUTPUT / "source_lowfail_slots_early_20261202"


def freeze(run, early=False, sweep=False):
    archive_pin = verify_freeze(ARCHIVE)
    prep_pin = verify_freeze(PREP)
    history = ARCHIVE / "analysis/report.json"
    ledger = ARCHIVE / "requests.jsonl"
    if archive_pin != worker.ARCHIVE_FREEZE or read(history)["audit"]["ledger_sha256"] != sha(ledger):
        raise ValueError("The exact positioning experiment is required to diagnose its two outside recoveries")
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "snapshot"
    nav, metric, code = (snapshot / part for part in ("navigation", "metric", "Qwen_vl"))
    nav.mkdir(parents=True)
    metric.mkdir()
    docs = SOURCE.parent / "docs"
    protocol = Path(copy2(docs / PROTOCOL, nav / PROTOCOL))
    archived_runtime = ARCHIVE / "runtime.json"
    runtime = Path(copy2(archived_runtime, snapshot / "runtime_reference.json"))
    stage = run / "stage.json"
    lineage = {"training": False, "archive_run": str(ARCHIVE), "archive_freeze_sha256": archive_pin,
                 "archive_report_sha256": sha(history), "archive_requests_sha256": sha(ledger),
                 "prep_dir": str(PREP), "prep_freeze_sha256": prep_pin,
                 "runtime_reference_sha256": sha(runtime), "protocol_sha256": sha(protocol)}
    paths = {stage, protocol, Path(copy2(docs / "RESEARCH_CURRENT.md", nav / "RESEARCH_CURRENT.md")), runtime,
             archived_runtime, history, ledger, ARCHIVE / "status.json", ARCHIVE / "freeze.json",
             ARCHIVE / "preflight.json", ARCHIVE / "panel.json", PREP / "freeze.json", PREP / "manifest.json"}
    for path in (ARCHIVE / "snapshot/metric").iterdir():
        paths.add(Path(copy2(path, metric / path.name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"source_lowfail_slots_{name}.py" for name in ("worker", "report", "launch")]
    if early or sweep:
        prior_report, prior_ledger = PRIOR / "analysis/report.json", PRIOR / "requests.jsonl"
        prior_proof = read(prior_report)["audit"]
        prior_pin = verify_freeze(PRIOR)
        if (read(PRIOR / "status.json")["stage"] != "complete" or prior_proof["run_freeze_sha256"] != prior_pin
                or prior_proof["ledger_sha256"] != sha(prior_ledger)):
            raise ValueError("The original five-arm target/exterior results are not intact")
        lineage.update(early_swaps=True, prior_slots_run=str(PRIOR), prior_slots_freeze_sha256=prior_pin,
                       prior_slots_requests_sha256=sha(prior_ledger), prior_slots_report_sha256=sha(prior_report))
        paths.update({prior_report, prior_ledger, PRIOR / "freeze.json", PRIOR / "status.json"})
        entries.append(SOURCE / "scripts" / PACKAGE / "source_lowfail_early_slots_report.py")
    if sweep:
        early_report, early_ledger = EARLY / "analysis/report.json", EARLY / "requests.jsonl"
        early_proof = read(early_report)["audit"]
        if (read(EARLY / "status.json")["stage"] != "complete" or early_proof["run_freeze_sha256"] != verify_freeze(EARLY)
                or early_proof["ledger_sha256"] != sha(early_ledger)):
            raise ValueError("The earlier stage bracket evidence has changed")
        lineage.update(sweep_swaps=True, prior_early_run=str(EARLY), prior_early_requests_sha256=sha(early_ledger))
        paths.update({early_report, early_ledger, EARLY / "freeze.json", EARLY / "status.json"})
    save(stage, lineage)
    for path in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = code / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(path, target)))
    pins = {row["path"]: row for row in read(ARCHIVE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("Missing checkpoint shards in the experiment lineage")
    pins.update({str(path): bind(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    worker.load_inputs(run)
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--early", action="store_true")
    variants.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    if args.sweep:
        default = OUTPUT / "source_lowfail_slots_sweep_20261202"
    elif args.early:
        default = EARLY
    else:
        default = PRIOR
    run = (args.run_dir or default).resolve()
    if run.parent != OUTPUT or not run.name.startswith("source_lowfail_slots_"):
        parser.error(f"Use an independent visual slot run directory under {OUTPUT}")
    digest = freeze(run, early=args.early, sweep=args.sweep)
    print(f"Frozen visual slot diagnostic {digest}", flush=True)
    argv = ["--run-dir", str(run)]
    reporter = f"scripts.{PACKAGE}.source_lowfail_early_slots_report" if args.early or args.sweep else PREFIX + "report"
    execute_bound(run, digest, [*BASE, PREFIX + "worker", *argv], [*BASE, reporter, *argv],
                  "ST-VQA post-vision slots", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
