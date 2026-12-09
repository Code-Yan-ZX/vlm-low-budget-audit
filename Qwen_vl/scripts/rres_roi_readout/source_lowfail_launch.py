"""Freeze and run the actual-low ST-VQA failure supply comparison on one A40."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_worker as budget96
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_worker as infovqa
from scripts.rres_roi_readout import source_lowfail_infovqa_residual_worker as residual
from scripts.rres_roi_readout import source_lowfail_positions_worker as positions
from scripts.rres_roi_readout import source_lowfail_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE


PROTOCOL = "rres_roi_source_lowfail_20261202.md"
POSITIONS_PROTOCOL = "rres_roi_source_lowfail_positions_20261202.md"
BUDGET96_PROTOCOL = "rres_roi_source_lowfail_budget96_20261202.md"
INFOVQA_PROTOCOL = "rres_roi_source_lowfail_infovqa_budget96_20261202.md"
RESIDUAL_PROTOCOL = "rres_roi_source_lowfail_infovqa_residual_20261202.md"
ARCHIVE = OUTPUT / "stroke_ring_fresh_pilot_20261202"
ARCHIVE_FREEZE = "303a05b5448153896f83734c860c824a98133605f4881f333e1e348b749b0f32"
PREFIX = f"scripts.{PACKAGE}.source_lowfail_"


def freeze(prep, run, anchor_run=None, tight_budget=False, *, external=False, residue=False, forecasts=()):
    if residue:
        mode, protocol_file, prefix = residual, RESIDUAL_PROTOCOL, PREFIX + "infovqa_residual_"
        archive = OUTPUT / infovqa.RUN
        archive_freeze = "59836ec5e5c0901e5ca8458670f9f4433d9f49e3c99766edf71a4257bbf49da1"
    elif external:
        mode, protocol_file, prefix = infovqa, INFOVQA_PROTOCOL, PREFIX + "infovqa_budget96_"
        archive = OUTPUT / "source_lowfail_budget96_20261202"
        archive_freeze = "4245f8ab015b9ebf74253246d995f69249e70590b09811b8de2206bde3dbad75"
    elif tight_budget:
        mode, protocol_file, prefix = budget96, BUDGET96_PROTOCOL, PREFIX + "budget96_"
        archive = OUTPUT / "source_lowfail_positions_20261202"
        archive_freeze = "704934774d399e4f3dba2f17a5bbea0991bae41489daa0618804e5fd548b5275"
    elif anchor_run is None:
        mode, protocol_file, prefix = worker, PROTOCOL, PREFIX
        archive, archive_freeze = ARCHIVE, ARCHIVE_FREEZE
    else:
        mode, protocol_file, prefix = positions, POSITIONS_PROTOCOL, PREFIX + "positions_"
        archive = anchor_run
        archive_freeze, _, _ = positions.load_archive(archive)
    _, panel = mode.load_manifest(prep)
    forecast_pins = {str(path): verify_freeze(path) for path in forecasts}
    archived = archive / "runtime.json"
    prior_report, prior_ledger = archive / "analysis/report.json", archive / "requests.jsonl"
    if (verify_freeze(REFERENCE) != REFERENCE_SHA or verify_freeze(archive) != archive_freeze
            or read(archive / "status.json")["stage"] != "complete"
            or sha(prior_ledger) != read(prior_report)["audit"]["ledger_sha256"]
            or sha(METRIC_SOURCE) != METRIC_SHA):
        raise ValueError("The frozen checkpoint or publisher scoring reference changed")
    run.mkdir(parents=True, exist_ok=False)
    preflight, panel_path, stage = (run / name for name in ("preflight.json", "panel.json", "stage.json"))
    subprocess.run([*BASE, prefix + "worker", "--prep-dir", str(prep), "--out", str(preflight)], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    if mode.load_inputs(prep, run)[1] != panel:
        raise ValueError("The actual CPU replay differed from the frozen admission")
    snapshot = run / "snapshot"
    nav, metric = (snapshot / name for name in ("navigation", "metric"))
    nav.mkdir(parents=True)
    metric.mkdir()
    docs = SOURCE.parent / "docs"
    protocol = Path(copy2(docs / protocol_file, nav / protocol_file))
    runtime = Path(copy2(archived, snapshot / "runtime_reference.json"))
    window = OUTPUT / (infovqa.WINDOW if external or residue else "cpu_source_lowfail_budget96_window_20261202"
                       if tight_budget else "cpu_source_lowfail_window_20261202")
    files = {protocol, Path(copy2(docs / "RESEARCH_CURRENT.md", nav / "RESEARCH_CURRENT.md")), runtime,
             preflight, panel_path, stage, prep / "freeze.json", window / "freeze.json", window / "window.json",
             REFERENCE / "freeze.json", archive / "freeze.json", archive / "status.json", archived, prior_report,
             prior_ledger, Path(copy2(METRIC_SOURCE, metric / METRIC_SOURCE.name))}
    if anchor_run is not None:
        files.add(archive / "anchor_seal.json")
    for name, expected in read(METRIC_SOURCE)["files_sha256"].items():
        path = METRIC_SOURCE.with_name(name)
        if sha(path) != expected:
            raise ValueError(f"Publisher scoring evidence changed at {path}")
        files.add(Path(copy2(path, metric / name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"source_lowfail_{name}.py" for name in ("worker", "report", "launch")]
    if anchor_run is not None:
        entries.extend(SOURCE / "scripts" / PACKAGE / f"source_lowfail_positions_{name}.py" for name in ("worker", "report"))
    if tight_budget:
        entries.extend(SOURCE / "scripts" / PACKAGE / f"source_lowfail_budget96_{name}.py" for name in ("worker", "report"))
    if external:
        entries.extend(SOURCE / "scripts" / PACKAGE / f"source_lowfail_infovqa_budget96_{name}.py" for name in ("worker", "report"))
    if residue:
        entries.extend(SOURCE / "scripts" / PACKAGE / f"source_lowfail_infovqa_residual_{name}.py" for name in ("worker", "report"))
    for path in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / "Qwen_vl" / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(path, target)))
    save(panel_path, panel)
    save(stage, {"training": False, "source_freeze_sha256": panel["source_freeze_sha256"],
                 "preflight_sha256": sha(preflight), "panel_sha256": sha(panel_path),
                 "runtime_reference_sha256": sha(runtime), "protocol_sha256": sha(protocol),
                 "expected_counts": panel["counts"], "archive_run": str(archive), "archive_requests_sha256": sha(prior_ledger),
                 "archive_freeze_sha256": archive_freeze, "prospective_forecast_freeze_sha256": forecast_pins})
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("Checkpoint shards are missing from the frozen runtime")
    pins.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    for path in forecasts:
        forecast = path / "freeze.json"
        files.add(forecast)
        for row in read(forecast)["files"]:
            pins.setdefault(row["path"], row)
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--positions-after", type=Path, help="Frozen, completed four-arm availability run")
    variant.add_argument("--budget96", action="store_true", help="Independent, tighter-budget position panel")
    variant.add_argument("--infovqa-budget96", action="store_true", help="Independent cross-domain panel")
    variant.add_argument("--infovqa-residual", action="store_true", help="Reciprocal control on the cross-domain panel")
    parser.add_argument("--forecast-dir", type=Path, action="append", default=[])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--freeze-only", action="store_true")
    action.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    archive = args.positions_after.resolve(strict=True) if args.positions_after else None
    forecasts = [path.resolve(strict=True) for path in args.forecast_dir]
    if forecasts and (not args.infovqa_budget96 or args.start_frozen):
        parser.error("Forecasts are bound at the original InfographicVQA freeze")
    if args.infovqa_residual:
        mode = residual
        prep_name, run_name = residual.PREP, residual.RUN
        prefix, seconds = PREFIX + "infovqa_residual_", residual.SECONDS
    elif args.infovqa_budget96:
        mode = infovqa
        prep_name, run_name = infovqa.PREP, infovqa.RUN
        prefix, seconds = PREFIX + "infovqa_budget96_", infovqa.SECONDS
    elif args.budget96:
        mode = budget96
        prep_name, run_name = "cpu_source_lowfail_budget96_positions_20261202", "source_lowfail_budget96_20261202"
        prefix, seconds = PREFIX + "budget96_", budget96.SECONDS
    elif archive is None:
        mode = worker
        prep_name, run_name, prefix, seconds = "cpu_source_lowfail_blind_20261202", "source_lowfail_20261202", PREFIX, worker.SECONDS
    else:
        mode = positions
        prep_name, run_name = "cpu_source_lowfail_positions_20261202", "source_lowfail_positions_20261202"
        prefix, seconds = PREFIX + "positions_", positions.SECONDS
    prep = (args.prep_dir or OUTPUT / prep_name).resolve(strict=True)
    run = (args.run_dir or OUTPUT / run_name).resolve()
    if run.parent != OUTPUT or not run.name.startswith("source_lowfail_"):
        parser.error(f"Use an independent lowfail run directory beneath {OUTPUT}")
    if args.start_frozen:
        digest = verify_freeze(run)
        mode.load_inputs(prep, run)
    else:
        digest = freeze(prep, run, archive, tight_budget=args.budget96, external=args.infovqa_budget96,
                        residue=args.infovqa_residual, forecasts=forecasts)
    print(f"Frozen lowfail cohort {digest}", flush=True)
    if not args.freeze_only:
        argv = ["--prep-dir", str(prep)]
        launch = [*BASE, prefix + "worker", *argv, "--out", str(run), "--run"]
        report = [*BASE, prefix + "report", *argv, "--run-dir", str(run)]
        if args.infovqa_residual:
            label = "InfographicVQA dose-matched reciprocal control"
        elif args.infovqa_budget96:
            label = "InfographicVQA independent budget-96 confirmation"
        elif args.budget96:
            label = "ST-VQA independent budget-96 confirmation"
        else:
            label = "ST-VQA low-crop errors" if archive is None else "ST-VQA source position"
        execute_bound(run, digest, launch, report, label, post_load_seconds=seconds)


if __name__ == "__main__":
    main()
