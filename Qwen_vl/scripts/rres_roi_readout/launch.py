"""Freeze and run the six-arm crop resolution/representation crossover."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


PACKAGE = "rres_roi_readout"
OUTPUT = SOURCE / "outputs" / PACKAGE
PREP = OUTPUT / "cpu_nested_crops_20261202"
CONFIRM_PREP = OUTPUT / "cpu_confirm_nested_20261202"
REFERENCE = SOURCE / "outputs/rres_natural_roi/natural_roi_20261202"
REFERENCE_SHA = "f953d375f2b9c2c8920f3702e73387721097e088473bf6a7ef01d22db2d1f5ef"
PROTOCOL = "rres_roi_readout_protocol_20261202.md"
CONFIRM_PROTOCOL = "rres_roi_readout_confirm_20261202.md"
COUNTS, SECONDS = {"qa": 384, "gate": 8}, 1200


def freeze(run, cmd, *, independent):
    if any((run / file).exists() for file in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving {run}")
    prep = CONFIRM_PREP if independent else PREP
    preparation = verify_freeze(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Expected the actual native low ROI study freeze")
    predecessors = {REFERENCE / name for name in ("freeze.json", "status.json", "runtime.json")}
    old_status = read(REFERENCE / "status.json")
    if old_status["stage"] != "complete" or old_status["counts"] != {"qa": 256, "gate": 4}:
        raise ValueError("The original native checkpoint reference was incomplete")
    if not independent:
        predecessors.update(REFERENCE / name for name in ("requests.jsonl", "gpu_gates.json",
                                                          "worker_preflight.json", "analysis/report.json"))
        old_report = read(REFERENCE / "analysis/report.json")
        if old_report["audit"]["ledger_sha256"] != sha(REFERENCE / "requests.jsonl"):
            raise ValueError("The verified native ledger changed before exact replay")
    manifest = prep / "manifest.json"
    data = read(manifest)
    if len(data["items"]) != 64 or len(data["fixtures"]) != 2:
        raise ValueError("Expected 64 crop parents and two technical fixtures")
    if independent and (data["independent"] is not True or data["previously_answered_formal_parents"] is not False):
        raise ValueError("Independent confirmation requires a newly prepared roster")

    subprocess.run([*cmd, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if receipt["manifest_sha256"] != sha(manifest) or receipt["expected_counts"] != COUNTS:
        raise ValueError("Stock CPU packs do not bind the exact RGB files and planned requests")
    if independent:
        if (receipt["previously_answered_formal_parents"] is not False or receipt["expected_historical_native_requests"] != 0
                or receipt["reference_runtime_sha256"] != sha(REFERENCE / "runtime.json")
                or "reference_requests_sha256" in receipt):
            raise ValueError("The independent inputs must bind the model lineage without a historical QA ledger")
    elif receipt["reference_requests_sha256"] != old_report["audit"]["ledger_sha256"]:
        raise ValueError("The discovery CPU packs do not bind the historical QA ledger")

    paths = {preflight, prep / "freeze.json", *predecessors}
    stage = run / "stage.json"
    scope = "six-arm independent confirmation on 64 fresh crop parents" if independent else "six-arm mechanism diagnostic on the 64 outcome-exposed crop parents"
    save(stage, {"scope": scope, "independent": independent, "manifest_sha256": sha(manifest),
                 "counts": COUNTS, "training": False, "post_load_seconds": SECONDS,
                 "preparation_freeze_sha256": preparation, "reference_freeze_sha256": REFERENCE_SHA})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (CONFIRM_PROTOCOL if independent else PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / name for name in ("launch.py", "prepare.py", "worker.py", "report.py")]
    if independent:
        entries.append(package / "independent_prepare.py")
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"] if Path(row["path"]).is_relative_to(MODEL)
            or Path(row["path"]).is_relative_to(UPSTREAM) or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in rows.values()):
        raise ValueError("Expected the verified native checkpoint shards")
    rows.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    rows.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--independent", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    default_run = "nested_confirm_20261202" if args.independent else "nested_readout_20261202"
    run = (args.run_dir or OUTPUT / default_run).resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use an independent run directory under {OUTPUT}")
    manifest = (CONFIRM_PREP if args.independent else PREP) / "manifest.json"
    request = ["--manifest", str(manifest), "--reference", str(REFERENCE), "--run-dir", str(run)]
    if args.independent:
        request.append("--independent")
    cmd = [*BASE, f"scripts.{PACKAGE}.worker", *request, "--seconds", str(SECONDS)]
    if args.start_frozen:
        digest = verify_freeze(run)
        stage = read(run / "stage.json")
        if stage.get("independent", False) != args.independent or stage.get("manifest_sha256", sha(manifest)) != sha(manifest):
            raise ValueError("Requested mode and manifest differ from the frozen run")
    else:
        digest = freeze(run, cmd, independent=args.independent)
    print(f"Frozen ROI readout crossover {digest}", flush=True)
    if not args.freeze_only:
        report = [*BASE, f"scripts.{PACKAGE}.report", *request]
        execute_bound(run, digest, cmd, report, "Natural ROI readout", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
