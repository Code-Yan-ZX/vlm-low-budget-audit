"""Freeze and execute the first-global attention probe on the development panel."""

import argparse
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_coverage.launch import CROSSOVER, OUTPUT as COVERAGE_OUTPUT
from scripts.rres_merger_crossover.launch import BASE, GEOMETRY, MANIFEST, REFERENCE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze


PACKAGE = "rres_first_global"
OUTPUT = SOURCE / "outputs" / PACKAGE
COHORTS = OUTPUT / "cpu_geometry_20261202/cohorts.json"
CPU_PROOF = OUTPUT / "cpu_smoke_20261202/attention.json"
PROTOCOL = "rres_first_global_design_20261202.md"
COVERAGE = COVERAGE_OUTPUT / "run_20261202"
COVERAGE_DIGEST = "9dca5dca96bfaf073fff6415487ac09a958fba692a6197ed850ae982672db6e6"
COUNTS = {"gate": 8, "qa": 610}
POST_LOAD_SECONDS = 1800


def arguments(run):
    return ["--run-dir", str(run), "--manifest", str(MANIFEST), "--geometry", str(GEOMETRY),
            "--reference", str(REFERENCE), "--crossover", str(CROSSOVER), "--cohorts", str(COHORTS)]


def worker(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", *arguments(run), "--seconds", str(POST_LOAD_SECONDS)]


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    if verify_freeze(COVERAGE) != COVERAGE_DIGEST:
        raise ValueError("The preceding complete coverage study has a different freeze")
    state = read(COVERAGE / "status.json")
    report = read(COVERAGE / "analysis/report.json")
    package = SOURCE / "scripts" / PACKAGE
    if (state["stage"] != "complete" or state["counts"] != {"gate": 8, "qa": 1220}
            or state["manifest_sha256"] != sha(MANIFEST) or report["decision"]["outcome"] != "coverage_gate_not_met"
            or read(COHORTS)["implementation_sha256"] != sha(package / "cohorts.py")
            or read(CPU_PROOF)["helper_sha256"] != sha(package / "attention.py")):
        raise ValueError("Previous evidence, cohort or native-mask CPU identity differs from preregistration")
    subprocess.run([*worker(run), "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if (receipt["manifest_sha256"] != sha(MANIFEST) or receipt["expected_counts"] != COUNTS
            or receipt["cohorts_sha256"] != sha(COHORTS)):
        raise ValueError("The worker preflight did not bind this cohort and size")

    paths = {preflight, COHORTS, CPU_PROOF, COVERAGE / "freeze.json", COVERAGE / "status.json",
             COVERAGE / "analysis/report.json", CROSSOVER / "analysis/window_geometry_followup.json"}
    stage = run / "stage.json"
    save(stage, {"scope": "first global vision attention of 305 outcome-exposed natural photos",
                 "counts": COUNTS, "post_load_seconds": POST_LOAD_SECONDS, "training": False})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    entries = [package / name for name in ("worker.py", "report.py", "attention.py", "cohorts.py", "launch.py")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = read(COVERAGE / "freeze.json")["files"]
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "reference_freeze": str(COVERAGE / "freeze.json"),
                               "reference_freeze_sha256": COVERAGE_DIGEST})
    return verify_freeze(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "run_20261202")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(OUTPUT) or run == OUTPUT:
        parser.error(f"Use an independent run directory under {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen first global window probe {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker(run), [*BASE, f"scripts.{PACKAGE}.report", *arguments(run)], "First global window")
