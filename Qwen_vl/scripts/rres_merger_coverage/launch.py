"""Freeze and run post-merger overlap pooling on the completed crossover roster."""

import argparse
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import (
    BASE, GEOMETRY, MANIFEST, OUTPUT as CROSSOVER_OUTPUT, POST_LOAD_SECONDS, REFERENCE, SOURCE, execute_bound,
)
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze


PACKAGE = "rres_merger_coverage"
OUTPUT = SOURCE / "outputs" / PACKAGE
CROSSOVER = CROSSOVER_OUTPUT / "run_20261202"
CROSSOVER_DIGEST = "6c090cee25eb70ab1cf2aa47dd8ee51a83f59f0ed05f42d85cad159a82005afc"
PROTOCOL = "rres_merger_coverage_prereg_20261202.md"
COUNTS = {"gate": 8, "qa": 1220}


def arguments(run):
    return ["--run-dir", str(run), "--manifest", str(MANIFEST), "--geometry", str(GEOMETRY),
            "--reference", str(REFERENCE), "--crossover", str(CROSSOVER)]


def worker(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", *arguments(run), "--seconds", str(POST_LOAD_SECONDS)]


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run at {run}")
    if verify_freeze(CROSSOVER) != CROSSOVER_DIGEST:
        raise ValueError("The completed crossover does not match the pinned reference")
    state = read(CROSSOVER / "status.json")
    report = read(CROSSOVER / "analysis/report.json")
    if (state["stage"] != "complete" or state["counts"] != {"gate": 12, "qa": 1220}
            or state["manifest_sha256"] != sha(MANIFEST) or state["geometry_sha256"] != sha(GEOMETRY)
            or report["decision"]["outcome"] != "crossover_donor_gate_not_met"
            or report["decision"]["diagonal_net"] != 13 or report["decision"]["BA_minus_AA_net"] != 5):
        raise ValueError("Expected the complete nearest-transport result used to define the coverage test")
    subprocess.run([*worker(run), "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    audit = read(preflight)
    if audit["manifest_sha256"] != sha(MANIFEST) or audit["expected_counts"] != COUNTS:
        raise ValueError("The coverage preflight did not bind the expected parent cohort and request budget")

    paths = {preflight, CROSSOVER / "freeze.json", CROSSOVER / "status.json", CROSSOVER / "requests.jsonl",
             CROSSOVER / "analysis/report.json", CROSSOVER / "analysis/coverage_followup.json"}
    stage = run / "stage.json"
    save(stage, {"scope": "coverage intervention on 305 outcome-exposed natural photos", "counts": COUNTS,
                 "post_load_seconds": POST_LOAD_SECONDS, "training": False})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / name for name in ("worker.py", "operator.py", "report.py", "launch.py")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = read(CROSSOVER / "freeze.json")["files"]
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "reference_freeze": str(CROSSOVER / "freeze.json"),
                               "reference_freeze_sha256": CROSSOVER_DIGEST})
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
    print(f"Frozen merger coverage {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, worker(run), [*BASE, f"scripts.{PACKAGE}.report", *arguments(run)], "Merger coverage")
