"""Freeze and execute the out-of-project ZoomGainBench same-pixel replication."""

import argparse
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import BASE, REFERENCE, REFERENCE_DIGEST, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


PACKAGE = "rres_same_pixel_external"
OUTPUT = SOURCE / "outputs" / PACKAGE
FRESH = OUTPUT / "fresh_20261202"
MANIFEST = FRESH / "data/manifest.json"
INVENTORY = OUTPUT / "cpu_inventory_20261202"
SCORER = INVENTORY / "official_benchmark_core.py"
SCORER_DIGEST = "dec5132e2ca506cc0e6fd1c1de163e44d4246165d357d6d5bd86c64819af93df"
PROTOCOL = "rres_same_pixel_external_design_20261202.md"
POST_LOAD_SECONDS = 1800


def arguments(run):
    return ["--manifest", str(MANIFEST), "--run-dir", str(run)]


def worker(run):
    return [*BASE, f"scripts.{PACKAGE}.worker", *arguments(run), "--seconds", str(POST_LOAD_SECONDS)]


def freeze(run):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving an existing execution at {run}")
    if verify_freeze(REFERENCE) != REFERENCE_DIGEST or sha(SCORER) != SCORER_DIGEST:
        raise ValueError("Native runtime lineage or author OCR evaluator differs from its pin")
    data_freeze_digest = verify_freeze(FRESH)
    items = read(MANIFEST)["items"]
    parents = len(items)
    if not 2 <= parents <= 128 or len({r["parent"] for r in items}) != parents:
        raise ValueError("A bounded and unique external panel with two gate fixtures is required")
    counts = {"gate": 10, "qa": 3 * parents}
    subprocess.run([*worker(run), "--preflight"], cwd=SOURCE,
                   env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if receipt["manifest_sha256"] != sha(MANIFEST) or receipt["expected_counts"] != counts:
        raise ValueError("CPU preflight does not bind the frozen external inputs and budget")

    paths = {preflight, REFERENCE / "freeze.json", SCORER, *(p for p in FRESH.rglob("*") if p.is_file())}
    paths.update(INVENTORY / name for name in ("annotations.jsonl", "inventory.json", "zip_index.json"))
    stage = run / "stage.json"
    save(stage, {"scope": "out-of-project lexical OCR confirmation, no prior local model outcomes",
                 "counts": counts, "data_freeze_sha256": data_freeze_digest,
                 "post_load_seconds": POST_LOAD_SECONDS, "training": False})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    entries = sorted((SOURCE / "scripts" / PACKAGE).glob("*.py"))
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))

    native = read(REFERENCE / "freeze.json")["files"]
    rows = [row for row in native if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]]
    if not any(row.get("verified_weight_stat") for row in rows):
        raise ValueError("The inherited native model has no verified weight receipt")
    rows.extend({"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths))
    save(run / "freeze.json", {"files": rows, "runtime_reference_freeze_sha256": REFERENCE_DIGEST,
                               "official_scorer_sha256": SCORER_DIGEST})
    return verify_freeze(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "run_20261202")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(OUTPUT) or run == OUTPUT or any(run.is_relative_to(path) for path in (FRESH, INVENTORY)):
        parser.error(f"Use an independent run directory under {OUTPUT}")
    digest = verify_freeze(run) if args.start_frozen else freeze(run)
    print(f"Frozen external same-pixel study {digest}", flush=True)
    if not args.freeze_only:
        report = [*BASE, f"scripts.{PACKAGE}.report", *arguments(run), "--official-scorer", str(SCORER)]
        execute_bound(run, digest, worker(run), report, "External OCR", post_load_seconds=POST_LOAD_SECONDS)
