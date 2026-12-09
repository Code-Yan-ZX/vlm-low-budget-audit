"""Freeze and run the planned natural-text replication on native Qwen3."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_budget_boundary.qwen3_launch import MODEL, PYTHON, SITE, RUNTIME, WEIGHTS
from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_natural_roi.launch import COUNTS, OUTPUT, PACKAGE, PREP, SECONDS
from scripts.rres_repair.common import read, save, sha, verify_freeze


REFERENCE = OUTPUT / "natural_roi_20261202"
REFERENCE_SHA = "f953d375f2b9c2c8920f3702e73387721097e088473bf6a7ef01d22db2d1f5ef"
PROTOCOL = "rres_natural_roi_qwen3_protocol_20261202.md"


def freeze(run, cmd):
    if any((run / file).exists() for file in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving {run}")
    preparation = verify_freeze(PREP)
    if verify_freeze(REFERENCE) != REFERENCE_SHA:
        raise ValueError("Expected the actual Qwen2.5 comparison freeze")
    reference_report = REFERENCE / "analysis/report.json"
    result = read(reference_report)
    manifest = PREP / "manifest.json"
    if (result["decision"] != "replicate_fixed_roi_source_effect" or result["audit"]["manifest_sha256"] != sha(manifest)
            or result["audit"]["counts"] != COUNTS):
        raise ValueError("The prespecified Qwen2.5 source-effect threshold was not met")
    weights = read(WEIGHTS)
    if weights["model_snapshot"] != str(MODEL) or weights["index_sha256"] != sha(MODEL / "model.safetensors.index.json"):
        raise ValueError("Expected the recorded four full Qwen3 checkpoint hashes")
    subprocess.run([*cmd, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if receipt["manifest_sha256"] != sha(manifest) or receipt["expected_counts"] != COUNTS:
        raise ValueError("The CPU stock Qwen3 pack does not bind the frozen panel and exact request count")

    paths = {PYTHON.resolve(), WEIGHTS, preflight, reference_report, REFERENCE / "freeze.json", PREP / "freeze.json"}
    paths.update(SITE / name for name in RUNTIME)
    paths.update(path for path in MODEL.iterdir() if path.is_file() and not path.name.endswith(".safetensors"))
    stage = run / "stage.json"
    save(stage, {"scope": "cross-model replication on the same natural known-field panel", "counts": COUNTS,
                 "training": False, "post_load_seconds": SECONDS, "preparation_freeze_sha256": preparation})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    entries = [SOURCE / "scripts" / PACKAGE / name for name in ("qwen3_launch.py", "qwen3_worker.py", "qwen3_report.py")]
    for source in sorted(local_sources(entries)):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {r["path"]: r for r in [*read(PREP / "freeze.json")["files"], *weights["weight_verification"]]}
    rows.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "checkpoint": str(MODEL),
                               "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "natural_roi_qwen3_20261202")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use an independent run directory under {OUTPUT}")
    entry = [str(PYTHON), "-B", "-u", "-m"]
    request = ["--manifest", str(PREP / "manifest.json"), "--run-dir", str(run)]
    cmd = [*entry, f"scripts.{PACKAGE}.qwen3_worker", *request, "--seconds", str(SECONDS)]
    digest = verify_freeze(run) if args.start_frozen else freeze(run, cmd)
    print(f"Frozen Qwen3 independent natural ROI replication {digest}", flush=True)
    if not args.freeze_only:
        report = [*entry, f"scripts.{PACKAGE}.qwen3_report", *request]
        execute_bound(run, digest, cmd, report, "Natural ROI Qwen3", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
