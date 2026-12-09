"""Freeze and run the four-pair Qwen3 native acquisition replication."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import subprocess

from scripts.rres_budget_boundary.launch import OUTPUT
from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze


PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl_clean/bin/python")
SITE = PYTHON.parents[1] / "lib/python3.10/site-packages"
MODEL = Path("/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
PREP = OUTPUT / "cpu_collision_crops_20261202"
REFERENCE = OUTPUT / "collision_crops_20261202"
WEIGHTS = OUTPUT / "cpu_qwen3_collision_weights_20261202.json"
PROTOCOL = "rres_collision_qwen3_protocol_20261202.md"
RUNTIME = ("PIL/Image.py", "PIL/_version.py", "PIL/_imaging.cpython-310-x86_64-linux-gnu.so",
           "torch/__init__.py", "torch/version.py", "torch/nn/functional.py", "torch/_C.cpython-310-x86_64-linux-gnu.so",
           "transformers/generation/utils.py", "transformers/generation/configuration_utils.py",
           "transformers/generation/stopping_criteria.py", "transformers/modeling_utils.py", "transformers/cache_utils.py",
           "transformers/models/qwen3_vl/modeling_qwen3_vl.py", "transformers/models/qwen3_vl/processing_qwen3_vl.py",
           "transformers/models/qwen3_vl/configuration_qwen3_vl.py", "transformers/models/qwen2/tokenization_qwen2_fast.py",
           "transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py", "transformers/image_processing_utils_fast.py")
EXPECTED, SECONDS = {"qa": 16}, 420


def freeze(run, cmd):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "launch.json")):
        raise FileExistsError(f"Preserving the existing run {run}")
    prep_sha = verify_freeze(PREP)
    reference_sha = verify_freeze(REFERENCE)
    report = REFERENCE / "analysis/report.json"
    if (read(report)["source_both_correct_parents"] < 3 or read(report)["low_exact_replay_parents"] != 4
            or read(report)["manifest_sha256"] != sha(PREP / "manifest.json")):
        raise ValueError("The predecessor has not passed the source acquisition witness gate")
    weights = read(WEIGHTS)
    if weights["model_snapshot"] != str(MODEL) or weights["index_sha256"] != sha(MODEL / "model.safetensors.index.json"):
        raise ValueError("Qwen3 model or weight index differs from its receipt")
    subprocess.run([*cmd, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    receipt = read(preflight)
    if receipt["manifest_sha256"] != sha(PREP / "manifest.json") or receipt["expected_counts"] != EXPECTED:
        raise ValueError("Expected CPU inputs bound to all 16 frozen requests")

    paths = {PYTHON.resolve(), WEIGHTS, preflight, report, PREP / "freeze.json", REFERENCE / "freeze.json"}
    paths.update(SITE / name for name in RUNTIME)
    paths.update(p for p in MODEL.iterdir() if p.is_file() and not p.name.endswith(".safetensors"))
    stage = run / "stage.json"
    save(stage, {"scope": "same constructed cohort, model replication", "counts": EXPECTED, "training": False,
                 "post_load_seconds": SECONDS, "preparation_freeze_sha256": prep_sha, "reference_freeze_sha256": reference_sha})
    paths.add(stage)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(shutil.copy2(SOURCE.parent / "docs" / name, navigation / name)))
    package = SOURCE / "scripts/rres_budget_boundary"
    for source in sorted(local_sources([package / "qwen3_collision.py", package / "qwen3_launch.py"])):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in [*read(PREP / "freeze.json")["files"], *weights["weight_verification"]]}
    rows.update({str(path): {"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths})
    save(run / "freeze.json", {"files": [rows[path] for path in sorted(rows)], "checkpoint": str(MODEL)})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT / "qwen3_collision_20261202")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only", action="store_true")
    modes.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or run.name.startswith("cpu_"):
        parser.error(f"Use an independent run directory in {OUTPUT}")
    cmd = [str(PYTHON), "-B", "-u", "-m", "scripts.rres_budget_boundary.qwen3_collision",
           "--manifest", str(PREP / "manifest.json"), "--run-dir", str(run), "--seconds", str(SECONDS)]
    digest = verify_freeze(run) if args.start_frozen else freeze(run, cmd)
    print(f"Frozen Qwen3 source acquisition replication {digest}", flush=True)
    if not args.freeze_only:
        execute_bound(run, digest, cmd, [*cmd, "--report-only"], "Qwen3 collision source", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
