"""Recompute the GLM report in an isolated CPU-only freeze of the terminal ledger."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_glm_report as scorer


ARTIFACTS = ("freeze.json", "requests.jsonl", "status.json", "runtime.json", "gpu_gates.json")
MODULE = "scripts.rres_roi_readout.source_lowfail_glm_score_recovery"
CORRECTION = "Limit the publisher metric proof map to SHA-256 pins while retaining stat validation for GLM weight shards."


def bind(path):
    return {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}


def prepare(run, output):
    state = read(run / "status.json")
    if state["stage"] != "complete" or state["freeze_sha256"] != verify_freeze(run):
        raise ValueError("Only recover metrics from a verified terminal GLM inference ledger")
    if output == run or output.is_relative_to(run):
        raise ValueError("The scoring attempt requires a directory outside the inference run")
    output.mkdir(exist_ok=False)
    artifacts = {name: sha(run / name) for name in ARTIFACTS}
    original, snapshot = run / "snapshot/Qwen_vl", output / "snapshot/Qwen_vl"
    original_pins = {Path(row["path"]): row.get("sha256") for row in read(run / "freeze.json")["files"]}
    scorer_rel = Path("scripts/rres_roi_readout/source_lowfail_glm_report.py")
    driver_rel = scorer_rel.with_name("source_lowfail_glm_score_recovery.py")
    paths = {run / name for name in ARTIFACTS}
    for source in sorted(original.rglob("*.py")):
        if original_pins.get(source) != sha(source):
            raise ValueError(f"The archived inference snapshot contains an unbound Python file at {source}")
        relative = source.relative_to(original)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(scorer.__file__ if relative == scorer_rel else source, target)))
    paths.add(Path(copy2(__file__, snapshot / driver_rel)))
    stage = output / "stage.json"
    save(stage, {"purpose": "isolated CPU scoring of completed GPU evidence", "gpu_run": str(run),
                 "gpu_artifact_sha256": artifacts, "correction": CORRECTION,
                 "inference_time_scorer_sha256": original_pins[original / scorer_rel],
                 "corrected_scorer_sha256": sha(snapshot / scorer_rel), "gpu_requests": 0,
                 "training": False, "python": sys.executable})
    paths.update((stage, Path(sys.executable).resolve()))
    save(output / "freeze.json", {"files": [bind(path) for path in sorted(paths)]})
    verify_freeze(output)
    subprocess.run([sys.executable, "-B", "-m", MODULE, "--output", str(output), "--execute-frozen"], cwd=snapshot,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(snapshot)}, check=True)


def execute(output):
    freeze = verify_freeze(output)
    stage = read(output / "stage.json")
    run = Path(stage["gpu_run"]).resolve(strict=True)
    if (Path(scorer.__file__).resolve() != output / "snapshot/Qwen_vl/scripts/rres_roi_readout/source_lowfail_glm_report.py"
            or sha(scorer.__file__) != stage["corrected_scorer_sha256"] or stage["python"] != sys.executable
            or any(sha(run / name) != stage["gpu_artifact_sha256"][name] for name in ARTIFACTS)):
        raise ValueError("The corrected scoring implementation or terminal inference evidence changed")
    report = scorer.audit(run)
    report["scoring_recovery"] = {"freeze_sha256": freeze, "gpu_run": str(run), "gpu_requests": 0,
                                  "scorer_sha256": stage["corrected_scorer_sha256"], "correction": CORRECTION}
    path = output / "analysis/report.json"
    document = path.with_suffix(".md")
    if path.exists() or document.exists():
        raise FileExistsError(f"Preserving existing recovered report at {path}")
    save(path, report)
    document.write_text(scorer.markdown(report, ledger_link=os.path.relpath(run / "requests.jsonl", path.parent)), encoding="utf-8")
    save(output / "status.json", {"stage": "complete", "freeze_sha256": freeze, "gpu_requests": 0,
                                  "report_sha256": sha(path), "markdown_sha256": sha(document)})
    print(json.dumps(report["paths"], ensure_ascii=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-frozen", action="store_true")
    args = parser.parse_args()
    if args.execute_frozen == bool(args.run_dir):
        parser.error("Provide --run-dir when preparing or --execute-frozen for the prepared snapshot")
    if args.execute_frozen:
        execute(args.output.resolve(strict=True))
    else:
        prepare(args.run_dir.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
