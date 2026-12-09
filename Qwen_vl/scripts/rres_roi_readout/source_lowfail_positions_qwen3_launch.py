"""Freeze and launch the stock Qwen3 ten-photo position transfer on the shared A40."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.source_lowfail_positions_qwen3_preflight import OUTPUT as PREP
from scripts.rres_roi_readout.stroke_filter_prepare import pin
from scripts.rres_roi_readout.stvqa_transfer_report import load_metric_source


ROOT = SOURCE / "outputs/rres_roi_readout"
OUTPUT = ROOT / "source_lowfail_positions_qwen3_20261202"
WINDOW = ROOT / worker.WINDOW_NAME
METRIC = ROOT / "source_lowfail_positions_20261202/snapshot/metric"
PROTOCOL = "rres_roi_source_lowfail_qwen3_20261202.md"
MODULE = "scripts.rres_roi_readout.source_lowfail_positions_qwen3"


def commands(run):
    prefix = [str(worker.qwen3.PYTHON), "-B", "-u", "-m"]
    return [[*prefix, f"{MODULE}_{name}", "--run-dir", str(run)] for name in ("worker", "report")]


def freeze(run):
    if run.exists():
        raise FileExistsError(f"Preserving the prior Qwen3 run at {run}")
    if verify_freeze(PREP) != worker.CPU_PIN or verify_freeze(WINDOW) != worker.WINDOW_PIN:
        raise ValueError("The admitted CPU preparation or source selection freeze differs")
    manifest, proof = PREP / "manifest.json", PREP / "report.json"
    expected = read(proof)
    items = read(manifest)["items"]
    if (expected["manifest_sha256"] != sha(manifest) or expected["window_freeze_sha256"] != worker.WINDOW_PIN
            or expected["cpu_packs"] != 40 or expected["parents"] != 10 or len(items) != 10 or expected["gpu_requests"]
            or expected["closed_and_complementary_roi_bf16_parents"] != 10 or expected["roi_visual_k"] != 16):
        raise ValueError("Incomplete exact Qwen3 CPU physical contrast")
    metric = load_metric_source(METRIC / "source.json")
    run.mkdir(exist_ok=False)
    snapshot = run / "snapshot/Qwen_vl"
    navigation, metric_dir = (snapshot.parent / name for name in ("navigation", "metric"))
    navigation.mkdir(parents=True)
    metric_dir.mkdir()
    stage = run / "stage.json"
    save(stage, {"study_kind": worker.STUDY, "training": False, "preparation": str(PREP),
                 "scope": "same frozen parents selected using archived Qwen2.5 outcomes, native Qwen3 position contrast",
                 "preparation_freeze_sha256": worker.CPU_PIN, "selection_window": str(WINDOW),
                 "window_freeze_sha256": worker.WINDOW_PIN, "manifest_sha256": sha(manifest), "processor_report_sha256": sha(proof),
                 "checkpoint": str(worker.qwen3.MODEL), "arms": worker.ARMS, "expected_counts": worker.COUNTS,
                 "post_load_seconds": worker.SECONDS, "max_new_tokens": worker.qwen3.CAP,
                 "gate_fixtures": [[items[0]["id"], worker.LOW], [items[-1]["id"], worker.OUTSIDE]]})
    paths = {stage, PREP / "freeze.json", WINDOW / "window.json", WINDOW / "freeze.json"}
    docs = SOURCE.parent / "docs"
    for name in (PROTOCOL, "RESEARCH_CURRENT.md"):
        paths.add(Path(copy2(docs / name, navigation / name)))
    for name in ("source.json", *metric["files_sha256"]):
        paths.add(Path(copy2(METRIC / name, metric_dir / name)))
    package = SOURCE / "scripts/rres_roi_readout"
    entries = [package / f"source_lowfail_positions_qwen3_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries)):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(copy2(source, target)))
    pins = {row["path"]: row for row in read(PREP / "freeze.json")["files"]}
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest = verify_freeze(run)
    command, _ = commands(run)
    subprocess.run([*command, "--preflight-only"], cwd=snapshot, env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    return digest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != ROOT or run.name.startswith("cpu_"):
        parser.error(f"Use an independent Qwen3 comparison directory in {ROOT}")
    if args.freeze_only:
        digest = freeze(run)
        print(f"Frozen Qwen3 four-arm experiment {digest} with 40 CPU packets and zero generation requests", flush=True)
        return
    digest, _, _, _, _ = worker.load_panel(run)
    command, report = commands(run)
    execute_bound(run, digest, command, report, "ST-VQA Qwen3 position transfer", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
