"""Bind and execute the frozen ten-parent GLM comparison on the shared A40."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_glm_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE
from scripts.rres_roi_readout.source_lowfail_positions_glm_preflight import ARCHIVE, PYTHON
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE


RUN = OUTPUT / "source_lowfail_glm_transfer_20261202"
WINDOW = OUTPUT / "cpu_source_lowfail_glm_window_20261202"
PROOF = OUTPUT / "cpu_source_lowfail_positions_glm_preflight_20261202"
POSITIONS = OUTPUT / "cpu_source_lowfail_positions_20261202"
POSITION_RUN = OUTPUT / "source_lowfail_positions_20261202"
PROTOCOL = SOURCE.parent / "docs/rres_roi_source_lowfail_glm_20261202.md"
PREFIX = f"scripts.{PACKAGE}.source_lowfail_glm_"
BASE = [str(PYTHON), "-B", "-u", "-m"]


def freeze(run, launch):
    if sha(METRIC_SOURCE) != METRIC_SHA:
        raise ValueError("Publisher ANLS receipt differs from the established scored comparisons")
    run.mkdir(parents=True, exist_ok=False)
    snapshot = run / "snapshot"
    navigation = snapshot / "navigation"
    metric = snapshot / "metric"
    navigation.mkdir(parents=True)
    metric.mkdir()
    stage_path, panel_path = (run / name for name in ("stage.json", "panel.json"))
    metric_path = Path(copy2(METRIC_SOURCE, metric / METRIC_SOURCE.name))
    stage = {"study_kind": worker.STUDY, "training": False, "window_dir": str(WINDOW), "proof_dir": str(PROOF),
             "positions_dir": str(POSITIONS), "position_run": str(POSITION_RUN), "metric_path": str(metric_path),
             "physical_receipt": str(ARCHIVE), "runtime_seconds_limit": worker.SECONDS}
    save(stage_path, stage)
    _, panel, _ = worker.load_inputs(run)
    save(panel_path, panel)
    save(stage_path, {**stage, "panel_sha256": sha(panel_path)})
    subprocess.run([*launch, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    receipt = run / "worker_preflight.json"
    if any(read(receipt)[key] != value for key, value in panel.items()):
        raise ValueError("CPU replay does not bind the registered ten-parent panel")

    files = {stage_path, panel_path, receipt, metric_path, ARCHIVE,
             Path(copy2(PROTOCOL, navigation / PROTOCOL.name)),
             Path(copy2(PROTOCOL.with_name("RESEARCH_CURRENT.md"), navigation / "RESEARCH_CURRENT.md")),
             WINDOW / "freeze.json", WINDOW / "window.json", PROOF / "freeze.json", PROOF / "report.json",
             POSITIONS / "freeze.json", POSITIONS / "manifest.json", POSITION_RUN / "freeze.json",
             POSITION_RUN / "requests.jsonl", POSITION_RUN / "status.json", POSITION_RUN / "analysis/report.json"}
    for name, expected in read(METRIC_SOURCE)["files_sha256"].items():
        source = METRIC_SOURCE.with_name(name)
        if sha(source) != expected:
            raise ValueError(f"The publisher scoring dependency changed at {source}")
        files.add(Path(copy2(source, metric / name)))
    entries = [SOURCE / "scripts" / PACKAGE / f"source_lowfail_glm_{name}.py" for name in ("worker", "report", "launch")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / "Qwen_vl" / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))
    pins = {row["path"]: row for row in read(PROOF / "freeze.json")["files"]}
    if sum(bool(pin.get("verified_weight_stat")) for pin in pins.values()) != 4:
        raise ValueError("Frozen GLM evidence omits the four weight shards")
    pins.update({str(path): bind(path) for path in files})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)]})
    return verify_freeze(run)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUTPUT or not run.name.startswith("source_lowfail_glm_transfer_"):
        parser.error(f"Use an isolated GLM output directory beneath {OUTPUT}")
    launch = [*BASE, PREFIX + "worker", "--run-dir", str(run)]
    digest = freeze(run, launch)
    print(f"Frozen GLM position comparison {digest}", flush=True)
    report = [*BASE, PREFIX + "report", "--run-dir", str(run)]
    execute_bound(run, digest, launch, report, "GLM four-arm position replication", post_load_seconds=worker.SECONDS)


if __name__ == "__main__":
    main()
