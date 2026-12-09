"""Freeze and score a bounded GLM source-sampling transfer pilot."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess

from scripts.rres_merger_crossover.launch import SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stvqa_receiver_confirm_launch import METRIC_SOURCE, PREP, RUN as QWEN_RUN
from scripts.rres_roi_readout.stvqa_transfer_report import anls
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote


ROOT = QWEN_RUN.parent
RUN = ROOT / "stvqa_receiver_glm_pilot_20261202"
MODEL = Path("/data/models/modelscope/hub/models/ZhipuAI/GLM-4___1V-9B-Thinking")
PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl/bin/python")
PROOF = ROOT / "cpu_stvqa_receiver_glm_feasibility_20261202/report_cu126_environment.json"
PROOF_SHA = "bbce88e155f0d38140295c52f9af03aa442d153045d3219ed3bdb5975715ef8b"
PROTOCOL = SOURCE.parent / "docs/rres_roi_stvqa_glm_pilot_20261202.md"
ARMS = ("low_112", "src_112", "half_112")
SECONDS = 1200


def binding(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def freeze(run, command):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json")):
        raise FileExistsError(f"Preserving the existing GLM attempt at {run}")
    if sha(PROOF) != PROOF_SHA:
        raise ValueError("Pinned model-free CUDA-12.6 GLM CPU replay changed")
    parent_freeze = verify_freeze(QWEN_RUN)
    data = read(PROOF)
    selected = [row["id"] for row in data["rows"]]
    if len(set(selected)) != data["parents"] or data["parents"] != 4 or data["gpu_requests"] or data["outcome_or_reference_answers_accessed"]:
        raise ValueError("Expected four model-free, outcome-blind parent choices")
    subprocess.run([*command, "--preflight"], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    preflight = run / "worker_preflight.json"
    stage = run / "stage.json"
    save(stage, {"trial": "small cross-architecture feasibility pilot on the frozen Qwen cohort", "training": False,
                 "qwen_freeze_sha256": parent_freeze, "proof_sha256": PROOF_SHA, "parents": selected,
                 "arms": ARMS, "post_load_seconds": SECONDS, "qa_requests": 12,
                 "manifest_path": str(PREP / "manifest.json"), "metric_path": str(METRIC_SOURCE), "proof_path": str(PROOF)})
    paths = {stage, preflight, PROOF, METRIC_SOURCE, QWEN_RUN / "freeze.json"}
    for name, expected in read(METRIC_SOURCE)["files_sha256"].items():
        path = METRIC_SOURCE.with_name(name)
        if sha(path) != expected:
            raise ValueError("The official ST-VQA evaluation evidence changed")
        paths.add(path)
    snapshot = run / "snapshot/Qwen_vl"
    navigation = snapshot.parent / "navigation"
    navigation.mkdir(parents=True)
    for source in (PROTOCOL, PROTOCOL.with_name("RESEARCH_CURRENT.md")):
        paths.add(Path(shutil.copy2(source, navigation / source.name)))
    entry = SOURCE / "scripts/rres_roi_readout"
    for source in local_sources([entry / f"stvqa_receiver_glm_{name}.py" for name in ("launch", "worker")]):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    rows = {row["path"]: row for row in data["inputs"]}
    rows.update({str(path): binding(path) for path in paths})
    rows.update({row["path"]: {**row, "verified_weight_stat": True} for row in data["model_checkpoint_shard_stats"]})
    save(run / "freeze.json", {"files": [rows[key] for key in sorted(rows)], "qwen_freeze_sha256": parent_freeze})
    return verify_freeze(run)


def analyze(run):
    digest = verify_freeze(run)
    state, stage = (read(run / file) for file in ("status.json", "stage.json"))
    if state["stage"] != "complete":
        raise ValueError("Only report after the real GLM job reaches a complete terminal state")
    manifest, proof_path, metric = (Path(stage[key]) for key in ("manifest_path", "proof_path", "metric_path"))
    items = {row["id"]: row for row in read(manifest)["items"]}
    path = run / "requests.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    crossing = {(uid, arm) for uid in stage["parents"] for arm in ARMS}
    if len(records) != len(crossing) or {(r["id"], r["arm"]) for r in records} != crossing:
        raise ValueError("Expected all 12 registered GLM requests")
    proof = {row["id"]: row for row in read(proof_path)["rows"]}
    scores = {}
    for row in records:
        uid, arm = row["id"], row["arm"]
        want = proof[uid]["arms"][arm]
        if (row["parent"] != items[uid]["parent"] or row["vision_calls"] != 1
                or row["grids"] != want["grid_thw"] or row["visual_k"] != want["visual_k"]
                or not all(row["runtime_integrity"].values())):
            raise ValueError(f"Actual GLM input or vision execution changed at {uid}/{arm}")
        aliases = items[uid]["answers"]
        answer = "" if row["answer_absent"] else row["answer"]
        scores[uid, arm] = {"id": uid, "arm": arm, "height_band": items[uid]["height_band"],
                            "answer": answer, "anls": anls(answer, aliases),
                            "normalized_exact": normalized_vote(answer) in {normalized_vote(alias) for alias in aliases},
                            "truncated": row["truncated"], "answer_absent": row["answer_absent"],
                            "generated_tokens": row["generated_tokens"], "visible_answer_tokens": row["visible_answer_tokens"]}
    groups = {arm: [scores[uid, arm] for uid in stage["parents"]] for arm in ARMS}
    by_arm = {arm: {"anls_pct": 100 * sum(row["anls"] for row in rows) / len(rows),
                    "normalized_exact_correct": sum(row["normalized_exact"] for row in rows),
                    "truncated": sum(row["truncated"] for row in rows), "answer_absent": sum(row["answer_absent"] for row in rows)}
              for arm, rows in groups.items()}
    result = {"scope": "Four Qwen-exposed photos selected before Qwen results, using a different visual and text model",
              "training": False, "parents": len(stage["parents"]), "qa_requests": len(records),
              "by_height_band": dict(Counter(items[uid]["height_band"] for uid in stage["parents"])),
              "by_arm": by_arm, "scope_limits": "Technical architecture-transfer pilot; capped native reasoning, no formal effect test",
              "reporting_metric_source_sha256": sha(metric), "manifest_sha256": sha(manifest),
              "freeze_sha256": digest, "request_ledger_sha256": sha(path), "quality_rows": list(scores.values())}
    save(run / "analysis/report.json", result)
    print(by_arm, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.report_only:
        analyze(run)
        return
    if run.parent != ROOT or run.name.startswith("cpu_"):
        parser.error(f"Use an isolated run under {ROOT}")
    base = [str(PYTHON), "-B", "-u", "-m"]
    command = [*base, "scripts.rres_roi_readout.stvqa_receiver_glm_worker", "--manifest", str(PREP / "manifest.json"),
               "--qwen-run", str(QWEN_RUN), "--proof", str(PROOF), "--run-dir", str(run),
               "--model", str(MODEL), "--seconds", str(SECONDS)]
    report = [*base, "scripts.rres_roi_readout.stvqa_receiver_glm_launch", "--report-only", "--run-dir", str(run)]
    digest = freeze(run, command)
    print(f"Frozen GLM receiver pilot {digest}", flush=True)
    execute_bound(run, digest, command, report, "GLM receiver pilot", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
