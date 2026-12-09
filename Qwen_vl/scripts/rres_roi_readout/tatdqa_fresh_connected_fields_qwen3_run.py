"""Launch or score a frozen prospective connected-field Qwen3 panel."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2, copytree
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as audit
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout import tatdqa_joint_digit_qwen3_run as joint
from scripts.rres_roi_readout import tatdqa_native_cue_band_qwen3_run as prior
from scripts.rres_roi_readout.stroke_filter_prepare import pin


MODULE = "scripts.rres_roi_readout.tatdqa_fresh_connected_fields_qwen3_run"
STUDY = "tatdqa_fresh_connected_native_labels_with_both_answer_digits_restored_98k"
PREP = joint.ROOT / "cpu_tatdqa_fresh_native_connected_qwen3_preflight_20261203"
PREP_SHA = "90afe7ef7872011fb8e6fdc00d58de7403d9ae434e317e5c194004a74276c84c"
RUNS = {"qa": joint.ROOT / "tatdqa_fresh_native_connected_fields_qwen3_20261203",
        "transcribe": joint.ROOT / "tatdqa_fresh_native_connected_fields_transcribe_qwen3_20261203"}
COUNTS = {"qa": {"qa": 24, "gate": 4}, "transcribe": {"qa": 12, "gate": 4}}
LOCAL_K = [14, 14]
SECONDS = 180


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, cpu, stage = map(read, (mp, pp, sp))
    mode, rows = manifest["mode"], manifest["items"]
    strict = {r["parent"] for r in rows if r["strict_two_numbers_only"]}
    sensitivity = {r["parent"] for r in rows if not r["strict_two_numbers_only"]}
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or stage["mode"] != mode
            or manifest["training"] or stage["training"] or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or len(strict) != 1 or len(sensitivity) != 1 or strict & sensitivity
            or len({r["id"] for r in rows}) != len(rows) or len(rows) * len(prior.ARMS) != COUNTS[mode]["qa"]
            or len({r["parent"] for r in rows}) != 2 or [r["id"] for r in rows] != [r["id"] for r in cpu["rows"]]
            or stage["preparation_freeze_sha256"] != PREP_SHA or stage["expected_counts"] != COUNTS[mode]
            or stage["gate_fixtures"] != prior.gates(rows) or stage["local_visual_k"] != LOCAL_K
            or stage["image_slots"] != 3 or tuple(stage["arms"]) != prior.ARMS or cpu["cpu_packs"] != COUNTS[mode]["qa"]
            or stage["max_new_tokens"] != worker.qwen3.CAP or stage["post_load_seconds"] != SECONDS
            or sha(mp) != stage["manifest_sha256"] or sha(mp) != cpu["manifest_sha256"]
            or sha(pp) != stage["processor_report_sha256"]):
        raise ValueError("Fresh 98-token field/ordinal roster or isolated sensitivity scope changed")
    return digest, stage, rows, cpu, ()


def command(run, action):
    return [str(worker.qwen3.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def freeze(run, prep, mode):
    if verify_freeze(prep) != PREP_SHA or run.exists():
        raise ValueError("Expected fresh CPU packet freeze and new destination")
    mp, pp = prep / "manifest.json", prep / "processor.json"
    planned, all_cpu = read(mp), read(pp)
    rows = planned["studies"][mode]
    run.mkdir(exist_ok=False)
    new_m, new_p, stage = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(new_m, {**{k: v for k, v in planned.items() if k != "studies"}, "items": rows, "mode": mode, "study_kind": STUDY,
                 "scope": "Fresh strict alphabetic-cue page, plus explicitly separate printed-date sensitivity page."})
    save(new_p, {**{k: v for k, v in all_cpu.items() if k not in ("studies", "cpu_packs")}, "rows": all_cpu["studies"][mode],
                 "cpu_packs": all_cpu["cpu_packs"][mode], "manifest_sha256": sha(new_m)})
    save(stage, {"study_kind": STUDY, "mode": mode, "training": False, "arms": prior.ARMS, "gate_fixtures": prior.gates(rows),
                 "expected_counts": COUNTS[mode], "image_slots": 3, "local_visual_k": LOCAL_K, "post_load_seconds": SECONDS,
                 "max_new_tokens": worker.qwen3.CAP, "preparation_freeze_sha256": PREP_SHA,
                 "manifest_sha256": sha(new_m), "processor_report_sha256": sha(new_p)})
    snap = run / "snapshot"
    source_snapshot = prior.RUN / "snapshot"
    verify_freeze(prior.RUN)
    copytree(source_snapshot, snap)
    runtime = snap / "Qwen_vl/scripts/rres_roi_readout" / Path(__file__).name
    copy2(__file__, runtime)
    deps = {row["path"]: row for row in read(prep / "freeze.json")["files"]}
    added = {new_m, new_p, stage, prep / "freeze.json", prior.RUN / "freeze.json", *(p for p in snap.rglob("*") if p.is_file())}
    deps.update({str(path): pin(path) for path in added})
    save(run / "freeze.json", {"files": [deps[key] for key in sorted(deps)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print(f"Fresh native connected {mode} stock freeze {digest}", flush=True)


def score(run, panel_loader=panel):
    items, qa, _, _, evidence = audit.audit(run, panel_loader=panel_loader, require_untruncated=False,
                                          layout_reference_arm=prior.LOW)
    mode = read(run / "manifest.json")["mode"]
    classify = prior.qa_score.classify if mode == "qa" else prior.transcription_class
    groups = {"strict_alphabetic": [], "numeric_date_qualifier_sensitivity": []}
    for item in items:
        key = "strict_alphabetic" if item["strict_two_numbers_only"] else "numeric_date_qualifier_sensitivity"
        responses = qa[item["id"]]
        classes = {arm: "incomplete" if row["truncated"] or not row["answer"].strip() else classify(item, row["answer"])
                   for arm, row in responses.items()}
        groups[key].append({**{k: v for k, v in item.items() if k != "arms"}, "classes": classes,
                            "responses": {arm: row["answer"] for arm, row in responses.items()}})
    result = run / "analysis/report.json"
    if result.exists():
        raise FileExistsError("Preserving existing fresh score report")
    save(result, {"study_kind": STUDY, "mode": mode, "audit": evidence,
                  "strata": {key: {"rows": rows, "classes_by_arm": {arm: dict(Counter(r["classes"][arm] for r in rows))
                                                                     for arm in prior.ARMS},
                                   "real_against_each_control": {arm: dict(Counter(f"{r['classes'][arm]}->{r['classes'][prior.REAL]}"
                                                                                  for r in rows))
                                                                 for arm in (prior.LOW, prior.SHAM)}}
                             for key, rows in groups.items()}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--prep", type=Path, default=PREP)
    cli.add_argument("--mode", choices=tuple(COUNTS), default="qa")
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = (args.run_dir or RUNS[args.mode]).resolve()
    if args.freeze_only:
        freeze(run, args.prep.resolve(strict=True), args.mode)
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        score(run)
    else:
        digest, stage, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      f"Qwen3 fresh connected native {stage['mode']}", post_load_seconds=SECONDS)
