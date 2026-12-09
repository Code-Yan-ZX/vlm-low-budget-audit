"""Bind and run the ST-VQA dual-original-question union-crop pilot."""

from argparse import ArgumentParser, SUPPRESS
from pathlib import Path
import os
import shutil
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import BASE, SOURCE, execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_report as ledger
from scripts.rres_roi_readout import stvqa_dual_union_report as results
from scripts.rres_roi_readout import stvqa_dual_union_worker as worker
from scripts.rres_roi_readout.launch import OUTPUT, PACKAGE, REFERENCE, REFERENCE_SHA
from scripts.rres_roi_readout.stvqa_transfer_launch import METRIC_SHA, METRIC_SOURCE, RUNTIME_REFERENCE
from scripts.rres_roi_readout.stvqa_transfer_report import load_metric_source


PREP = OUTPUT / "cpu_stvqa_two_question_field_exhaustive_20261202/admitted"
RUN = OUTPUT / "stvqa_dual_union_exhaustive_20261202"
NAVIGATION = SOURCE.parent / "docs"
PROTOCOLS = {"same_line": "rres_roi_stvqa_dual_union_exhaustive_20261202.md",
             "adjacent_line": "rres_roi_stvqa_dual_union_adjacent_20261202.md"}
MODULE = f"scripts.{PACKAGE}.stvqa_dual_union_launch"
SECONDS = 1200
GATE_SALT = f"{worker.STUDY}/gate"
IDENTITY_FIELDS = ("model_path", "upstream_commit", "dtype", "attn_implementation", "local_files_only",
                   "torch_version", "transformers_version", "qwen_vl_utils_version", "source_sha256",
                   "model_metadata_sha256", "processor_config")


def make_panel(manifest, photos):
    if len(photos) not in (16, 24):
        raise ValueError("The completed blind roster must contain exactly 16 or 24 distinct parents")
    gates = sorted(photos, key=lambda uid: worker.operational.digest(f"{GATE_SALT}/{uid}".encode()))[:2]
    per_photo = 2 * len(worker.ARMS)
    return {"study_kind": worker.STUDY, "manifest_sha256": sha(manifest), "parents": len(photos),
            "questions": 2 * len(photos), "gate_ids": gates, "gate_rank_salt": GATE_SALT,
            "counts": {"gate": len(gates) * per_photo, "qa": len(photos) * per_photo, "timing": 0},
            "whole_plus18_policy": "unconditional"}


def admission(prep):
    digest = verify_freeze(prep)
    manifest, audit = prep / "manifest.json", prep / "audit.json"
    pins = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    if any(pins.get(path) != sha(path) for path in (manifest, audit)):
        raise ValueError("The preparation freeze must bind the roster and its physical-carrier audit")
    photos = worker.load_manifest(manifest)
    decision = read(audit)
    ranks = [photo["selection_rank"] for photo in photos.values()]
    qualified = decision["qualified_original_ranks"]
    target = 24 if len(qualified) >= 24 else 16
    layout = decision.get("field_pair_layout", "same_line")
    first = decision["first_window_candidates"]
    reserve = decision["reserve_candidates"]
    remaining = decision["remaining_frozen_metadata_candidates"]
    first_qualified = sum(rank <= first for rank in qualified)
    if layout == "same_line":
        valid_windows = (first, reserve, remaining, first_qualified) == (24, 18, 0, 9)
    elif layout == "adjacent_line":
        valid_windows = (first == 32 and ((reserve, remaining) == (19, 0)
                                          or ((reserve, remaining) == (0, 19) and first_qualified >= 24)))
    else:
        valid_windows = False
    if (decision["status"] != "admitted_before_GPU" or decision["gpu_requests"] != 0
            or decision["qa_model_outcomes_accessed"] is not False or not valid_windows
            or len(qualified) != decision["pooled_qualified_parents"] or qualified != sorted(set(qualified))
            or any(rank < 1 or rank > first + reserve for rank in qualified)
            or first_qualified != decision["first_window_qualified_parents"]
            or len(qualified) - first_qualified != decision["reserve_qualified_parents"]
            or len(ranks) != target or len(ranks) != decision["admitted_parents"]
            or ranks != decision["admitted_original_ranks"] or ranks != qualified[:target]):
        raise ValueError("The admitted photos must remain in the frozen original rank order")
    for uid, photo in photos.items():
        verdict = photo["blind_review"]
        expected_window = "first" if photo["selection_rank"] <= first else "reserve"
        if (photo.get("field_pair_layout", "same_line") != layout or photo["window"] != expected_window
                or verdict["blind_id"] != photo["blind_id"]
                or verdict["decision"] != "accept" or {verdict["q1_tag"], verdict["q2_tag"]} != {"A", "B"}
                or [verdict["q1_tag"], verdict["q2_tag"]] != photo["blind_question_tags"]):
            raise ValueError(f"The recorded blind two-question qualification differs at {uid}")
    panel = make_panel(manifest, photos)
    return digest, manifest, audit, photos, panel


def entry(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}


def expected_witness(path, photos, panel):
    receipt = read(path)
    expected = receipt["resolved_questions"]
    question_ids = {question["id"] for photo in photos.values() for question in photo["questions"]}
    if (receipt["passed"] is not True or receipt["study_kind"] != worker.STUDY
            or receipt["manifest_sha256"] != panel["manifest_sha256"] or receipt["gpu_requests"] != 0
            or receipt["parents"] != panel["parents"] or receipt["questions"] != panel["questions"]
            or receipt["rgb_replays"] != panel["counts"]["qa"] or receipt["packed_replays"] != panel["counts"]["qa"]
            or expected.keys() != question_ids or any(set(arms) != set(worker.ARMS) for arms in expected.values())):
        raise ValueError("Every dual-question arm must have a frozen CPU input witness")
    return expected


def freeze(run, prep):
    if any((run / name).exists() for name in ("freeze.json", "snapshot", "status.json", "worker_preflight.json", "panel.json")):
        raise FileExistsError(f"Preserving the previous preparation or execution in {run}")
    preparation_pin, manifest, audit, photos, panel = admission(prep)
    if verify_freeze(REFERENCE) != REFERENCE_SHA or sha(METRIC_SOURCE) != METRIC_SHA:
        raise ValueError("The frozen Qwen checkpoint/runtime or official metric changed")
    load_metric_source(METRIC_SOURCE)
    metric_files = (METRIC_SOURCE, *(METRIC_SOURCE.with_name(name) for name in read(METRIC_SOURCE)["files_sha256"]))
    preflight, panel_path, stage = (run / name for name in ("worker_preflight.json", "panel.json", "stage.json"))
    save(panel_path, panel)
    subprocess.run([*BASE, f"scripts.{PACKAGE}.stvqa_dual_union_worker", "--manifest", str(manifest),
                    "--receipt", str(preflight)], cwd=SOURCE, env=dict(environment(SOURCE), CUDA_VISIBLE_DEVICES=""), check=True)
    expected_witness(preflight, photos, panel)
    save(stage, {"scope": "ST-VQA two original questions per photo with identical within-arm vision",
                 "training": False, "study_kind": worker.STUDY, "post_load_seconds": SECONDS,
                 "manifest_sha256": panel["manifest_sha256"], "panel_sha256": sha(panel_path),
                 "preparation_freeze_sha256": preparation_pin, "admission_audit_sha256": sha(audit),
                 "metric_sha256": METRIC_SHA, "counts": panel["counts"]})

    snapshot = run / "snapshot" / "Qwen_vl"
    navigation = snapshot.parent / "navigation"
    metric_dir = snapshot.parent / "metric"
    navigation.mkdir(parents=True)
    metric_dir.mkdir()
    paths = {panel_path, preflight, stage, prep / "freeze.json", REFERENCE / "freeze.json", RUNTIME_REFERENCE}
    layout = read(audit).get("field_pair_layout", "same_line")
    protocols = ("rres_roi_stvqa_dual_union_20261202.md", PROTOCOLS[layout], "RESEARCH_CURRENT.md")
    paths.update(Path(shutil.copy2(NAVIGATION / name, navigation / name)) for name in protocols)
    paths.update(Path(shutil.copy2(source, metric_dir / source.name)) for source in metric_files)
    package = SOURCE / "scripts" / PACKAGE
    entries = [package / f"stvqa_dual_union_{name}.py" for name in ("launch", "worker", "report")]
    for source in sorted(local_sources(entries) | {SOURCE / "model/pruner.py"}):
        target = snapshot / source.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(source, target)))
    pins = {row["path"]: row for row in read(REFERENCE / "freeze.json")["files"]
            if Path(row["path"]).is_relative_to(MODEL) or Path(row["path"]).is_relative_to(UPSTREAM)
            or "/site-packages/" in row["path"]}
    if not any(row.get("verified_weight_stat") for row in pins.values()):
        raise ValueError("Frozen Qwen checkpoint shards are required")
    pins.update({row["path"]: row for row in read(prep / "freeze.json")["files"]})
    pins.update({str(path): entry(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[path] for path in sorted(pins)], "reference_freeze_sha256": REFERENCE_SHA})
    return verify_freeze(run)


def bound_inputs(run, prep):
    digest = verify_freeze(run)
    preparation_pin, manifest, audit, photos, panel = admission(prep)
    saved_panel, stage = read(run / "panel.json"), read(run / "stage.json")
    if (saved_panel != panel or stage["panel_sha256"] != sha(run / "panel.json")
            or stage["manifest_sha256"] != sha(manifest) or stage["study_kind"] != worker.STUDY
            or stage["preparation_freeze_sha256"] != preparation_pin or stage["admission_audit_sha256"] != sha(audit)
            or stage["metric_sha256"] != METRIC_SHA or stage["post_load_seconds"] != SECONDS
            or stage["counts"] != panel["counts"] or stage["training"] is not False):
        raise ValueError("Requested inputs do not match the originally frozen dual-question run")
    expected = expected_witness(run / "worker_preflight.json", photos, panel)
    return digest, audit, photos, panel, expected


def run_worker(run, prep):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((run / name).exists() for name in ("status.json", "requests.jsonl", "gpu_gates.json")):
        raise FileExistsError(f"Preserving the registered GPU attempt in {run}")
    digest, _, photos, panel, expected = bound_inputs(run, prep)
    progress = {"freeze_sha256": digest, "manifest_sha256": panel["manifest_sha256"],
                "study_kind": worker.STUDY, "parents": panel["parents"], "questions": panel["questions"],
                "gate_ids": panel["gate_ids"], "expected_counts": panel["counts"],
                "counts": dict.fromkeys(panel["counts"], 0)}
    gpu, monitor, completed_gates = GPU(), None, []

    def record(row):
        append(run / "requests.jsonl", row)
        kind = row["kind"]
        progress["counts"][kind] += 1
        status(run, kind, **progress, current={key: row[key] for key in ("id", "family_id", "arm")})

    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before the frozen checkpoint load")
        monitor = Monitor(gpu, run / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(run, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        reference = read(RUNTIME_REFERENCE)
        differing_fields = [key for key in IDENTITY_FIELDS if engine.metadata[key] != reference[key]]
        if differing_fields:
            raise ValueError(f"Actual Qwen runtime differs from the frozen reference: {differing_fields}")
        save(run / "runtime.json", {**engine.metadata, "study_kind": worker.STUDY, "training": False,
                                    "worker_sha256": sha(Path(worker.__file__)),
                                    "worker_preflight_sha256": sha(run / "worker_preflight.json"),
                                    "reference_runtime_sha256": sha(RUNTIME_REFERENCE), "oracle_crop_box_given": True})
        deadline = started + SECONDS
        for uid in panel["gate_ids"]:
            worker.run_family(engine, photos[uid], "gate", deadline, record=record, expected=expected)
            completed_gates.append(uid)
        save(run / "gpu_gates.json", {"passed": True, "gate_ids": completed_gates, "count": progress["counts"]["gate"]})
        for photo in photos.values():
            worker.run_family(engine, photo, "qa", deadline, record=record, expected=expected)
        if progress["counts"] != panel["counts"]:
            raise ValueError("The dual-question request ledger is incomplete")
        status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if progress["counts"]["gate"] and not (run / "gpu_gates.json").exists():
            save(run / "gpu_gates.json", {"passed": False, "gate_ids": completed_gates, "count": progress["counts"]["gate"]})
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


def audit(run, prep):
    digest, admission_audit, photos, panel, expected = bound_inputs(run, prep)
    metric = run / "snapshot" / "metric" / METRIC_SOURCE.name
    load_metric_source(metric, read(run / "freeze.json")["files"])
    state, gates = (read(run / name) for name in ("status.json", "gpu_gates.json"))
    if (state["stage"] != "complete" or state["counts"] != panel["counts"]
            or state["expected_counts"] != panel["counts"] or state["freeze_sha256"] != digest
            or state["manifest_sha256"] != panel["manifest_sha256"] or state["gate_ids"] != panel["gate_ids"]
            or gates != {"passed": True, "gate_ids": panel["gate_ids"], "count": panel["counts"]["gate"]}):
        raise ValueError("The run or actual two-photo ingress gate did not complete as bound")
    request_path = run / "requests.jsonl"
    records = ledger.load_rows(request_path)
    pending = {("qa", question["id"], arm, None) for photo in photos.values()
               for question in photo["questions"] for arm in worker.ARMS}
    pending.update(("gate", question["id"], arm, None) for uid in panel["gate_ids"]
                   for question in photos[uid]["questions"] for arm in worker.ARMS)
    if pending != records.keys():
        raise ValueError("The recorded requests differ from the exact registered gate and QA sets")
    scores = []
    for kind, ids in (("gate", panel["gate_ids"]), ("qa", photos)):
        for uid in ids:
            photo = photos[uid]
            requests = {}
            for item in worker.question_items(photo):
                qid = item["id"]
                requests[qid] = {}
                for arm in worker.ARMS:
                    row = records[kind, qid, arm, None]
                    ledger.check_ingress(row, item, arm)
                    if (row["family_id"] != uid or row["force_length"] is not False
                            or row["max_new_tokens"] != worker.operational.CAP):
                        raise ValueError(f"Registered family or natural decode changed at {qid}/{arm}")
                    requests[qid][arm] = row
            if kind == "gate":
                worker.verify_family(requests, expected=expected)
            else:
                scores.append(results.audit_and_score_family(photo, requests, expected))
    proof = {"freeze_sha256": digest, "requests_sha256": sha(request_path), "metric_sha256": sha(metric),
             "manifest_sha256": panel["manifest_sha256"], "admission_audit_sha256": sha(admission_audit),
             "gate_ids": panel["gate_ids"], "actual_requests": panel["counts"], "training": False,
             "exact_within_arm_visual_input": True}
    return {"study_kind": worker.STUDY, "proof": proof, "admission": read(admission_audit),
            "scores": results.compare_families(scores), "per_family": scores}


def write_report(run, prep):
    path = run / "analysis" / "report.json"
    if path.exists():
        raise FileExistsError(f"Preserving the original report in {run}")
    report = audit(run, prep)
    save(path, report)
    print(f"Audited {report['scores']['parents']} dual-question parents with exact within-arm vision", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--prep-dir", type=Path, default=PREP)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze-only", action="store_true")
    mode.add_argument("--start-frozen", action="store_true")
    mode.add_argument("--gpu-worker", action="store_true", help=SUPPRESS)
    mode.add_argument("--write-report", action="store_true", help=SUPPRESS)
    args = parser.parse_args()
    run, prep = args.run_dir.resolve(), args.prep_dir.resolve(strict=True)
    if run.parent != OUTPUT or run.name.startswith("cpu_") or prep == OUTPUT or not prep.is_relative_to(OUTPUT):
        parser.error(f"Use separate admitted preparation and run directories under {OUTPUT}")
    if args.gpu_worker:
        run_worker(run, prep)
    elif args.write_report:
        write_report(run, prep)
    else:
        digest = bound_inputs(run, prep)[0] if args.start_frozen else freeze(run, prep)
        print(f"Frozen ST-VQA dual-question comparison {digest}", flush=True)
        if not args.freeze_only:
            command = [*BASE, MODULE, "--run-dir", str(run), "--prep-dir", str(prep)]
            execute_bound(run, digest, [*command, "--gpu-worker"], [*command, "--write-report"],
                          "ST-VQA dual original questions", post_load_seconds=SECONDS)


if __name__ == "__main__":
    main()
