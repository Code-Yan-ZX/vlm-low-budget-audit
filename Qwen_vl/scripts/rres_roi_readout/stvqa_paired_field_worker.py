"""Run the frozen two-question ST-VQA field interventions on Qwen2.5-VL."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
import os
from pathlib import Path
import time
import traceback

from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_report import check_ingress
from scripts.rres_roi_readout.stvqa_paired_field_preflight import ARMS, CROPS, prepare, raster_pair, verify_inputs


STUDY = "stvqa_paired_field_source_20261202"
GATE_SALT = f"{STUDY}/gate"
COUNTS = {"gate": 24, "qa": 228, "timing": 0}
MODEL_IDENTITY = ("model_path", "upstream_commit", "dtype", "attn_implementation", "local_files_only",
                  "torch_version", "transformers_version", "qwen_vl_utils_version", "source_sha256",
                  "model_metadata_sha256", "processor_config")
LIVE_LAYOUT = ("prefill_cache_position_sha256", "prefill_attention_mask_shape")
WITNESS_FIELDS = {*dual.VISUAL, *dual.PACKED, *dual.TEXT, "view_rgb_sha256"}


def gate_ids(photos):
    return sorted(photos, key=lambda uid: sha256(f"{GATE_SALT}/{uid}".encode()).digest())[:2]


def load_inputs(prep, rasters, preflight):
    photos, pins = prepare(prep, rasters)
    preflight_pin = verify_freeze(preflight)
    receipt = read(preflight / "report.json")
    expected = receipt["resolved_questions"]
    question_ids = [item["id"] for photo in photos.values() for item in photo["questions"]]
    if (len(photos) != 19 or len(question_ids) != 38 or len(set(question_ids)) != 38
            or set(question_ids) != expected.keys()
            or receipt["stage"] != "exact_cpu_processor_replay" or receipt["gpu_requests"] != 0
            or receipt["source_freezes"] != pins or receipt["arms"] != list(ARMS)
            or receipt["parents"] != len(photos) or receipt["questions"] != len(question_ids)
            or receipt["rgb_replays"] != COUNTS["qa"] or receipt["packed_replays"] != COUNTS["qa"]):
        raise ValueError("The CPU receipt must cover all 19 registered parents and 228 inputs")
    for photo in photos.values():
        witness = {item["id"]: expected[item["id"]] for item in photo["questions"]}
        if any(set(arms) != set(ARMS) or any(row.keys() != WITNESS_FIELDS for row in arms.values())
               for arms in witness.values()):
            raise ValueError(f"Incomplete CPU witness at {photo['id']}")
        verify_inputs(witness)
    panel = {"study_kind": STUDY, "manifest_sha256": sha(prep / "manifest.json"),
             "source_freezes": {**pins, preflight.name: preflight_pin}, "parents": len(photos),
             "questions": len(question_ids), "gate_ids": gate_ids(photos), "gate_rank_salt": GATE_SALT,
             "counts": dict(COUNTS), "arms": list(ARMS)}
    return photos, panel, expected


def audit_family(photo, rows, expected):
    items = {item["id"]: item for item in dual.question_items(photo)}
    if rows.keys() != items.keys() or any(set(arms) != set(ARMS) for arms in rows.values()):
        raise ValueError(f"The request ledger is incomplete at {photo['id']}")
    for uid, arms in rows.items():
        for arm, row in arms.items():
            if (row["family_id"] != photo["id"] or row["id"] != uid or row["arm"] != arm
                    or row["kind"] not in ("gate", "qa") or row["repeat"] is not None
                    or row["status"] != "complete" or row["force_length"] is not False
                    or row["max_new_tokens"] != operational.CAP):
                raise ValueError(f"Registered family or natural decoding changed at {uid}/{arm}")
            check_ingress(row, items[uid], arm)
            mismatches = [key for key, value in expected[uid][arm].items() if row.get(key) != value]
            if mismatches:
                raise ValueError(f"Live intake differs from the CPU witness at {uid}/{arm}: {mismatches}")
        local = [arms[arm] for arm in CROPS]
        for key in LIVE_LAYOUT:
            if local[0][key] is None or any(row[key] != local[0][key] for row in local):
                raise ValueError(f"Live generation layout differs at {uid}: {key}")
        if len({row["crop_rgb_sha256"] for row in local}) != len(CROPS):
            raise ValueError(f"An intervention did not change the live local RGB at {uid}")
    verify_inputs(rows)


def run_family(engine, photo, kind, deadline, *, record, expected, pair_loader):
    items = {item["id"]: item for item in dual.question_items(photo)}
    rows = {uid: {} for uid in items}
    pairs = [(uid, arm) for uid in items for arm in ARMS]
    pairs.sort(key=lambda pair: sha256(f"{STUDY}/{kind}/{photo['id']}/{pair[0]}/{pair[1]}".encode()).digest())
    for uid, arm in pairs:
        if time.perf_counter() >= deadline:
            raise TimeoutError("The registered post-load request deadline expired")
        row = operational.run_request(engine, items[uid], arm, kind, None, deadline,
                                      uniform_baseline=True, pair_loader=pair_loader)
        row["family_id"] = photo["id"]
        record(row)
        if row["status"] != "complete":
            raise RuntimeError(f"Generation failed at {uid}/{arm}")
        rows[uid][arm] = row
    audit_family(photo, rows, expected)


def run(prep, rasters, preflight, run_dir, seconds):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((run_dir / name).exists() for name in ("requests.jsonl", "status.json", "gpu_gates.json")):
        raise FileExistsError(f"Preserving the existing request ledger in {run_dir}")
    digest = verify_freeze(run_dir)
    photos, panel, expected = load_inputs(prep, rasters, preflight)
    panel_path = run_dir / "panel.json"
    stage = read(run_dir / "stage.json")
    runtime_reference = run_dir / "snapshot/runtime_reference.json"
    if (read(panel_path) != panel or stage["panel_sha256"] != sha(panel_path)
            or stage["expected_counts"] != COUNTS or stage["gate_ids"] != panel["gate_ids"]
            or stage["source_freezes"] != panel["source_freezes"] or stage["post_load_seconds"] != seconds
            or stage["training"] is not False or stage["runtime_reference_sha256"] != sha(runtime_reference)):
        raise ValueError("The stage does not bind the registered worker inputs and checkpoint reference")

    progress = {"study_kind": STUDY, "freeze_sha256": digest, "manifest_sha256": panel["manifest_sha256"],
                "panel_sha256": stage["panel_sha256"], "parents": panel["parents"], "questions": panel["questions"],
                "gate_ids": panel["gate_ids"], "arms": ARMS, "expected_counts": dict(COUNTS),
                "counts": dict.fromkeys(COUNTS, 0)}
    gpu, monitor, completed_gates = GPU(), None, []
    pair_loader = partial(raster_pair, prep)

    def record(row):
        append(run_dir / "requests.jsonl", row)
        kind = row["kind"]
        progress["counts"][kind] += 1
        status(run_dir, kind, **progress, current={key: row[key] for key in ("id", "family_id", "arm")})

    try:
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before the frozen checkpoint load")
        monitor = Monitor(gpu, run_dir / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        status(run_dir, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        reference = read(runtime_reference)
        differing = [key for key in MODEL_IDENTITY if engine.metadata[key] != reference[key]]
        if differing:
            raise ValueError(f"Actual Qwen runtime differs from the frozen reference: {differing}")
        save(run_dir / "runtime.json", {**engine.metadata, "study_kind": STUDY, "training": False,
                                       "worker_sha256": sha(Path(__file__)),
                                       "worker_preflight_sha256": sha(preflight / "report.json"),
                                       "reference_runtime_sha256": sha(runtime_reference)})
        deadline = started + seconds
        for uid in panel["gate_ids"]:
            run_family(engine, photos[uid], "gate", deadline, record=record, expected=expected, pair_loader=pair_loader)
            completed_gates.append(uid)
        save(run_dir / "gpu_gates.json", {"passed": True, "gate_ids": completed_gates, "count": progress["counts"]["gate"]})
        for photo in photos.values():
            run_family(engine, photo, "qa", deadline, record=record, expected=expected, pair_loader=pair_loader)
        if progress["counts"] != COUNTS:
            raise ValueError("The registered gate and QA ledger is incomplete")
        status(run_dir, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if not (run_dir / "gpu_gates.json").exists():
            save(run_dir / "gpu_gates.json", {"passed": False, "gate_ids": completed_gates,
                                            "count": progress["counts"]["gate"]})
        status(run_dir, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("prep-dir", "raster-dir", "preflight-dir", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=1200)
    args = parser.parse_args()
    if not 0 < args.seconds <= 1200:
        parser.error("--seconds must be between 1 and 1200")
    run(args.prep_dir.resolve(strict=True), args.raster_dir.resolve(strict=True),
        args.preflight_dir.resolve(strict=True), args.run_dir.resolve(strict=True), args.seconds)
