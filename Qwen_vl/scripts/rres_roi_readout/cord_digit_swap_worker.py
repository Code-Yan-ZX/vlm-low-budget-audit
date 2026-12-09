"""Run frozen two-question CORD price edits with audited Qwen2.5-VL input."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import time
import traceback

from scripts.rres_crop_probe.inputs import dimensions
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_report import check_crop_pair, check_ingress
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.stvqa_paired_field_worker import LIVE_LAYOUT, MODEL_IDENTITY, WITNESS_FIELDS


STUDY = "cord_digit_swap_20261202"
ARMS = ("native", "pristine", "sham", "transposed")
CROPS = ARMS[1:]
GATE_SALT = f"{STUDY}/gate"
SECONDS = 1200
PREFLIGHT_STAGE = "exact_cpu_processor_replay"


def order_key(value):
    return sha256(value.encode()).digest()


def gate_ids(photos):
    return sorted(photos, key=lambda uid: order_key(f"{GATE_SALT}/{uid}"))[:1]


def request_order(photo, kind):
    pairs = [(question["id"], arm) for question in photo["questions"] for arm in ARMS]
    return sorted(pairs, key=lambda pair: order_key(f"{STUDY}/{kind}/{photo['id']}/{pair[0]}/{pair[1]}"))


def load_manifest(prep):
    digest = verify_freeze(prep)
    manifest = prep / "manifest.json"
    bound = {Path(row["path"]).resolve(): row.get("sha256") for row in read(prep / "freeze.json")["files"]}
    if bound.get(manifest) != sha(manifest):
        raise ValueError("The prepared CORD roster is not bound by its CPU freeze")
    inventory = read(manifest)
    if inventory["gpu_requests"] != 0:
        raise ValueError("Expected an input-only CORD panel freeze")
    source_questions = {}
    for path in sorted(bound):
        if path.name == "private_index.json":
            for source in read(path)["items"]:
                if source["id"] in source_questions and source_questions[source["id"]] != source["questions"]:
                    raise ValueError(f"Inconsistent staged question text: {source['id']}")
                source_questions[source["id"]] = source["questions"]

    def frozen_path(entry):
        path = (prep / entry["path"]).resolve(strict=True)
        if bound.get(path) != entry["sha256"]:
            raise ValueError(f"Unfrozen or mismatched source raster: {path}")
        return path

    photos = {}
    for item in inventory["items"]:
        uid = item["id"]
        questions = item["questions"]
        if (uid in photos or item["split"] != "train" or len(questions) != 2
                or questions != source_questions.get(uid)
                or len({question["prompt"] for question in questions}) != 2
                or any(not question["question"].strip() or not question["prompt"].strip() for question in questions)
                or set(item["arms"]) != set(ARMS) or item["edited_question_index"] not in (0, 1)):
            raise ValueError(f"Expected a unique TRAIN parent with two fixed questions and four arms: {uid}")
        raw_path = frozen_path(item["raw"])
        edited = item["edited_question_index"]
        other = 1 - edited
        expected = item["expected_prices"]
        if (set(expected) != set(ARMS) or any(len(prices) != 2 for prices in expected.values())
                or len({item["old_price"], item["new_price"], item["other_price"]}) != 3
                or any(expected[arm] != expected["sham"] for arm in ("native", "pristine"))
                or any(expected[arm][other] != item["other_price"] for arm in ARMS)
                or expected["sham"][edited] != item["old_price"]
                or expected["transposed"][edited] != item["new_price"]
                or any(item["new_price"] in question["prompt"] for question in questions)):
            raise ValueError(f"Target or distractor price identity changed at {uid}")
        for arm, spec in item["arms"].items():
            views, slots = spec["views"], 1 if arm == "native" else 2
            grids = [view["grid"] for view in views]
            if (len(views) != slots or spec["image_slots"] != slots or grids != spec["grid_thw"]
                    or sum(prod(grid) for grid in grids) != spec["packed_vision_rows"]
                    or spec["packed_vision_rows"] != 4 * spec["actual_visual_k"]
                    or any(list(dimensions(view["grid"])) != view["wh"] for view in views)):
                raise ValueError(f"Frozen slot, grid, or budget differs at {uid}/{arm}")
            for view in views:
                frozen_path(view)
        native, pristine, sham, transposed = (item["arms"][arm] for arm in ARMS)
        if (not 0 <= native["actual_visual_k"] - pristine["actual_visual_k"] <= 3
                or any(spec["grid_thw"] != pristine["grid_thw"] for spec in (sham, transposed))
                or pristine["grid_thw"][1] != [1, 4, 16]
                or pristine["views"][1]["wh"] != [224, 56]
                or pristine["views"][1]["rgb_sha256"] != sham["views"][1]["rgb_sha256"]
                or pristine["views"][0]["rgb_sha256"] == sham["views"][0]["rgb_sha256"]
                or sham["views"][0] != transposed["views"][0]
                or sham["views"][1]["rgb_sha256"] == transposed["views"][1]["rgb_sha256"]):
            raise ValueError(f"Pristine, masked sham, or digit transposition differs from the matched protocol at {uid}")
        photos[uid] = {**item, "raw_path": str(raw_path)}

    questions = {question["id"] for photo in photos.values() for question in photo["questions"]}
    if not photos or len({photo["parent"] for photo in photos.values()}) != len(photos) or len(questions) != 2 * len(photos):
        raise ValueError("The CORD panel needs at least one receipt with distinct parent and question identities")
    panel = {"study_kind": STUDY, "manifest_sha256": sha(manifest), "source_freeze_sha256": digest,
             "parents": len(photos), "questions": len(questions), "gate_ids": gate_ids(photos),
             "gate_rank_salt": GATE_SALT, "counts": {"gate": 8, "qa": 8 * len(photos), "timing": 0}, "arms": list(ARMS)}
    return photos, panel


def verify_inputs(photo, rows, *, live=False):
    if rows.keys() != {question["id"] for question in photo["questions"]} or any(set(arms) != set(ARMS) for arms in rows.values()):
        raise ValueError(f"The four arms and two questions are incomplete at {photo['id']}")
    first, second = rows.values()
    visual = (*dual.VISUAL, "view_rgb_sha256", *dual.PACKED)
    for arm in ARMS:
        if (any(first[arm][key] != second[arm][key] for key in visual)
                or any(first[arm][key] == second[arm][key] for key in dual.TEXT[:2])):
            raise ValueError(f"Two different questions must receive identical visual ingress at {photo['id']}/{arm}")
    for uid, arms in rows.items():
        pristine, sham, changed = (arms[arm] for arm in CROPS)
        shared = (*dual.VISUAL, *dual.TEXT, *(LIVE_LAYOUT if live else ()))
        if (any(sham[key] is None or any(row[key] != sham[key] for row in (pristine, changed)) for key in shared)
                or pristine["view_rgb_sha256"][0] == sham["view_rgb_sha256"][0]
                or pristine[dual.PACKED[0]] == sham[dual.PACKED[0]]
                or pristine["view_rgb_sha256"][1] != sham["view_rgb_sha256"][1]
                or pristine[dual.PACKED[1]] != sham[dual.PACKED[1]]
                or sham["view_rgb_sha256"][0] != changed["view_rgb_sha256"][0]
                or sham[dual.PACKED[0]] != changed[dual.PACKED[0]]
                or sham["view_rgb_sha256"][1] == changed["view_rgb_sha256"][1]
                or sham[dual.PACKED[1]] == changed[dual.PACKED[1]]):
            raise ValueError(f"The matched mask and local price edit did not preserve the requested contrast at {uid}")
        if live:
            check_crop_pair(sham, changed, full=True)


def preflight(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing CPU issue receipt: {output}")
    photos, panel = load_manifest(prep)
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    load_pair = partial(raster_pair, prep)
    resolved = {}
    for photo in photos.values():
        rows = {
            item["id"]: {
                arm: dual.cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image,
                                  pair_loader=load_pair if arm in CROPS else None)
                for arm in ARMS
            }
            for item in dual.question_items(photo)
        }
        verify_inputs(photo, rows)
        resolved.update(rows)
    save(output, {"stage": PREFLIGHT_STAGE, "source_freeze_sha256": panel["source_freeze_sha256"],
                  "manifest_sha256": panel["manifest_sha256"], "parents": panel["parents"], "questions": panel["questions"],
                  "pairs": panel["counts"]["qa"], "arms": list(ARMS), "gpu_requests": 0, "resolved_questions": resolved})
    return panel


def load_inputs(prep, run):
    photos, panel = load_manifest(prep)
    witness = read(run / "preflight.json")
    expected = witness["resolved_questions"]
    ids = {question["id"] for photo in photos.values() for question in photo["questions"]}
    if (witness["stage"] != PREFLIGHT_STAGE or witness["source_freeze_sha256"] != panel["source_freeze_sha256"]
            or witness["manifest_sha256"] != panel["manifest_sha256"] or witness["parents"] != panel["parents"]
            or witness["questions"] != len(ids) or witness["pairs"] != panel["counts"]["qa"]
            or witness["arms"] != list(ARMS) or witness["gpu_requests"] != 0 or expected.keys() != ids
            or any(row.keys() != WITNESS_FIELDS for arms in expected.values() for row in arms.values())):
        raise ValueError("The CPU receipt must cover all frozen four-arm CORD inputs")
    for photo in photos.values():
        verify_inputs(photo, {question["id"]: expected[question["id"]] for question in photo["questions"]})
    return photos, panel, expected


def audit_family(photo, rows, expected, kind):
    verify_inputs(photo, rows, live=True)
    items = {item["id"]: item for item in dual.question_items(photo)}
    for uid, arms in rows.items():
        for arm, row in arms.items():
            if (row["family_id"] != photo["id"] or row["id"] != uid or row["arm"] != arm
                    or row["kind"] != kind or row["repeat"] is not None or row["status"] != "complete"
                    or row["force_length"] is not False or row["max_new_tokens"] != operational.CAP):
                raise ValueError(f"Registered question, arm, or decoding policy changed at {uid}/{arm}")
            check_ingress(row, items[uid], arm)
            differences = [key for key, value in expected[uid][arm].items() if row.get(key) != value]
            if differences:
                raise ValueError(f"Live intake differs from CPU at {uid}/{arm}: {differences}")


def audit_native_repeat(gate, qa):
    output_fields = ("answer", "token_ids", "generated_tokens", "truncated")
    for uid, arms in gate.items():
        if any(arms["native"][key] != qa[uid]["native"][key] for key in output_fields):
            raise ValueError(f"The native gate decode did not repeat exactly in QA at {uid}")


def run_family(engine, photo, kind, deadline, record, expected, pair_loader):
    items = {item["id"]: item for item in dual.question_items(photo)}
    rows = {uid: {} for uid in items}
    for uid, arm in request_order(photo, kind):
        if time.perf_counter() >= deadline:
            raise TimeoutError("The registered request deadline expired")
        row = operational.run_request(engine, items[uid], arm, kind, None, deadline,
                                      uniform_baseline=True, pair_loader=pair_loader)
        row["family_id"] = photo["id"]
        record(row)
        if row["status"] != "complete":
            raise RuntimeError(f"Generation failed at {uid}/{arm}")
        rows[uid][arm] = row
    audit_family(photo, rows, expected, kind)
    return rows


def run(prep, run_dir, seconds):
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    if any((run_dir / name).exists() for name in ("requests.jsonl", "status.json", "gpu_gates.json")):
        raise FileExistsError(f"Preserving the existing CORD request ledger: {run_dir}")
    digest = verify_freeze(run_dir)
    photos, panel, expected = load_inputs(prep, run_dir)
    stage, panel_file = read(run_dir / "stage.json"), run_dir / "panel.json"
    runtime_reference = run_dir / "snapshot/runtime_reference.json"
    counts = panel["counts"]
    if (read(panel_file) != panel or stage["panel_sha256"] != sha(panel_file)
            or stage["preflight_sha256"] != sha(run_dir / "preflight.json")
            or stage["source_freeze_sha256"] != panel["source_freeze_sha256"]
            or stage["expected_counts"] != counts or stage["gate_ids"] != panel["gate_ids"]
            or stage["post_load_seconds"] != seconds or stage["training"] is not False
            or stage["runtime_reference_sha256"] != sha(runtime_reference)):
        raise ValueError("The GPU stage does not match the frozen CORD study inputs")
    progress = {"study_kind": STUDY, "freeze_sha256": digest, "manifest_sha256": panel["manifest_sha256"],
                "panel_sha256": stage["panel_sha256"], "parents": panel["parents"], "questions": panel["questions"],
                "gate_ids": panel["gate_ids"], "arms": ARMS, "expected_counts": counts, "counts": dict.fromkeys(counts, 0)}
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
            raise ValueError(f"Actual checkpoint runtime differs from the reference: {differing}")
        save(run_dir / "runtime.json", {**engine.metadata, "study_kind": STUDY, "training": False,
                                       "worker_sha256": sha(Path(__file__)), "worker_preflight_sha256": stage["preflight_sha256"],
                                       "reference_runtime_sha256": sha(runtime_reference)})
        deadline = started + seconds
        replay = {}
        for uid in panel["gate_ids"]:
            replay[uid] = run_family(engine, photos[uid], "gate", deadline, record, expected, pair_loader)
            completed_gates.append(uid)
        save(run_dir / "gpu_gates.json", {"passed": True, "gate_ids": completed_gates, "count": progress["counts"]["gate"]})
        for photo in photos.values():
            rows = run_family(engine, photo, "qa", deadline, record, expected, pair_loader)
            if photo["id"] in replay:
                audit_native_repeat(replay[photo["id"]], rows)
        if progress["counts"] != counts:
            raise ValueError("The frozen CORD gate and question ledger is incomplete")
        status(run_dir, "complete", **progress, post_load_seconds=time.perf_counter() - started)
    except BaseException as error:
        if not (run_dir / "gpu_gates.json").exists():
            save(run_dir / "gpu_gates.json", {"passed": False, "gate_ids": completed_gates, "count": progress["counts"]["gate"]})
        status(run_dir, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=SECONDS)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not 0 < args.seconds <= SECONDS:
        parser.error(f"--seconds must be between 1 and {SECONDS}")
    prep, run_dir = args.prep_dir.resolve(strict=True), args.run_dir.resolve(strict=True)
    if args.preflight:
        preflight(prep, run_dir / "preflight.json")
    else:
        run(prep, run_dir, args.seconds)
