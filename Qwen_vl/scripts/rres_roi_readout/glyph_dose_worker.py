"""Run the fixed within-parent TextVQA crop sampling diagnostic."""

from argparse import ArgumentParser
from math import isclose, isfinite, prod
import os
from pathlib import Path
import sys
import time
import traceback

from PIL import Image

from scripts.rres_crop_probe.inputs import area_tokens, dimensions
from scripts.rres_repair.common import MODEL, UPSTREAM, append, read, save, sha, status
from scripts.rres_roi_readout.operational_worker import (
    GATE_KEYS, digest, inside, run_request, tensor_digest,
)


GLYPH4, GLYPH8, GLYPH16, SOURCE = ARMS = ("glyph4", "glyph8", "glyph16", "source_unchanged")
TARGETS = dict(zip(ARMS, (4, 8, 16, None), strict=True))
PARENTS, GATES, SECONDS = 24, 2, 600
COUNTS = {"gate": GATES * len(ARMS), "qa": PARENTS * len(ARMS)}
STUDY = "operational_glyph_sampling_dose"
COHORT = "exposed_within_item"
PROMPT_SUFFIX = "\nAnswer the question using a single word or phrase."
REGISTERED_LAYOUT_HASHES = {
    "input_ids_sha256": "input_ids_sha256",
    "attention_mask_sha256": "attention_mask_sha256",
    "prefill_position_ids_sha256": "mrope_sha256",
    "rope_deltas_sha256": "mrope_delta_sha256",
}


def load_roster(manifest, panel):
    model_inputs, plan = read(manifest), read(panel)
    items = {item["id"]: item for item in model_inputs["items"]}
    gates = plan["gate_ids"]
    if (model_inputs["study_kind"] != STUDY or model_inputs["cohort"] != COHORT
            or model_inputs["source_kind"] != "exposed_TextVQA_TRAIN-confirmation"
            or model_inputs["arm_names"] != list(ARMS)
            or len(items) != len(model_inputs["items"]) or len(items) != PARENTS
            or len({item["parent"] for item in items.values()}) != PARENTS
            or len(gates) != GATES or len(set(gates)) != GATES or not set(gates) <= items.keys()
            or plan["counts"] != COUNTS or plan["manifest_sha256"] != sha(manifest)):
        raise ValueError("Frozen study, exposure, QA or gate roster differs")
    for uid, item in items.items():
        if (not item["question"].strip() or item["prompt"] != item["question"] + PROMPT_SUFFIX
                or len(item["answers"]) != 10 or not all(isinstance(answer, str) for answer in item["answers"])
                or not isinstance(item["gold"], str) or not item["gold"].strip()
                or not isfinite(item["word_source_height_px"]) or item["word_source_height_px"] < 16
                or not isfinite(item["word_receiver_height_px"]) or item["word_receiver_height_px"] <= 0
                or set(item["arms"]) != set(ARMS)):
            raise ValueError(f"Frozen question, original votes or source word geometry changed at {uid}")
        raw_path = inside(manifest.parent, item["raw"]["path"])
        if sha(raw_path) != item["raw"]["sha256"]:
            raise ValueError(f"Original source hash differs at {uid}")
        item["raw_path"] = str(raw_path)
        item["manifest_directory"] = manifest.parent
        source = item["arms"][SOURCE]
        for arm, spec in item["arms"].items():
            views, grids = spec["views"], spec["grid_thw"]
            if (len(views) != 2 or spec["image_slots"] != 2 or grids != source["grid_thw"]
                    or [view["grid"] for view in views] != grids or grids[1] != [1, 8, 8]
                    or views[0] != source["views"][0]
                    or views[1]["wh"] != [112, 112]
                    or any(list(dimensions(view["grid"])) != view["wh"] for view in views)
                    or sum(area_tokens(view["wh"]) for view in views) != spec["actual_visual_k"]
                    or not 0 < spec["actual_visual_k"] <= item["native_visual_k"]
                    or spec["packed_vision_rows"] != 4 * spec["actual_visual_k"]):
                raise ValueError(f"Frozen receiver or context layout differs at {uid}/{arm}")
            sampling = spec["sampling"]
            wanted, realized = TARGETS[arm], sampling["realized_vertical_word_samples"]
            intermediate = sampling["intermediate_wh"]
            if (sampling["requested_vertical_word_samples"] != wanted
                    or sampling["from_original_rgb"] is not True or not isfinite(realized) or realized <= 0
                    or (wanted is None and (intermediate is not None
                                            or not isclose(realized, item["word_source_height_px"])))
                    or (wanted is not None and (len(intermediate) != 2 or min(intermediate) < 1
                                               or abs(realized - wanted) > .51))):
                raise ValueError(f"Frozen source sampling differs at {uid}/{arm}")
    return items, gates


def load_pair(item, arm):
    images = []
    for view in item["arms"][arm]["views"]:
        path = inside(item["manifest_directory"], view["path"])
        if sha(path) != view["sha256"]:
            raise ValueError(f"Frozen PNG file hash differs at {item['id']}/{arm}")
        with Image.open(path) as image:
            if (image.format != "PNG" or image.mode != "RGB" or list(image.size) != view["wh"]
                    or digest(image.tobytes()) != view["rgb_sha256"]):
                raise ValueError(f"Frozen RGB differs at {item['id']}/{arm}")
            images.append(image.copy())
    return images


def load_cpu_processor():
    for directory in (UPSTREAM / ".runtime/python", UPSTREAM / "src"):
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        sys.path.insert(0, str(directory))
    import torch
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(str(MODEL), local_files_only=True).image_processor, torch


def cpu_preflight(items, gates, manifest, panel, run):
    processor, torch = load_cpu_processor()
    audit_path = manifest.parent / "processor_audit.json"
    audit = read(audit_path)
    registered = {entry["id"]: entry for entry in audit["items"]}
    if (audit["manifest_sha256"] != sha(manifest) or registered.keys() != items.keys()
            or audit["checked_parents"] != PARENTS or audit["checked_requests"] != COUNTS["qa"]
            or audit["image_model_weights_loaded"] is not False
            or audit["context_text_mrope_equal_per_parent"] is not True
            or audit["roi_bf16_distinct_per_parent"] is not True):
        raise ValueError("Frozen stock processor audit does not match the study")
    expected = {}
    for uid, item in items.items():
        planned = registered[uid]
        expected[uid] = {}
        for arm, spec in item["arms"].items():
            images = load_pair(item, arm)
            batch = processor(images=images, return_tensors="pt")
            pixels = batch.pixel_values.to(torch.bfloat16)
            if (batch.image_grid_thw.tolist() != spec["grid_thw"]
                    or pixels.shape[0] != spec["packed_vision_rows"]):
                raise ValueError(f"Stock processor packing differs at {uid}/{arm}")
            boundary = prod(spec["grid_thw"][0])
            packed = {
                "context_patch_sha256": tensor_digest(pixels[:boundary], torch),
                "crop_patch_sha256": tensor_digest(pixels[boundary:], torch),
            }
            if (packed["context_patch_sha256"] != planned["context_bf16_sha256"]
                    or packed["crop_patch_sha256"] != planned["arms"][arm]["roi_bf16_sha256"]):
                raise ValueError(f"Stock packing did not replay the registered tensors at {uid}/{arm}")
            expected[uid][arm] = {**packed, **{live: planned[frozen] for live, frozen in REGISTERED_LAYOUT_HASHES.items()}}
        if len({row["crop_patch_sha256"] for row in expected[uid].values()}) != len(ARMS):
            raise ValueError(f"Treatment levels do not all change the packed crop at {uid}")
    save(run / "worker_preflight.json",
         {"passed": True, "study_kind": STUDY, "cohort": COHORT, "parents": PARENTS,
          "manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "gate_ids": gates,
          "expected_counts": COUNTS, "rgb_replays": COUNTS["qa"], "packed_replays": COUNTS["qa"],
          "gpu_requests": 0, "processor_audit_sha256": sha(audit_path), "expected_tensor_hashes": expected})


def read_preflight(run, manifest, panel, items, gates):
    path = run / "worker_preflight.json"
    receipt = read(path)
    if (receipt["passed"] is not True or receipt["study_kind"] != STUDY or receipt["cohort"] != COHORT
            or receipt["manifest_sha256"] != sha(manifest) or receipt["panel_sha256"] != sha(panel)
            or receipt["parents"] != PARENTS or receipt["expected_counts"] != COUNTS or receipt["gate_ids"] != gates
            or receipt["gpu_requests"] != 0 or receipt["rgb_replays"] != COUNTS["qa"]
            or receipt["processor_audit_sha256"] != sha(manifest.parent / "processor_audit.json")
            or receipt["packed_replays"] != COUNTS["qa"] or receipt["expected_tensor_hashes"].keys() != items.keys()
            or any(hashes.keys() != set(ARMS) for hashes in receipt["expected_tensor_hashes"].values())):
        raise ValueError("CPU packed identity receipt does not match the frozen experiment")
    return receipt["expected_tensor_hashes"]


def crop_changed(rows, left, right):
    return all(rows[left][field] != rows[right][field] for field in ("crop_rgb_sha256", "crop_patch_sha256"))


def compare(rows, expected):
    reference = rows[SOURCE]
    checks = {field: reference[field] is not None and all(row[field] == reference[field] for row in rows.values())
              for field in GATE_KEYS}
    checks["all_expected_processor_hashes"] = all(
        all(row[key] == value for key, value in expected[arm].items())
        for arm, row in rows.items()
    )
    checks["all_expected_rgb_hashes"] = all(
        row["view_rgb_sha256"] == [row["context_rgb_sha256"], row["crop_rgb_sha256"]]
        for row in rows.values()
    )
    checks["all_four_live_valid"] = all(all(row["runtime_integrity"].values()) for row in rows.values())
    checks["four_distinct_crops"] = all(
        len({row[field] for row in rows.values()}) == len(ARMS) for field in ("crop_rgb_sha256", "crop_patch_sha256")
    )
    return checks


def run_study(engine, items, gates, expected, run, seconds, progress):
    started = time.perf_counter()
    deadline = started + seconds
    for kind, roster in (("gate", gates), ("qa", items)):
        comparisons = {}
        for uid in roster:
            rows = {}
            for arm in sorted(ARMS, key=lambda name: digest(f"{STUDY}/{uid}/{kind}/{name}".encode())):
                if time.perf_counter() >= deadline:
                    raise TimeoutError("Registered post-load deadline expired")
                row = run_request(engine, items[uid], arm, kind, None, deadline, pair_loader=load_pair)
                rows[arm] = row
                append(run / "requests.jsonl", row)
                progress["counts"][kind] += 1
                status(run, kind, **progress, current={"id": uid, "arm": arm})
                if (row["status"] != "complete" or row["force_length"]
                        or not all(row["runtime_integrity"].values())):
                    raise RuntimeError(f"Generation or single-encode intake failed at {uid}/{arm}/{kind}")
            checks = compare(rows, expected[uid])
            if kind == "gate":
                checks["primary_crop_changed"] = crop_changed(rows, GLYPH16, GLYPH4)
            comparisons[uid] = checks
            if kind == "qa" and not all(checks.values()):
                raise RuntimeError(f"Matched actual QA input checks failed at {uid}")
        if kind == "gate":
            passed = all(all(checks.values()) for checks in comparisons.values())
            save(run / "gpu_gates.json",
                 {"passed": passed, "comparisons": comparisons, "expected_count": COUNTS["gate"]})
            if not passed:
                raise RuntimeError("Actual matched input or primary crop difference gate failed")
    if progress["counts"] != COUNTS:
        raise RuntimeError("Requests did not cover the frozen roster")
    status(run, "complete", **progress, post_load_seconds=time.perf_counter() - started)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "panel", "run-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--seconds", type=float, default=SECONDS)
    args = parser.parse_args()
    if not 0 < args.seconds <= SECONDS:
        parser.error("--seconds must be in (0, 600]")
    manifest, panel, run = args.manifest.resolve(strict=True), args.panel.resolve(strict=True), args.run_dir.resolve()
    items, gates = load_roster(manifest, panel)
    if args.preflight:
        cpu_preflight(items, gates, manifest, panel, run)
        return
    if (run / "requests.jsonl").exists():
        raise FileExistsError("Preserving the original request ledger")
    expected = read_preflight(run, manifest, panel, items, gates)

    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU
    from scripts.rres_repair.telemetry import Monitor

    progress = {"manifest_sha256": sha(manifest), "panel_sha256": sha(panel), "study_kind": STUDY,
                "cohort": COHORT, "parents": PARENTS, "arms": ARMS, "gate_ids": gates,
                "counts": dict.fromkeys(COUNTS, 0), "expected_counts": COUNTS,
                "worker_preflight_sha256": sha(run / "worker_preflight.json")}
    monitor = None
    try:
        gpu = GPU()
        if gpu.external(gpu.snapshot()):
            raise RuntimeError("External GPU work appeared before load")
        status(run, "loading", **progress)
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        monitor = Monitor(gpu, run / "telemetry.jsonl", os.getpid())
        monitor.thread.start()
        save(run / "runtime.json", {**engine.metadata, "worker_sha256": sha(Path(__file__)),
                                    "study_kind": STUDY, "cohort": COHORT, "training": False})
        run_study(engine, items, gates, expected, run, args.seconds, progress)
    except BaseException as error:
        status(run, "failed", **progress, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    main()
