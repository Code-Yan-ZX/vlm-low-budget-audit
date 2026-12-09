"""Verify and run the per-photo ST-VQA dual-question, shared-crop requests."""

from argparse import ArgumentParser
import json
from math import ceil, isclose, isfinite, prod
from pathlib import Path
import time
from types import SimpleNamespace

from scripts.rres_crop_probe.inputs import PairPrompt, dimensions
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha
from scripts.rres_roi_readout import operational_worker as operational
from scripts.rres_roi_readout.operational_confirm_worker import normalized_vote
from scripts.rres_roi_readout.operational_report import check_ingress
from scripts.rres_roi_readout.stvqa_transfer_worker import PROMPT_SUFFIX, has_reference_aliases


STUDY = "stvqa_dual_union_20261202"
ARMS = operational.ARMS
PAIRS = operational.PAIRS
PACKED = ("context_patch_sha256", "crop_patch_sha256")
TEXT = ("rendered_prompt_sha256", "input_ids_sha256", "attention_mask_sha256",
        "prefill_position_ids_sha256", "rope_deltas_sha256")
VISUAL = ("source_sha256", "requested_pixels", "image_grid_thw", "image_slots", "visual_k", "packed_vision_rows")
EPS = 1e-8


def validate_geometry(photo, context):
    geometry, (width, height) = photo["crop_status"], photo["raw"]["wh"]
    source, low = geometry["source_box"], geometry["context_box"]
    fit, origin = geometry["context_fit_wh"], geometry["context_origin_xy"]
    local_fit, local_origin = geometry["crop_fit_wh"], geometry["crop_origin_xy"]
    if (not all(isfinite(edge) for edge in source)
            or not 0 <= source[0] < source[2] <= width + EPS
            or not 0 <= source[1] < source[3] <= height + EPS
            or any(not 0 < side <= canvas or offset != (canvas - side) // 2
                   for side, offset, canvas in zip(fit, origin, context["wh"], strict=True))
            or any(not 0 < side <= 112 or offset != (112 - side) // 2
                   for side, offset in zip(local_fit, local_origin, strict=True))):
        raise ValueError(f"Invalid shared crop/context geometry for {photo['id']}")
    for index, (edge, projected) in enumerate(zip(source, low, strict=True)):
        axis = index % 2
        expected = edge * fit[axis] / (width, height)[axis] + origin[axis]
        if not isclose(projected, expected, rel_tol=0, abs_tol=EPS):
            raise ValueError(f"Union crop is outside the frozen continuous low projection at {photo['id']}")
    for question in photo["questions"]:
        x, y, w, h = question["ocr_bbox_xywh"]
        if (not all(isfinite(edge) for edge in (x, y, w, h)) or min(w, h) <= 0
                or not source[0] - EPS <= x < x + w <= source[2] + EPS
                or not source[1] - EPS <= y < y + h <= source[3] + EPS
                or h * local_fit[1] / (source[3] - source[1]) < 8 - EPS):
            raise ValueError(f"The union crop omits a fully supported target at {question['id']}")


def validate_photo(photo, directory):
    questions = photo["questions"]
    if (len(questions) != 2 or len({question["id"] for question in questions}) != 2
            or len({normalized_vote(question["question"]) for question in questions}) != 2
            or len({tuple(question["ocr_bbox_xywh"]) for question in questions}) != 2
            or photo["uniform_baseline_unconditional"] is not True):
        raise ValueError(f"Expected two different original questions and targets at {photo['id']}")
    aliases = []
    for question in questions:
        if (not question["question"].strip() or question["prompt"] != question["question"] + PROMPT_SUFFIX
                or not has_reference_aliases(question)
                or ("original_answer_aliases" in question and question["original_answer_aliases"] != question["answers"])):
            raise ValueError(f"Original question text or official aliases changed at {question['id']}")
        aliases.append({normalized_vote(answer) for answer in question["answers"]})
        if not isinstance(question["gold"], str) or normalized_vote(question["gold"]) not in aliases[-1]:
            raise ValueError(f"Target field does not match an official answer at {question['id']}")
    if aliases[0] & aliases[1]:
        raise ValueError(f"The two target answers cannot be distinguished at {photo['id']}")

    raw = operational.inside(directory, photo["raw"]["path"])
    if sha(raw) != photo["raw"]["sha256"] or set(photo["arms"]) != set(ARMS):
        raise ValueError(f"Original photo or four arm definitions changed at {photo['id']}")
    for arm, spec in photo["arms"].items():
        views, n = spec["views"], 2 if arm in PAIRS else 1
        grids = [view["grid"] for view in views]
        if (len(views) != n or spec["image_slots"] != n or grids != spec["grid_thw"]
                or sum(prod(grid) for grid in grids) != spec["packed_vision_rows"]
                or spec["packed_vision_rows"] != 4 * spec["actual_visual_k"]
                or any(list(dimensions(view["grid"])) != view["wh"]
                       or sha(operational.inside(directory, view["path"])) != view["sha256"] for view in views)):
            raise ValueError(f"Frozen visual lattice or raster bytes changed at {photo['id']}/{arm}")
    native, uniform, low, source = (photo["arms"][arm] for arm in ARMS)
    native_pixels = native["views"][0]["requested_pixels"]
    if (native_pixels % 784 or uniform["views"][0]["requested_pixels"] != 784 * ceil(1.18 * (native_pixels // 784))
            or uniform["actual_visual_k"] <= native["actual_visual_k"]
            or not 0 <= native["actual_visual_k"] - low["actual_visual_k"] <= 3
            or low["views"][0] != source["views"][0] or low["grid_thw"] != source["grid_thw"]
            or low["grid_thw"][1] != [1, 8, 8]
            or low["views"][1]["rgb_sha256"] == source["views"][1]["rgb_sha256"]):
        raise ValueError(f"Shared local receiver, native budget or strong baseline changed at {photo['id']}")
    validate_geometry(photo, low["views"][0])
    return {**photo, "raw_path": str(raw)}


def load_manifest(manifest):
    manifest = manifest.resolve(strict=True)
    data = read(manifest)
    if not data["items"] or data["qa_model_outcomes_accessed"] is not False or data["gpu_requests"] != 0:
        raise ValueError("Expected the outcome-blind CPU photo manifest")
    photos = {photo["id"]: validate_photo(photo, manifest.parent) for photo in data["items"]}
    questions = {question["id"] for photo in photos.values() for question in photo["questions"]}
    if (len(photos) != len(data["items"]) or len({photo["parent"] for photo in photos.values()}) != len(photos)
            or len(questions) != 2 * len(photos)):
        raise ValueError("Photo, parent, and question identities must be unique")
    return photos


def question_items(photo):
    visual = {key: photo[key] for key in ("parent", "raw", "raw_path", "arms", "crop_status")}
    return tuple({**visual, "family_id": photo["id"], **{key: question[key] for key in ("id", "question", "prompt")}}
                 for question in photo["questions"])


def cpu_arm(item, arm, processor, config, model_class, torch, fetch_image, *, pair_loader=None):
    spec = item["arms"][arm]
    requested = spec["views"][0]["requested_pixels"]
    image = {"type": "image", "image": "file://" + item["raw_path"], "min_pixels": requested, "max_pixels": requested}
    messages = [{"role": "user", "content": [image, {"type": "text", "text": item["prompt"]}]}]
    pair = pair_loader is not None or arm in PAIRS
    template = PairPrompt(processor, capture=False) if pair else processor
    rendered = template.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
    if pair:
        rasters = (pair_loader or operational.make_pair)(item, arm)
    else:
        rasters = [fetch_image(image)]
    if (item["prompt"] not in rendered[0] or not all(raster.mode == "RGB" and list(raster.size) == view["wh"]
            and operational.digest(raster.tobytes()) == view["rgb_sha256"]
            for raster, view in zip(rasters, spec["views"], strict=True))):
        raise ValueError(f"Actual CPU prompt or pixels differ at {item['id']}/{arm}")
    batch = processor(text=rendered, images=rasters, videos=None, padding=True, return_tensors="pt")
    grid, packed = batch.image_grid_thw.tolist(), batch.pixel_values.bfloat16()
    visual_k = int((batch.input_ids == config.image_token_id).sum())
    if grid != spec["grid_thw"] or len(packed) != spec["packed_vision_rows"] or visual_k != spec["actual_visual_k"]:
        raise ValueError(f"Actual CPU grid differs at {item['id']}/{arm}")
    position, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                            image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    boundary = prod(grid[0])
    return {"requested_pixels": requested, "image_grid_thw": grid, "image_slots": len(grid), "visual_k": visual_k,
            "packed_vision_rows": len(packed), "source_sha256": item["raw"]["sha256"],
            "view_rgb_sha256": [view["rgb_sha256"] for view in spec["views"]],
            TEXT[0]: operational.digest(json.dumps(rendered, ensure_ascii=False).encode("utf-8")),
            **dict(zip(TEXT[1:], (operational.tensor_digest(signal, torch)
                        for signal in (batch.input_ids, batch.attention_mask, position, delta)), strict=True)),
            PACKED[0]: operational.tensor_digest(packed[:boundary], torch),
            PACKED[1]: operational.tensor_digest(packed[boundary:], torch) if pair else None}


def verify_family(rows, *, expected=None):
    """Audit per-arm visual equality across questions and context equality across pixel sources."""
    first, second = rows.values()
    across = (*VISUAL, "view_rgb_sha256", *PACKED)
    for arm in ARMS:
        left, right = first[arm], second[arm]
        if (any(left[key] != right[key] for key in across)
                or any(left[key] == right[key] for key in TEXT[:2])):
            raise ValueError(f"Visual ingress or question distinction changed across questions in {arm}")
    for uid, arms in rows.items():
        low, source = (arms[arm] for arm in PAIRS)
        if (any(low[key] != source[key] for key in (*VISUAL, *TEXT))
                or low["view_rgb_sha256"][0] != source["view_rgb_sha256"][0]
                or low["view_rgb_sha256"][1] == source["view_rgb_sha256"][1]
                or low[PACKED[0]] != source[PACKED[0]] or low[PACKED[1]] == source[PACKED[1]]):
            raise ValueError(f"The two crop arms changed shared ingress or text positions for {uid}")
        if expected is not None:
            for arm, row in arms.items():
                if any(row[key] != value for key, value in expected[uid][arm].items()):
                    raise ValueError(f"Actual runtime intake differs from the CPU witness at {uid}/{arm}")


def preflight(photos):
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    resolved = {}
    for photo in photos.values():
        rows = {item["id"]: {arm: cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image)
                            for arm in ARMS} for item in question_items(photo)}
        verify_family(rows)
        resolved.update(rows)
    return resolved


def run_family(engine, photo, kind, deadline, *, record, expected):
    """Run one family with an existing engine after the caller binds and admits the roster."""
    if kind not in ("gate", "qa"):
        raise ValueError(f"Unknown dual-question request kind {kind}")
    items = {item["id"]: item for item in question_items(photo)}
    rows = {uid: {} for uid in items}
    order = sorted(((uid, arm) for uid in items for arm in ARMS), key=lambda pair:
                   operational.digest(f"{STUDY}/{photo['id']}/{kind}/{pair[0]}/{pair[1]}".encode()))
    for uid, arm in order:
        if time.perf_counter() >= deadline:
            raise TimeoutError("Dual-question request deadline expired")
        row = operational.run_request(engine, items[uid], arm, kind, None, deadline, uniform_baseline=True)
        row["family_id"] = photo["id"]
        record(row)
        if row["status"] != "complete":
            raise RuntimeError(f"Generation failed at {uid}/{arm}")
        check_ingress(row, items[uid], arm)
        rows[uid][arm] = row
    verify_family(rows, expected=expected)
    return rows


def score_family(photo, rows):
    """Score both questions against their own aliases and track adoption of the other field."""
    from scripts.rres_roi_readout.stvqa_transfer_report import anls

    questions = photo["questions"]
    truths = [{normalized_vote(answer) for answer in question["answers"]} for question in questions]
    scores = {}
    for arm in ARMS:
        outputs = [rows[question["id"]][arm]["answer"] for question in questions]
        normalized = [normalized_vote(answer) for answer in outputs]
        scores[arm] = {
            "both_exact": all(answer in aliases for answer, aliases in zip(normalized, truths, strict=True)),
            "same_target_output": any(all(answer in aliases for answer in normalized) for aliases in truths),
            "questions": {question["id"]: {"prediction": outputs[index],
                           "target_exact": normalized[index] in truths[index],
                           "other_target_exact": normalized[index] in truths[1 - index],
                           "anls": anls(outputs[index], question["answers"])}
                          for index, question in enumerate(questions)},
        }
    return {"family_id": photo["id"], "parent": photo["parent"], "arms": scores}


def main():
    parser = ArgumentParser(description="CPU ingress identity for two unchanged questions per photo.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(f"Preserving the existing preflight receipt {args.receipt}")
    manifest_sha = sha(args.manifest)
    photos = load_manifest(args.manifest)
    resolved = preflight(photos)
    if sha(args.manifest) != manifest_sha:
        raise ValueError("Manifest changed during CPU replay")
    save(args.receipt, {"passed": True, "study_kind": STUDY, "manifest_sha256": manifest_sha,
         "parents": len(photos), "questions": len(resolved), "gpu_requests": 0,
         "rgb_replays": len(resolved) * len(ARMS), "packed_replays": len(resolved) * len(ARMS),
         "resolved_questions": resolved})


if __name__ == "__main__":
    main()
