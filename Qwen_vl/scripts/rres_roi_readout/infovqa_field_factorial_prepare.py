"""Build shared-chart numeric/label factorial rasters from blind-approved originals."""

from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import re

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_preflight as stock
from scripts.rres_roi_readout.operational_confirm_prepare import frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, clip_box, integer_box, intersection_area, project_box, read_rgb
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask
from scripts.rres_roi_readout.stvqa_transfer_worker import PROMPT_SUFFIX


ROOT = stock.ROOT
INTAKE = ROOT / "cpu_infovqa_field_boundary_val_intake_20261202"
BLIND = ROOT / "cpu_infovqa_field_boundary_val_adjudication_20261202"
LOW, VALUE, LABEL, BOTH, SOURCE = ("context_lowcrop", "numeric_only", "label_only", "numeric_and_label", "context_sourcecrop")
ARMS = (LOW, VALUE, LABEL, BOTH, SOURCE)
STUDY = "infovqa_numeric_label_factorial_20261202"
MIN_SHORT_SIDE = 7
NUMBERISH = re.compile(r"^[^\w]*\d")


def closure_rows(boxes, patch):
    return sorted({i for i, (_, _, cell) in enumerate(block_rows(8, 8, patch, 2))
                   if any(intersects(box, cell) for box in boxes)})


def layout(fields, words, frame, source, side, merge, renderer):
    fit = tuple(renderer.fitted_size(source[2] - source[0], source[3] - source[1], (side, side)))
    origin = tuple((side - axis) // 2 for axis in fit)
    content = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    bboxes, padded, groups = {}, {}, {}
    for item, kind in product(fields, ("value", "label")):
        word = item[kind]
        name = word["id"]
        b = project_box(box_from_xywh(word["bbox"]), source, fit, origin)
        guard = tuple(integer_box(b, margin=3 if side == 112 else 4))
        if min(b[2] - b[0], b[3] - b[1]) < MIN_SHORT_SIDE or tuple(clip_box(guard, content)) != guard:
            return None
        bboxes[name] = b
        padded[name] = guard
        groups[name] = lattice_closure(guard, merge)
    if len(groups) != 2 * len(fields) or any(
            intersection_area(a, b) for i, a in enumerate(groups.values()) for b in list(groups.values())[:i]):
        return None
    values = [item["value"]["id"] for item in fields]
    labels = [item["label"]["id"] for item in fields]
    projected = [dict(word, local_xyxy=integer_box(project_box(box_from_xywh(word["bbox"]), source, fit, origin)))
                 for word in words if word["id"] not in groups]
    extra = {kind: [{"id": word["id"], "text": word["text"]} for word in projected
                    if any(intersection_area(word["local_xyxy"], padded[uid]) for uid in identities)]
             for kind, identities in (("label", labels), ("value", values))}
    if any(NUMBERISH.match(word["text"].strip()) for word in extra["label"]):
        return None
    if not all(0 <= source[i] <= frame[i % 2] for i in range(4)):
        raise ValueError("Local source box escaped native image bounds")
    return {"source_box": source, "fit_wh": fit, "origin_xy": origin, "content_xyxy": content,
            "bboxes": bboxes, "boxes": padded, "closures": groups, "extra_overlapping_ocr": extra,
            "value_ids": values, "label_ids": labels,
            "min_source_glyph_side": min(min(b[2] - b[0], b[3] - b[1]) for b in bboxes.values())}


def candidates(fields, words, frame, side, merge, renderer):
    bounds = [box_from_xywh(row[kind]["bbox"]) for row, kind in product(fields, ("value", "label"))]
    union = (min(b[0] for b in bounds), min(b[1] for b in bounds), max(b[2] for b in bounds), max(b[3] for b in bounds))
    width, height = union[2] - union[0], union[3] - union[1]
    initial = [fields[0]["layout"]["source_box"]] if len(fields) == 1 else []
    # Reposition only the envelope around natural fields. No pixels or text are synthesized.
    for pad, dx, dy in product((.14, .22, .32, .46, .58), (0, -.07, .07), (0, -.07, .07)):
        initial.append((max(0, union[0] - width * (pad - dx)), max(0, union[1] - height * (pad - dy)),
                        min(frame[0], union[2] + width * (pad + dx)), min(frame[1], union[3] + height * (pad + dy))))
    layouts = [entry for box in initial if (entry := layout(fields, words, frame, tuple(box), side, merge, renderer))]
    return min(layouts, key=lambda s: (sum(len(entries) for entries in s["extra_overlapping_ocr"].values()),
                         -s["min_source_glyph_side"], s["source_box"])) if layouts else None


def roster(intake, blind, renderer, side, merge):
    data = read(intake / "manifest.json")
    review = read(blind / "merged_review.json")
    rows = data["items"]
    decisions = {row["blind_id"]: row for row in review["decisions"]}
    ids = {item["blind_id"] for item in rows}
    if len(decisions) != len(review["decisions"]) or decisions.keys() != ids:
        raise ValueError("Blind question membership differs from the public/private intake")
    accepted = defaultdict(list)
    for row in rows:
        if decisions[row["blind_id"]]["status"] == "accept":
            accepted[row["parent"]].append(row)
    accepted_pairs = {tuple(sorted(row["blind_ids"])) for row in review["pairs"] if row["status"] == "accept"}
    by_parent, audit = {}, []
    for parent, group in accepted.items():
        group.sort(key=lambda row: row["id"])
        raw, words = group[0]["raw"], group[0]["official_ocr_words"]
        if any(row["raw"]["sha256"] != raw["sha256"] or row["source_wh"] != raw["wh"] for row in group):
            raise ValueError(f"Frozen original question images differ within {parent}")
        frame = raw["wh"]
        choices = []
        solo = {row["id"]: candidates([row], words, frame, side, merge, renderer) for row in group}
        for i, first in enumerate(group):
            for second in group[i + 1:]:
                if tuple(sorted((first["blind_id"], second["blind_id"]))) not in accepted_pairs:
                    continue
                pair = (first, second)
                shared = candidates(pair, words, frame, side, merge, renderer)
                if shared:
                    choices.append((0, pair, [(None, shared)]))
                elif all(solo[row["id"]] is not None for row in pair):
                    choices.append((1, pair, [(row["id"], solo[row["id"]]) for row in pair]))
        if choices:
            tier, members, views = min(choices, key=lambda option: (option[0], tuple(row["id"] for row in option[1])))
            kind = "shared_pair" if tier == 0 else "crossed_pair"
        elif single := next((row for row in group if solo[row["id"]] is not None), None):
            members, views, kind = (single,), [(single["id"], solo[single["id"]])], "single"
        else:
            audit.append({"parent": parent, "accepted_ids": [r["id"] for r in group], "excluded": "native_mask_geometry"})
            continue
        audit.append({"parent": parent, "accepted_ids": [r["id"] for r in group], "kind": kind,
                      "selected_ids": [r["id"] for r in members]})
        by_parent[parent] = (kind, members, views)
    return by_parent, audit


def render(members, geometry, side, merge, renderer):
    raw = read_rgb(members[0]["raw"])
    native = members[0]["geometry"]
    rows, cols = native["context_grid_hw"]
    cells = rows * cols + 16
    if not 0 <= native["native"]["actual_visual_k"] - cells <= 3:
        raise ValueError("Matched local input is outside the native visual budget")
    image_wh = (cols * merge, rows * merge)
    fit_context = renderer.fitted_size(*raw.size, image_wh)
    context, offset = renderer.canvas(raw, image_wh, fit_context)
    box = geometry["source_box"]
    destination, fitted = (side, side), tuple(geometry["fit_wh"])
    low_box = tuple(v * fit_context[i % 2] / raw.size[i % 2] + offset[i % 2] for i, v in enumerate(box))
    low, origin = renderer.canvas(context, destination, fitted, box=low_box)
    original, original_origin = renderer.canvas(raw, destination, fitted, box=box)
    if tuple(origin) != tuple(original_origin) or tuple(origin) != tuple(geometry["origin_xy"]):
        raise ValueError("Source and actual low crop do not share raster positions")
    base, high = map(np.asarray, (low, original))
    masks, grouped_rows = {}, {}
    for name in ("value", "label"):
        selected = [geometry["boxes"][uid] for uid in geometry[f"{name}_ids"]]
        masks[name] = np.logical_or.reduce([rect_mask(destination, b) for b in selected])
        grouped_rows[name] = closure_rows([geometry["closures"][uid] for uid in geometry[f"{name}_ids"]], merge // 2)
    value, label = masks.values()
    if np.any(value & label) or set(grouped_rows["value"]) & set(grouped_rows["label"]):
        raise ValueError("Value and label masks intersect")
    delta = np.square(high.astype(np.int32) - base).sum(axis=2)
    energies = {name: int(delta[mask].sum()) for name, mask in masks.items()}
    if not all(energies.values()):
        return None
    arrays = {LOW: base, SOURCE: high, **{arm: np.where(mask[..., None], high, base) for arm, mask in
              ((VALUE, value), (LABEL, label), (BOTH, value | label))}}
    if not np.array_equal(arrays[VALUE].astype(np.int16) + arrays[LABEL], base.astype(np.int16) + arrays[BOTH]):
        raise ValueError("The two independent source pixel interventions do not compose exactly")
    return context, arrays, {**geometry, "matched_visual_k": cells, "radiometric_residual_sse": energies,
                             "patch_rows_by_factor": grouped_rows, "context_wh": image_wh, "context_fit_wh": fit_context}


def receipt_family(arrays, context, prompt, expected_k, regions, processor, config, model_class, torch):
    receipts, vision = {}, {}
    for arm, array in arrays.items():
        packet, receipt = stock.stock_pack(context, Image.fromarray(array), prompt, processor, config, model_class, torch)
        if receipt["actual_visual_k"] != expected_k:
            raise ValueError("The live receiving grid did not preserve the matched budget")
        receipts[arm] = receipt
        vision[arm] = packet.pixel_values.bfloat16()
    if any(any(receipts[arm][key] != receipts[LOW][key] for key in stock.PACKED_FIELDS) for arm in ARMS):
        raise ValueError("The factorial did not preserve Qwen3 text, context or native positions")
    for condition, region, opposite in ((LABEL, "label", VALUE), (VALUE, "value", LABEL)):
        rows = {len(vision[LOW]) - 64 + ri for ri in regions[region]}
        complement = [i for i in range(len(vision[LOW])) if i not in rows]
        if (not torch.equal(vision[condition][complement], vision[LOW][complement])
                or not torch.equal(vision[BOTH][complement], vision[opposite][complement])
                or torch.equal(vision[condition], vision[LOW])):
            raise ValueError("Non-target BF16 positions changed or restoration had zero effective dose")
    return receipts


def prepare_qwen3(intake, blind, out):
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    import torch

    pins = {str(d): verify_freeze(d) for d in (intake, blind)}
    renderer = frozen_renderer()
    parents, audit = roster(intake, blind, renderer, 128, 32)
    processor = stock.qwen3.load_processor()
    config = AutoConfig.from_pretrained(stock.qwen3.MODEL, local_files_only=True)
    torch.set_num_threads(4)
    out.mkdir(exist_ok=False)
    requests, proofs = [], []
    for parent, (kind, members, views) in parents.items():
        prepared = []
        for scope, geometry in views:
            result = render(members, geometry, 128, 32, renderer)
            if result is None:
                continue
            context, arrays, proof = result
            key = scope or members[0]["id"] + "-joint"
            directory = out / "images" / key
            directory.mkdir(parents=True)
            context_spec = stock.write_view(context, directory / "context.png", "whole_context")
            views_by_arm = {arm: [context_spec, stock.write_view(Image.fromarray(array), directory / f"{arm}.png", arm)]
                            for arm, array in arrays.items()}
            for row in members:
                prompt = row["question"] + PROMPT_SUFFIX
                uid = f"{row['id']}/local-{key}"
                relatives = [other for other in members if other["id"] != row["id"]]
                receipts = receipt_family(arrays, context, prompt, proof["matched_visual_k"], proof["patch_rows_by_factor"],
                                          processor, config, Qwen3VLModel, torch)
                arms = {arm: {"views": views_by_arm[arm], "actual_visual_k": receipts[arm]["actual_visual_k"],
                              "grid_thw": receipts[arm]["image_grid_thw"]} for arm in ARMS}
                entry = {"id": uid, "parent": parent, "original_id": row["id"], "question": row["question"], "prompt": prompt,
                         "answers": row["answers"], "printed_number": row["value"]["text"],
                         "other_printed": [{"id": other["id"], "printed": other["value"]["text"], "aliases": other["answers"],
                                            "label": other["label"]["text"]} for other in relatives],
                         "asked_label": row["label"]["text"], "case_type": kind, "view_id": key,
                         "own_local_scope": scope is None or scope == row["id"], "layout": proof, "arms": arms}
                if prepared and prepared[-1][0]["view_id"] == key:
                    other_receipts = prepared[-1][1]["arms"]
                    same_pixels = ("image_grid_thw", "actual_visual_k", "rgb_sha256", "packed_pixels_sha256",
                                   "context_bf16_sha256", "roi_bf16_sha256")
                    if not all(receipts[arm][field] == other_receipts[arm][field] for arm, field in product(ARMS, same_pixels)):
                        raise ValueError("The two original questions did not get the same visual input")
                prepared.append((entry, {"id": uid, "arms": receipts}))
        if len(prepared) != len(members) * len(views):
            next(row for row in audit if row["parent"] == parent)["excluded"] = "zero_rgb_dose_at_some_scope"
            continue
        requests.extend(row[0] for row in prepared)
        proofs.extend(row[1] for row in prepared)
    manifest, witness, qualification = (out / name for name in ("manifest.json", "processor.json", "qualification.json"))
    save(manifest, {"study_kind": STUDY, "training": False, "lineage": pins, "arms": ARMS, "items": requests})
    save(witness, {"rows": proofs, "runtime": stock.qwen3.versions(processor), "cpu_packs": len(proofs) * len(ARMS),
                   "qwen3_deepstack_visual_indexes": config.vision_config.deepstack_visual_indexes,
                   "manifest_sha256": sha(manifest), "gpu_requests": 0})
    save(qualification, {"by_request_type": Counter(row["case_type"] for row in requests),
                         "geometry_attempts": audit, "ingress_patch_partitions_exact": True,
                         "intake_scope": read(intake / "manifest.json").get("source_model_exposure", "see bound intake"),
                         "model_requests": 0, "cuda_initialized": torch.cuda.is_initialized()})
    if torch.cuda.is_initialized():
        raise ValueError("CPU preparation initialized GPU")
    files = {manifest, witness, qualification, intake / "freeze.json", blind / "freeze.json",
             blind / "merged_review.json", intake / "manifest.json"}
    files.update((out / "images").rglob("*.png"))
    selected_parents = {row["parent"] for row in requests}
    files.update(Path(row["raw"]["path"]) for row in read(intake / "manifest.json")["items"]
                 if row["parent"] in selected_parents)
    return requests, files
