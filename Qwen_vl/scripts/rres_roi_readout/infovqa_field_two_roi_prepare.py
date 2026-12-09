"""Qualify and CPU-pack two simultaneous natural 8-token field views."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from inspect import getfile
from itertools import product
from math import prod
from pathlib import Path
import re
from shutil import copy2
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.rres_patch_alignment.worker import tensor_sha
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_prepare as factorial
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_window as dataset
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import (
    box_from_xywh, clip_box, integer_box, intersection_area, pin, project_box, read_rgb, rgb_sha,
)
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure
from scripts.rres_roi_readout.stroke_ring_grid_support import block_rows, intersects
from scripts.rres_roi_readout.stroke_ring_prepare import rect_mask


ROOT = factorial.ROOT
INTAKE = ROOT / "cpu_infovqa_field_train_crossed_intake_20261202"
BLIND = ROOT / "cpu_infovqa_field_boundary_train_crossed_adjudication_20261202"
OUTPUT = ROOT / "cpu_infovqa_field_two_roi_geometry_20261202"
PATCHES = {"qwen3": 16, "qwen25": 14}
LOW, VALUE, LABEL, BOTH, SOURCE = factorial.ARMS
ROLES = ("value", "label")
MIN_SIDE = 7


@dataclass(frozen=True)
class Candidate:
    source: tuple
    orientation: str
    layouts: dict

    def rank(self):
        return (-min(row["min_glyph_side_px"] for row in self.layouts.values()), self.source, self.orientation)


def bounds_for(item):
    return tuple(box_from_xywh(item[role]["bbox"]) for role in ROLES)


def source_boxes(item, frame):
    a, b = bounds_for(item)
    left, top, right, bottom = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    width, height = right - left, bottom - top
    boxes = [tuple(item["layout"]["source_box"])]
    for px, py, dx, dy in product((.10, .17, .25, .37, .52), (.10, .17, .25, .37, .52),
                                  (0., -.055, .055), (0., -.055, .055)):
        boxes.append((max(0, left - width * (px - dx)), max(0, top - height * (py - dy)),
                      min(frame[0], right + width * (px + dx)), min(frame[1], bottom + height * (py + dy))))
    return list(dict.fromkeys(boxes))


def project_layout(item, words, source, orientation, model, renderer):
    patch = PATCHES[model]
    merge = 2 * patch
    cells = (4, 2) if orientation == "horizontal" else (2, 4)
    canvas = tuple(merge * count for count in cells)
    fit = renderer.fitted_size(source[2] - source[0], source[3] - source[1], canvas)
    origin = tuple((side - active) // 2 for side, active in zip(canvas, fit, strict=True))
    content = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    targets = [project_box(box, source, fit, origin) for box in bounds_for(item)]
    short = min(min(box[2] - box[0], box[3] - box[1]) for box in targets)
    if short < MIN_SIDE:
        return None
    guards = [integer_box(box, margin=4 if patch == 16 else 3) for box in targets]
    if any(tuple(clip_box(box, content)) != tuple(box) for box in guards):
        return None
    closures = [lattice_closure(box, merge) for box in guards]
    if intersection_area(*closures):
        return None
    extra = {"value": [], "label": []}
    known = {item[role]["id"] for role in ROLES}
    for word in words:
        if word["id"] in known:
            continue
        clipped = clip_box(project_box(box_from_xywh(word["bbox"]), source, fit, origin), content)
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            continue
        for role, guard in zip(ROLES, guards, strict=True):
            if intersection_area(clipped, guard):
                extra[role].append({"id": word["id"], "text": word["text"]})
        if any(intersection_area(clipped, closed) for closed in closures) and factorial.NUMBERISH.match(word["text"]):
            return None
    slots = list(block_rows(canvas[1] // patch, canvas[0] // patch, patch, 2))
    rows = {role: [index for index, (_, _, patch_box) in enumerate(slots) if intersects(patch_box, closed)]
            for role, closed in zip(ROLES, closures, strict=True)}
    if len(slots) != 32 or set(rows["value"]) & set(rows["label"]):
        raise ValueError("An eight-token input did not yield 32 disjoint native source patch rows")
    return {"canvas_wh": canvas, "fitted_wh": fit, "origin_xy": origin, "content_xyxy": content,
            "source_box": source, "projected_boxes": dict(zip(ROLES, targets, strict=True)),
            "guard_xyxy": dict(zip(ROLES, guards, strict=True)),
            "closures_xyxy": dict(zip(ROLES, closures, strict=True)), "patch_rows": rows,
            "other_ocr_in_guards": extra, "min_glyph_side_px": short}


def options(item, words, frame, models, renderer):
    layouts = []
    for box, orientation in product(source_boxes(item, frame), ("horizontal", "vertical")):
        variants = {name: project_layout(item, words, box, orientation, name, renderer) for name in models}
        if all(value is not None for value in variants.values()):
            layouts.append(Candidate(box, orientation, variants))
    return sorted(layouts, key=Candidate.rank)


def choose_pair(first, second):
    for a in first:
        for b in second:
            if intersection_area(a.source, b.source) == 0:
                return a, b
    return None


def pair_input(intake, blind):
    freeze = verify_freeze(intake)
    verify_freeze(blind)
    all_rows = read(intake / "manifest.json")
    human = read(blind / "merged_review.json")
    if (human["intake_freeze_sha256"] != freeze or human["vlm_requests"] or all_rows["vlm_requests"]
            or not all_rows["independent_confirmation"]):
        raise ValueError("Use the outcome-blind independent original TRAIN pair bindings")
    receipts = {row["blind_id"]: row["status"] for row in human["decisions"]}
    items = {item["blind_id"]: item for item in all_rows["items"]}
    if receipts.keys() != items.keys():
        raise ValueError("The original questions differ from the blind review membership")
    selected = {}
    for pair in human["pairs"]:
        if pair["status"] != "accept":
            continue
        first, second = (items[uid] for uid in pair["blind_ids"])
        if (first["raw"] != second["raw"] or first["parent"] != second["parent"]
                or not all(receipts[uid] == "accept" for uid in pair["blind_ids"]) or first["parent"] in selected):
            raise ValueError("Expected two untouched reviewed original questions on one unique chart")
        # Keep order independent of which question is asked.
        selected[first["parent"]] = sorted((first, second), key=lambda item: bounds_for(item)[0][1::-1])
    return selected


def competition(items):
    labels = [dataset.normalize(item["label"]["text"]) for item in items]
    templates = []
    for item, label in zip(items, labels, strict=True):
        question = dataset.normalize(item["question"]).rstrip("?!.")
        template, changed = re.subn(rf"(?<!\w){re.escape(label)}(?!\w)", "{field}", question, count=1)
        templates.append(template if changed == 1 else None)
    types = ["percentage" if "%" in item["value"]["text"] else "unmarked_number" for item in items]
    return {"same_printed_number_format": types[0] == types[1],
            "same_original_question_template": templates[0] is not None and templates[0] == templates[1],
            "templates": templates, "number_formats": types}


def geometry(intake, blind, out):
    renderer = frozen_renderer()
    parents = pair_input(intake, blind)
    rows, counts, evidence = [], Counter(), {}
    for parent, items in parents.items():
        frame, words = items[0]["source_wh"], items[0]["official_ocr_words"]
        competitive = competition(items)
        findings = {"parent": parent, "selected_original_ids": [item["id"] for item in items],
                    "competition_metadata": competitive, "architectures": {}}
        for name, models in (("qwen3", ("qwen3",)), ("qwen25", ("qwen25",)), ("both", tuple(PATCHES))):
            available = [options(item, words, frame, models, renderer) for item in items]
            pair = choose_pair(*available)
            feasible_fields = sum(bool(value) for value in available)
            counts[name + "_single_field_feasible"] += feasible_fields
            counts[name + "_pair_feasible"] += pair is not None
            counts[name + "_pair_same_number_format"] += pair is not None and competitive["same_printed_number_format"]
            counts[name + "_pair_same_question_template"] += pair is not None and competitive["same_original_question_template"]
            findings["architectures"][name] = {"field_option_counts": list(map(len, available)), "pair_feasible": pair is not None}
            if pair:
                evidence[(parent, name)] = [{**views.layouts[model], "original_id": item["id"], "model": model}
                                              for item, views in zip(items, pair, strict=True) for model in models]
        rows.append(findings)
    out.mkdir(exist_ok=False)
    protocol = {"scope": "Original approved TRAIN pairs with two distinct native eight-token ROIs",
                "accepted_parents": len(parents), "accepted_fields": 2 * len(parents),
                "geometry_counts": counts, "per_parent": rows,
                "geometry": [{"parent": uid, "architecture_set": name, "views": views}
                             for (uid, name), views in evidence.items()],
                "minimum_projected_glyph_side_pixels": MIN_SIDE, "local_tokens_per_field": 8,
                "intake": str(intake), "blind_review": str(blind),
                "training": False, "model_requests": 0, "model_outcomes_consulted": False}
    report = out / "report.json"
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(report, protocol)
    paths = {report, snapshot, intake / "freeze.json", intake / "manifest.json",
             blind / "freeze.json", blind / "merged_review.json", RENDERER, Path(factorial.__file__)}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(f"Two-ROI feasibility on {len(parents)} parents: {dict(counts)}. Freeze {verify_freeze(out)}", flush=True)


def load_processor(name):
    if name == "qwen3":
        from transformers import AutoConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
        qwen3 = factorial.stock.qwen3
        return qwen3.load_processor(), AutoConfig.from_pretrained(str(qwen3.MODEL), local_files_only=True), Qwen3VLModel
    from scripts.rres_natural_boundary.worker import load_cpu_processor
    processor = load_cpu_processor(MODEL, UPSTREAM)
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    return processor, AutoConfig.from_pretrained(str(MODEL), local_files_only=True), Qwen2_5_VLModel


def render_local(raw, context, fit_context, offset, specification, renderer):
    source = specification["source_box"]
    low_box = [coordinate * fit_context[i % 2] / raw.size[i % 2] + offset[i % 2] for i, coordinate in enumerate(source)]
    fit, canvas = specification["fitted_wh"], specification["canvas_wh"]
    low, origin = renderer.canvas(context, canvas, fit, box=low_box)
    high, high_origin = renderer.canvas(raw, canvas, fit, box=source)
    if list(origin) != specification["origin_xy"] or origin != high_origin:
        raise ValueError("Native rectangular crop and source/low positions differ")
    base, full = np.asarray(low), np.asarray(high)
    numeric, label = (rect_mask(base.shape[:2], specification["guard_xyxy"][role]) for role in ROLES)
    if np.any(numeric & label):
        raise ValueError("Restoration RGB masks overlap")
    difference = np.square(full.astype(np.int32) - base).sum(axis=2)
    dose = {"value": int(difference[numeric].sum()), "label": int(difference[label].sum())}
    if not all(dose.values()):
        return None
    arrays = {LOW: base, SOURCE: full,
              **{arm: np.where(support[..., None], full, base)
                 for arm, support in ((VALUE, numeric), (LABEL, label), (BOTH, numeric | label))}}
    if not np.array_equal(arrays[VALUE].astype(np.int16) + arrays[LABEL], base.astype(np.int16) + arrays[BOTH]):
        raise ValueError("The natural same-field RGB interventions do not compose")
    return {name: Image.fromarray(value) for name, value in arrays.items()}, dose


def stock_pack(images, text, patch, processor, config, model_class, torch):
    content = [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": text}]
    rendered = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                              add_generation_prompt=True)
    batch = processor(text=[rendered], images=list(images), images_kwargs={"do_resize": False}, return_tensors="pt")
    ids, mask = batch.input_ids, batch.attention_mask
    grids = [[1, image.height // patch, image.width // patch] for image in images]
    nrows = [prod(grid) for grid in grids]
    slots = torch.nonzero(ids[0] == processor.image_token_id).flatten()
    if (len(images) != 3 or batch.image_grid_thw.tolist() != grids or slots.numel() != sum(nrows) // 4
            or nrows[1:] != [32, 32] or int((ids == config.vision_start_token_id).sum()) != 3
            or batch.pixel_values.shape[0] != sum(nrows) or rendered.count(processor.image_token) != 3 or not bool((mask == 1).all())):
        raise ValueError("Three native image slots or their exact token allocation changed")
    mrope, delta = model_class.get_rope_index(SimpleNamespace(config=config), input_ids=ids,
                                              image_grid_thw=batch.image_grid_thw, attention_mask=mask)
    bf16 = batch.pixel_values.bfloat16()
    chunks = bf16.split(nrows)
    def digest(view):
        return tensor_sha(view, torch)

    return bf16, {"image_grid_thw": grids, "input_ids_sha256": digest(ids), "mrope_sha256": digest(mrope),
                  "mrope_deltas_sha256": digest(delta), "visual_slots_sha256": digest(slots),
                  "attention_mask_sha256": digest(mask), "rgb_sha256": [rgb_sha(image) for image in images],
                  "image_bf16_sha256": [digest(chunk) for chunk in chunks], "total_visual_k": slots.numel(),
                  "context_visual_k": nrows[0] // 4, "local_visual_k": [8, 8], "image_slots": 3}


def view_spec(image, name, path, patch):
    image.save(path)
    return {"path": str(path), "role": name, "sha256": sha(path), "wh": list(image.size),
            "rgb_sha256": rgb_sha(image), "grid": [1, image.height // patch, image.width // patch]}


def cpu_check(geometry_dir, out, name):
    import torch

    geo_pin = verify_freeze(geometry_dir)
    geo = read(geometry_dir / "report.json")
    intake, blind = Path(geo["intake"]), Path(geo["blind_review"])
    parents = pair_input(intake, blind)
    selected = {row["parent"]: row["views"] for row in geo["geometry"] if row["architecture_set"] == name}
    common = {row["parent"]: [view for view in row["views"] if view["model"] == name]
              for row in geo["geometry"] if row["architecture_set"] == "both"}
    selected.update(common)
    processor, config, model_class = load_processor(name)
    torch.set_num_threads(4)
    image_processor = processor.image_processor
    patch = PATCHES[name]
    if (image_processor.patch_size, image_processor.merge_size, image_processor.temporal_patch_size) != (patch, 2, 2):
        raise ValueError("The pinned local stock processor differs from the registered spatial/temporal layout")
    renderer = frozen_renderer()
    out.mkdir(exist_ok=False)
    all_requests, rows, omissions, assets = [], [], [], set()
    for uid, views in selected.items():
        members = parents[uid]
        if [view["original_id"] for view in views] != [item["id"] for item in members]:
            raise ValueError("The requested chart field order changed from the frozen geometry")
        raw = read_rgb(members[0]["raw"])
        native = members[0]["geometry"]
        count_rows, count_cols = native["context_grid_hw"]
        context_k = count_rows * count_cols
        k = context_k + 16
        if not 0 <= native["native"]["actual_visual_k"] - k <= 3:
            raise ValueError("Two local eight-token views exceed original paired content budget")
        wh = (count_cols * patch * 2, count_rows * patch * 2)
        fit = renderer.fitted_size(*raw.size, wh)
        context, offset = renderer.canvas(raw, wh, fit)
        locals_ = [render_local(raw, context, fit, offset, view, renderer) for view in views]
        if any(item is None for item in locals_):
            omissions.append({"parent": uid, "cause": "zero_effective_rgb_dose_at_field"})
            continue
        directory = out / "images" / members[0]["blind_parent_id"]
        directory.mkdir(parents=True)
        context_spec = view_spec(context, "whole_context", directory / "context.png", patch)
        arms = {arm: [context_spec, *(view_spec(item[0][arm], f"local_{i}", directory / f"{arm}_{i}.png", patch)
                                      for i, item in enumerate(locals_, 1))] for arm in factorial.ARMS}
        cross_prompt = None
        for item in members:
            prompt = item["question"] + factorial.PROMPT_SUFFIX
            receipt, packs = {}, {}
            for arm in factorial.ARMS:
                images = (context, *(entry[0][arm] for entry in locals_))
                packs[arm], receipt[arm] = stock_pack(images, prompt, patch, processor, config, model_class, torch)
                if receipt[arm]["total_visual_k"] != k or receipt[arm]["context_visual_k"] != context_k:
                    raise ValueError("The stock CPU packet did not realize the frozen token budget")
            fixed_keys = ("input_ids_sha256", "mrope_sha256", "mrope_deltas_sha256", "visual_slots_sha256",
                          "attention_mask_sha256", "image_grid_thw")
            if any(receipt[arm][key] != receipt[LOW][key] for arm in factorial.ARMS for key in fixed_keys):
                raise ValueError("Changed pixels moved the fixed input prompt or model position")
            for arm, role, opposite in ((VALUE, "value", LABEL), (LABEL, "label", VALUE)):
                allowed = {context_k * 4 + 32 * i + r for i, view in enumerate(views) for r in view["patch_rows"][role]}
                unchanged = [index for index in range(k * 4) if index not in allowed]
                if (not torch.equal(packs[arm][unchanged], packs[LOW][unchanged])
                        or not torch.equal(packs[BOTH][unchanged], packs[opposite][unchanged])
                        or torch.equal(packs[arm], packs[LOW])):
                    raise ValueError("A factor moved BF16 source content beyond its own merger closures")
                for index in range(2):
                    local_slice = slice(4 * context_k + 32 * index, 4 * context_k + 32 * (index + 1))
                    if torch.equal(packs[arm][local_slice], packs[LOW][local_slice]):
                        raise ValueError("A source factor failed to alter either of the separate field views")
            shared_image = {arm: receipt[arm]["image_bf16_sha256"] for arm in factorial.ARMS}
            if cross_prompt is not None and shared_image != cross_prompt:
                raise ValueError("Original prompt swap does not share the exact packed visual data")
            cross_prompt = shared_image
            other, = (row for row in members if row["id"] != item["id"])
            all_requests.append({"id": item["id"], "parent": uid, "prompt": prompt, "question": item["question"],
                                 "printed_number": item["value"]["text"], "answers": item["answers"],
                                 "other_printed": other["value"]["text"], "other_answers": other["answers"],
                                 "actual_visual_k": k, "arms": arms,
                                 "source_scope": "same two native eight-token ROI views for both original questions"})
            rows.append({"parent": uid, "id": item["id"], "view_geometry": views,
                         "receipts": receipt, "doses": [result[1] for result in locals_]})
        assets.update(Path(view["path"]) for views in arms.values() for view in views)
        assets.add(Path(members[0]["raw"]["path"]))
    if torch.cuda.is_initialized():
        raise ValueError("The CPU processor initialized a CUDA device")
    manifest, receipt = out / "manifest.json", out / "processor.json"
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    save(manifest, {"items": all_requests, "arms": factorial.ARMS, "model": name,
                    "model_requests": 0, "training": False, "geometry_freeze_sha256": geo_pin,
                    "source_exposure": "reuses the independent TRAIN originals under a new simultaneous-view layout"})
    save(receipt, {"rows": rows, "model": name, "parents": len({row["parent"] for row in rows}),
                   "original_questions": len(rows), "native_cpu_packs": len(rows) * len(factorial.ARMS),
                   "omissions": omissions, "manifest_sha256": sha(manifest),
                   "model_weights_loaded": False, "gpu_requests": 0})
    paths = {snapshot, manifest, receipt, geometry_dir / "freeze.json", geometry_dir / "report.json", RENDERER,
             Path(getfile(type(processor))), Path(getfile(model_class)), *assets}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print(f"{name} two simultaneous ROI CPU preflight: {len(rows)} questions, {len(omissions)} exclusions; "
          f"{len(rows) * len(factorial.ARMS)} exact packets. Freeze {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--intake", type=Path, default=INTAKE)
    parser.add_argument("--blind", type=Path, default=BLIND)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--model", choices=tuple(PATCHES))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.model is None:
        geometry(args.intake.resolve(strict=True), args.blind.resolve(strict=True), args.out.resolve())
    else:
        if args.geometry is None:
            parser.error("CPU packet replay expects --geometry")
        cpu_check(args.geometry.resolve(strict=True), args.out.resolve(), args.model)
