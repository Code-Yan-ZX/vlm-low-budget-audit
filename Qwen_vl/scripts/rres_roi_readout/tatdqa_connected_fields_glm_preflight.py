"""Reproduce the frozen five connected source fields on GLM's native 14px patch grid."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.util import find_spec
from math import prod
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_label_swap_glm as glm
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as reference
from scripts.rres_roi_readout import tatdqa_native_connected_fields as connected
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = reference.joint.ROOT
OUT = ROOT / "cpu_tatdqa_native_connected_fields_glm_preflight_20261203"
PATCH, MERGE = 14, 28
LOCAL_K, TOTAL_K = 14, 98
ARMS = connected.ARMS
LOW, REAL, SHAM = ARMS
FIXED = (*glm.stock.LAYOUT_FIELDS, "rendered_prompt_sha256", "grid_thw", "visual_k", "packed_vision_rows", "image_slots")


def selected_proof(report_field, staged):
    possible = [row for row in report_field["budgets"][str(LOCAL_K)] if row["eligible"]]
    strict = [row for row in possible if not row["other_printed_digits"]]
    chosen = (strict or possible)[0]
    if (chosen["canvas_wh"] != staged["arms"][REAL]["wh"] or chosen["label_support_xyxy"] != staged["label_support_xyxy"]
            or chosen["digit_support_xyxy"] != staged["numeric_keep_xyxy"]):
        raise ValueError("Selected exact physical Qwen3 crop cannot be reconstructed from the optical report")
    return chosen


def render_field(page, field, numbers, raw, context, geometry, renderer, reader):
    source = geometry["source_box_xyxy"]
    size = tuple(dim * 7 // 8 for dim in geometry["canvas_wh"])
    if any(side % MERGE for side in size) or prod(size) // MERGE ** 2 != LOCAL_K:
        raise ValueError("Mapped GLM view would change the fixed local budget")
    fit = renderer.fitted_size(source[2] - source[0], source[3] - source[1], size)
    donor, observed, origin, context_box = connected.band.band_crop(raw, context, page, source, size, fit, renderer)
    extent = source[2] - source[0], source[3] - source[1]
    bounds = (*origin, origin[0] + fit[0], origin[1] + fit[1])

    def project(raw_box, margin=0):
        shifted = [point - source[i % 2] for i, point in enumerate(raw_box)]
        return connected.band.protected_rect(connected.geometry.project(shifted, extent, fit, origin, size, margin), bounds, (0, 0, 0, 0))

    number = numbers[field["value_annotation_id"]]
    labels = field["lexical_lines"]
    label = project(connected.geometry.union([line["source_xyxy"] for line in labels]), margin=1)
    digit = project(number["source_xyxy"], margin=2)
    digit_tight = project(number["source_xyxy"])
    label_group, digit_group = [connected.lattice_closure(box, PATCH) for box in (label, digit)]
    present = {uid: project(row["source_xyxy"], margin=1) for uid, row in numbers.items()
               if connected.intersection_area(row["source_xyxy"], source)}
    overlaps = [uid for uid, box in present.items() if connected.intersection_area(label_group, box)]
    proof = {"original_id": field["id"], "source_box_xyxy": source, "context_box": context_box, "canvas_wh": size,
             "native_field_k": LOCAL_K, "label_support_xyxy": label, "numeric_keep_xyxy": digit,
             "label_patch_closure_xyxy": label_group, "numeric_patch_closure_xyxy": digit_group,
             "overlapping_annotated_numerals": overlaps, "printed_number": number["text"],
             "label_placement_xyxy": {line["text"]: project(line["source_xyxy"]) for line in labels}}
    if overlaps or connected.intersection_area(label_group, digit_group):
        return None, proof | {"eligible": False, "reason": "native_14px_label_closure_intersects_a_protected_digit"}
    base = observed.copy()
    base.paste(donor.crop(digit), digit[:2])
    real = base.copy()
    real.paste(donor.crop(label), label[:2])
    sham, dose = connected.shuffle.matched_shuffle(base, real, label, patch=PATCH)
    rasters = {LOW: base, REAL: real, SHAM: sham}
    base_rgb = np.asarray(base)
    x0, y0, x1, y1 = label
    keep = np.ones(base_rgb.shape[:2], dtype=bool)
    keep[y0:y1, x0:x1] = False
    if any(np.any(np.asarray(image)[keep] != base_rgb[keep]) for image in rasters.values()):
        raise ValueError("A native GLM label arm changed fixed numeric or non-label RGB")
    ocr = connected.ocr
    number_reads = {arm: ocr.witness.transcribe(*reader, image.crop(digit_tight)) for arm, image in rasters.items()}
    label_reads = []
    for line in labels:
        roi = project(line["source_xyxy"])
        reads = {arm: ocr.witness.transcribe(*reader, image.crop(roi)) for arm, image in rasters.items()}
        label_reads.append({"text": line["text"], "tight_box": roi, "ocr": reads,
                            "real_exact_confident": ocr.trusted(line["text"], reads[REAL]),
                            "controls_exact": [name for name in (LOW, SHAM) if ocr.exact(line["text"], reads[name])]})
    extras = [{"author_id": uid, "text": numbers[uid]["text"], "projected_box": box,
               "low_ocr": ocr.witness.transcribe(*reader, base.crop(box))}
              for uid, box in present.items() if uid != number["word_id"] and box[2] > box[0] and box[3] > box[1]]
    gates = {"all_digit_arms_exact": all(ocr.trusted(number["text"], value) for value in number_reads.values()),
             "all_real_labels_exact": all(row["real_exact_confident"] for row in label_reads),
             "all_low_sham_labels_inexact": all(not row["controls_exact"] for row in label_reads),
             "native_signed_sham_relocated_at_least_75_percent": dose["moved_energy_fraction"] >= .75}
    proof.update(same_support_sham=dose, unchanged_pixels_outside_label=True, label_ocr=label_reads,
                 digit_ocr=number_reads, extra_numeral_ocr=extras, optical_gates=gates, eligible=all(gates.values()),
                 numeric_rgb_sha256=sha256(base.crop(digit).tobytes()).hexdigest())
    return rasters, proof


def pack_batch(item, arm, runtime):
    processor, config, torch, cls = runtime
    views = item["arms"][arm]
    content = [{"type": "image"} for _ in views] + [{"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=[read_rgb(view) for view in views], text=prompt, return_tensors="pt")
    grids = batch.image_grid_thw.tolist()
    cells = [prod(grid) for grid in grids]
    total = int((batch.input_ids == config.image_token_id).sum())
    if (grids != [view["grid"] for view in views] or cells != [280, 56, 56] or total != TOTAL_K
            or list(batch.pixel_values.shape) != [392, 1176]):
        raise ValueError("Stock GLM changed the three physical views or 70+14+14 visual token counts")
    positions, delta = cls.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                          image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    proof = {"grid_thw": grids, "visual_k": total, "packed_vision_rows": len(batch.pixel_values), "image_slots": 3,
             "rgb_sha256": [view["rgb_sha256"] for view in views], "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(),
             **glm.stock.tensor_identities(batch, positions, delta, torch)}
    return batch, proof


def pack(item, arm, runtime):
    batch, proof = pack_batch(item, arm, runtime)
    return batch.pixel_values.bfloat16(), proof


def verify_family(item, fields, runtime):
    torch = runtime[2]
    matrices, witnesses = {}, {}
    for arm in ARMS:
        matrices[arm], witnesses[arm] = pack(item, arm, runtime)
    if any(proof[key] != witnesses[LOW][key] for proof in witnesses.values() for key in FIXED):
        raise ValueError("Changing GLM label content changed prompt, grid or fixed position layout")
    labels, digits = set(), set()
    for idx, field in enumerate(fields):
        w, h = field["canvas_wh"]
        start = 280 + idx * 56
        native_rows = list(connected.native.block_rows(h // PATCH, w // PATCH, PATCH, 2))
        for j, (_, _, bounds) in enumerate(native_rows):
            if connected.native.intersects(bounds, field["label_support_xyxy"]):
                labels.add(start + j)
            if connected.native.intersects(bounds, field["numeric_keep_xyxy"]):
                digits.add(start + j)
    if labels & digits or not labels or not digits:
        raise ValueError("The GLM protected digit and candidate label patch rows overlap or are empty")
    outside = sorted(set(range(392)) - labels)
    unchanged = all(torch.equal(matrix[outside], matrices[LOW][outside]) for matrix in matrices.values())
    changed = all(not torch.equal(matrices[arm], matrices[LOW]) for arm in (REAL, SHAM))
    hashes = {arm: [glm.tensor_digest(chunk, torch) for chunk in matrix.split((280, 56, 56))] for arm, matrix in matrices.items()}
    return {"id": item["id"], "arms": witnesses, "allowed_label_patch_rows": sorted(labels),
            "protected_digit_patch_rows": sorted(digits), "outside_label_cpu_bf16_exact": unchanged,
            "nonempty_glm_label_changes": changed, "chunk_bf16_sha256": hashes}


def run(out):
    source, geometry = reference.CONNECTED, connected.geometry.OUT
    if verify_freeze(source) != reference.CONNECTED_SHA or verify_freeze(geometry) != connected.band.GEOMETRY_SHA:
        raise ValueError("Expected the exact existing five physical connected geometries")
    verify_freeze(reference.OUT)
    qwen_views = read(source / "views.json")["items"]
    optical_qwen = {p["parent"]: p for p in read(source / "report.json")["pages"]}
    author_pages = {p["parent"]: p for p in read(geometry / "report.json")["pages"]}
    old_qa = read(reference.OUT / "manifest.json")["items"]
    if len(qwen_views) != 5 or sum(row["no_extra_printed_numbers"] for row in qwen_views) != 4 or len(old_qa) != 20:
        raise ValueError("Cannot omit any original connected source candidate")
    runtime = glm.stock.make_processor(glm.stock.MODEL)
    runtime[2].set_num_threads(4)
    renderer = connected.frozen_renderer()
    model, ocr_deps = connected.ocr.model_files()
    reader = connected.ocr.recognizer(model)
    out.mkdir(exist_ok=False)
    png = out / "images"
    png.mkdir()
    stage, parents, rows, packets = {}, [], [], []
    for earlier in qwen_views:
        parent = earlier["parent"]
        original = author_pages[parent]
        raw = read_rgb(original["raw"])
        ctx_size = tuple(side * 7 // 8 for side in earlier["context"]["wh"])
        fit = renderer.fitted_size(*raw.size, ctx_size)
        context, origin = renderer.canvas(raw, ctx_size, fit)
        page = {**original, "context_fitted_wh": fit, "context_origin_xy": origin}
        prefix = original["blind_parent"]
        ctx = connected.native.view_spec(context, "whole_context", png / f"{prefix}_context.png", PATCH)
        by_field = {field["id"]: field for field in original["fields"]}
        old_optics = {row["original_id"]: row for row in optical_qwen[parent]["fields"]}
        numbers = {word["word_id"]: word for word in original["all_annotated_digit_guards"]}
        fields, attempted = {}, []
        for idx, row in enumerate(earlier["fields"]):
            fid = row["original_id"]
            basis = selected_proof(old_optics[fid], row)
            images, optic = render_field(page, by_field[fid], numbers, raw, context, basis, renderer, reader)
            attempted.append(optic)
            if images:
                views = {name: connected.native.view_spec(img, f"connected_{idx}", png / f"{prefix}_{idx}_{name}.png", PATCH)
                         for name, img in images.items()}
                fields[fid] = (views, optic)
        parent_row = {"parent": parent, "blind_parent": prefix, "source_no_extra_printed_numbers": earlier["no_extra_printed_numbers"],
                      "fields": attempted, "both_fields_optically_eligible": all(row["eligible"] for row in attempted),
                      "both_fields_safe_to_pack": len(fields) == 2}
        parents.append(parent_row)
        if len(fields) == 2:
            stage[parent] = (ctx, fields, parent_row)
    peers = {}
    for earlier in old_qa:
        parent = earlier["parent"]
        if parent not in stage:
            continue
        context, lookup, parent_row = stage[parent]
        fields = [lookup[fid] for fid in earlier["armed_field_order"]]
        views = {arm: [context, *(spec[arm] for spec, _ in fields)] for arm in ARMS}
        item = {**earlier, "arms": views, "actual_visual_k": TOTAL_K, "eligible_for_strict_label_panel": parent_row["both_fields_optically_eligible"]}
        proof = verify_family(item, [register for _, register in fields], runtime)
        if not proof["outside_label_cpu_bf16_exact"] or not proof["nonempty_glm_label_changes"]:
            item["eligible_for_strict_label_panel"] = False
        key = (parent, item["image_order"])
        if peers.setdefault(key, proof["chunk_bf16_sha256"]) != proof["chunk_bf16_sha256"]:
            raise ValueError("The original two questions do not share intact GLM visual arrays")
        rows.append(item)
        packets.append(proof)
    for parent in stage:
        forward, reverse = (peers[parent, order] for order in reference.joint.ORDERS)
        if any(reverse[arm] != [value[0], value[2], value[1]] for arm, value in forward.items()):
            raise ValueError("Reversal did more than exchange the two fixed-field visual arrays")
    if runtime[2].cuda.is_initialized():
        raise ValueError("GLM CPU-only qualification initialized CUDA")
    save(out / "manifest.json", {"study_kind": "connected_field_label_native_glm14_exact_physical_transfer", "items": rows,
                                 "arms": ARMS, "actual_k": TOTAL_K, "training": False, "vlm_requests": 0})
    save(out / "physical.json", {"source_geometry_freeze_sha256": reference.CONNECTED_SHA, "candidate_parents": 5,
                                 "transfer": "Direct raw donor and observed GLM native crop at unchanged exact physical source bounds. "
                                             "Whole low page rendered at the same K=70. Each GLM crop has K=14 and recomputed 14px sham.",
                                 "qualified_optical_parents": sum(p["both_fields_optically_eligible"] for p in parents),
                                 "safe_to_pack_parents": len(stage), "parents": parents,
                                 "model_outcomes_read": False, "gpu_requests": 0})
    projection_dependency = Path(find_spec("pyarrow").origin)
    save(out / "processor.json", {"runtime": glm.author_config(runtime), "manifest_sha256": sha(out / "manifest.json"),
                                  "geometry_projection_import_dependency": str(projection_dependency),
                                  "cpu_packs": 3 * len(packets), "cases": packets, "weight_tensors_loaded": False, "gpu_requests": 0})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    pins = {snap, source / "freeze.json", source / "views.json", source / "report.json", geometry / "freeze.json", geometry / "report.json",
            reference.OUT / "freeze.json", reference.OUT / "manifest.json", projection_dependency,
            Path(glm.__file__), Path(connected.__file__), connected.RENDERER, *ocr_deps}
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print(f"GLM {len(stage)} of 5 safe to pack, {sum(p['both_fields_optically_eligible'] for p in parents)} strict OCR, "
          f"{len(packets) * 3} CPU packets; freeze {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
