"""Freeze natural reciprocal label swaps with both numeric input groups untouched."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as prepared
from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
from scripts.rres_roi_readout.stroke_filter_prepare import (
    box_from_xywh, integer_box, intersection_area, pin, project_box, read_rgb,
)


ROOT = prepared.ROOT
SOURCE = ROOT / "cpu_infovqa_field_two_roi_qwen3_20261202_v2"
OUTPUT = ROOT / "cpu_infovqa_field_two_roi_label_swap_20261203"
NATIVE = prepared.SOURCE
SWAP, SHUFFLE = "reciprocal_label_swap", "matched_label_residual_shuffle"
MAIN_ARMS = (NATIVE, SWAP)
PATCH = 16
PROTOCOL = {
    "end_point": "Swap both labels without changing either number or question. A reciprocal answer follows each queried label to the other original printed value.",
    "native_arm": NATIVE,
    "label_receiving_support": "The fixed projected tight label rectangle has a 1px margin inside the pre-existing label guard",
    "destination_rule": "Only replace the recipient label rectangle with the opposite original source ROI's label rectangle",
    "coordinate_rule": "Bicubic fit to the frozen rectangle, no text rendering or position change",
    "geometry_eligibility": {"allowed_axis_scale": [.45, 2.25], "max_anisotropy": 1.8},
    "contamination_eligibility": "No other official OCR box intersects either tight label rectangle",
    "appearance_eligibility": {"max_edge_rms": 48, "max_edge_channel_median_difference": 48},
    "ocr_gate": "Frozen CPU PP-OCRv4 reads the original label and the opposite donor in swapped pixels with existing confidence thresholds",
    "shuffle_control": "Exact signed RGB vector multiset per native patch, no clipping, moved energy ≥75% and neither original nor donor label transcribed",
    "case_policy": "Use every eligible parent; require both reciprocal directions. Controls are a reported subset; no VLM outcome use.",
    "numbers": "Both native numeric closure groups equal the full-source input bitwise in all arms",
}


def label_rect(view, item):
    box = tuple(integer_box(view["projected_boxes"]["label"], margin=1))
    guard = view["guard_xyxy"]["label"]
    if any(box[i] < guard[i] for i in (0, 1)) or any(box[i] > guard[i] for i in (2, 3)):
        raise ValueError("Tight receiving label box escaped the previously registered guard")
    others = []
    for word in item["official_ocr_words"]:
        if word["id"] == item["label"]["id"]:
            continue
        other = project_box(box_from_xywh(word["bbox"]), view["source_box"], view["fitted_wh"], view["origin_xy"])
        if intersection_area(box, other) > 0:
            others.append(word["id"])
    return box, others


def border(array):
    return np.concatenate((array[0], array[-1], array[1:-1, 0], array[1:-1, -1]))


def swapped_labels(source, boxes, index):
    own, opposite = [source[i].crop(boxes[i]) for i in (index, 1 - index)]
    scales = [to / frm for to, frm in zip(own.size, opposite.size, strict=True)]
    anisotropy = max(scales) / min(scales)
    donor = opposite.resize(own.size, Image.Resampling.BICUBIC)
    a, b = [border(np.asarray(image, dtype=np.float64)) for image in (own, donor)]
    rms = float(np.square(a - b).mean() ** .5)
    channel_median_difference = float(np.max(np.abs(np.median(a, axis=0) - np.median(b, axis=0))))
    evidence = {"axis_scales": scales, "anisotropy": anisotropy, "edge_rms": rms,
                "edge_max_channel_median_difference": channel_median_difference}
    return own, donor, evidence


def matched_shuffle(native, swap, box, patch=PATCH):
    """Move the true RGB residual by legal native-patch bijections."""
    base, high = map(lambda image: np.asarray(image, dtype=np.int16), (native, swap))
    residual = high - base
    out = base.copy()
    energy, moved = 0, 0
    tile_receipts = []
    x0, y0, x1, y1 = box
    for top in range(y0 // patch * patch, y1, patch):
        for left in range(x0 // patch * patch, x1, patch):
            ys, xs = np.mgrid[max(top, y0):min(top + patch, y1), max(left, x0):min(left + patch, x1)].reshape(2, -1)
            coords = np.stack((xs, ys), axis=1)
            footprint = np.abs(coords[:, None] - coords[None, :]).max(axis=2)
            original = residual[ys, xs]
            weights = np.square(original, dtype=np.int64).sum(axis=1)
            alternatives = base[ys, xs, None] + original[None, :]
            legal = np.all((alternatives >= 0) & (alternatives <= 255), axis=2)
            legal &= footprint >= 3
            np.fill_diagonal(legal, True)
            different = np.any(original[:, None] != original[None, :], axis=2)
            reward = different * (weights[None, :] * (1 + len(original) * patch) + footprint)
            positions, donors = linear_sum_assignment(np.where(legal, -reward, np.inf))
            if not np.array_equal(positions, np.arange(len(original))):
                raise ValueError("Native-patch residual assignment omitted a receiving pixel")
            transformed = original[donors]
            before, after = vector_multiset(original), vector_multiset(transformed)
            if not np.array_equal(before, after):
                raise ValueError("The signed RGB multiset of the supposed matched control changed")
            out[ys, xs] += transformed
            altered = np.any(transformed != original, axis=1)
            restored = weights[donors][altered]
            contribution, shifted = int(weights.sum()), int(restored.sum())
            energy += contribution
            moved += shifted
            tile_receipts.append({"patch_origin_xy": [left, top], "signed_vector_multiset_sha256": sha256(before.tobytes()).hexdigest(),
                                  "rgb_sse": contribution, "rgb_sse_relocated": shifted})
    if (out.min() < 0 or out.max() > 255 or np.square(out - base, dtype=np.int64).sum() != energy
            or np.count_nonzero(np.any(out != base, axis=2)) != np.count_nonzero(np.any(residual, axis=2))):
        raise ValueError("The exact signed RGB-dose or changed-pixel count differed")
    return Image.fromarray(out.astype(np.uint8)), {"rgb_sse": energy, "moved_energy_fraction": moved / energy if energy else 0,
                                                   "patches": tile_receipts}


def render_candidate(items, view_geometry, images, recognizer, patch=PATCH):
    rectangles, extra = zip(*(label_rect(view, item) for view, item in zip(view_geometry, items, strict=True)), strict=True)
    reasons, optical, changed = set(), [], []
    control, control_receipts = [], []
    for i, image in enumerate(images):
        label, donor_label = (items[k]["label"]["text"] for k in (i, 1 - i))
        baseline_crop, donor, fit = swapped_labels(images, rectangles, i)
        if extra[i]:
            reasons.add("other_official_ocr_word_intersects_label")
        scale_min, scale_max = PROTOCOL["geometry_eligibility"]["allowed_axis_scale"]
        if not all(scale_min <= scale <= scale_max for scale in fit["axis_scales"]) or fit["anisotropy"] > 1.8:
            reasons.add("donor_label_transform_outside_fixed_bounds")
        if fit["edge_rms"] > 48 or fit["edge_max_channel_median_difference"] > 48:
            reasons.add("donor_border_appearance_outside_fixed_bounds")
        before = ocr.witness.transcribe(*recognizer, baseline_crop)
        after = ocr.witness.transcribe(*recognizer, donor)
        if not ocr.trusted(label, before):
            reasons.add("unverified_native_label_readability")
        if not ocr.trusted(donor_label, after):
            reasons.add("unverified_swapped_label_readability")
        if ocr.witness.normalize(label) == ocr.witness.normalize(donor_label):
            reasons.add("label_identity_not_distinct")
        optical.append({"original_label": label, "donor_label": donor_label, "receiver_xyxy": rectangles[i],
                        "donor_xyxy": rectangles[1 - i], "other_official_ocr_word_ids": extra[i],
                        "transform_and_appearance": fit, "native_cpu_ocr": before, "swapped_cpu_ocr": after})
        changed_image = image.copy()
        changed_image.paste(donor, rectangles[i][:2])
        changed.append(changed_image)
    if reasons:
        return changed, None, {"reasons": sorted(reasons), "optical": optical}
    for i, (image, exchanged, rectangle) in enumerate(zip(images, changed, rectangles, strict=True)):
        sham, proof = matched_shuffle(image, exchanged, rectangle, patch)
        reading = ocr.witness.transcribe(*recognizer, sham.crop(rectangle))
        if proof["moved_energy_fraction"] >= .75 and not any(
                ocr.exact(item["label"]["text"], reading) for item in items):
            control.append(sham)
        control_receipts.append({**proof, "cpu_ocr_after_shuffle": reading})
    return changed, control if len(control) == 2 else None, {"reasons": [], "optical": optical,
                                                             "shuffle_evidence": control_receipts}


def prepare(source, out, intake=prepared.INTAKE):
    source_pin = verify_freeze(source)
    intake_pin = verify_freeze(intake)
    data = read(source / "manifest.json")
    cpu = read(source / "processor.json")
    model = data["model"]
    if (model not in prepared.PATCHES or data["model_requests"] or data["training"] or cpu["gpu_requests"]
            or cpu["manifest_sha256"] != sha(source / "manifest.json")):
        raise ValueError("The baseline must be the frozen natural three-image CPU input")
    patch = prepared.PATCHES[model]
    by_parent, packed = defaultdict(list), {row["id"]: row for row in cpu["rows"]}
    for item in data["items"]:
        by_parent[item["parent"]].append(item)
    originals = {item["id"]: item for item in read(intake / "manifest.json")["items"]}
    recognizer_path, ocr_dependencies = ocr.model_files()
    recognizer = ocr.recognizer(recognizer_path)
    out.mkdir(exist_ok=False)
    snap = Path(copy2(__file__, out / Path(__file__).name))
    save(out / "protocol.json", PROTOCOL)
    eligible, audit = [], []
    for _, members in by_parent.items():
        if len(members) != 2 or members[0]["arms"] != members[1]["arms"]:
            raise ValueError("Natural input did not use exact shared images for the two original questions")
        view_geometry = packed[members[0]["id"]]["view_geometry"]
        if [view["original_id"] for view in view_geometry] != [item["id"] for item in members]:
            raise ValueError("The two fixed input positions no longer correspond to the original questions")
        annotations = [originals[row["id"]] for row in members]
        if any(item["question"] != ann["question"] or item["parent"] != ann["parent"]
               for item, ann in zip(members, annotations, strict=True)):
            raise ValueError("Source questions do not match the blind intake")
        natural = [read_rgb(view) for view in members[0]["arms"][NATIVE]]
        exchanged, control, evidence = render_candidate(annotations, view_geometry, natural[1:], recognizer, patch)
        audit.append({"parent": members[0]["parent"], "question_ids": [row["id"] for row in members],
                      "matched_shuffle": control is not None, **evidence})
        if not evidence["reasons"]:
            eligible.append((members, view_geometry, natural, exchanged, control, evidence))
    print("Physical and CPU OCR swap census:", len(eligible), "eligible pairs,", len(by_parent), "audited; exclusions",
          dict(Counter(reason for row in audit for reason in row["reasons"])), flush=True)
    tensors = []
    if eligible:
        import torch
        torch.set_num_threads(4)
        processor, config, model_class = prepared.load_processor(model)
        for members, geometry, native, exchanged, control, evidence in eligible:
            directory = out / "images" / originals[members[0]["id"]]["blind_parent_id"]
            directory.mkdir(parents=True)
            views = {NATIVE: members[0]["arms"][NATIVE]}
            local = {NATIVE: native[1:], SWAP: exchanged}
            if control is not None:
                local[SHUFFLE] = control
            for arm, crops in local.items():
                if arm != NATIVE:
                    views[arm] = [views[NATIVE][0], *(prepared.view_spec(image, f"local_{i}",
                                                                        directory / f"{arm}_{i}.png", patch)
                                                     for i, image in enumerate(crops, 1))]
            context = native[0]
            peer = None
            for i, item in enumerate(members):
                prompt, receipts, input_rows = item["prompt"], {}, {}
                for arm, crops in local.items():
                    input_rows[arm], receipts[arm] = prepared.stock_pack((context, *crops), prompt, patch,
                                                                       processor, config, model_class, torch)
                native_receipt = receipts[NATIVE]
                expected = packed[item["id"]]["receipts"][NATIVE]
                if native_receipt != expected:
                    raise ValueError("Unswapped native control differs from the source CPU packet")
                unaffected = []
                for model_slot, view in enumerate(geometry):
                    origin = 4 * native_receipt["context_visual_k"] + 32 * model_slot
                    numeric, label = (view["patch_rows"][role] for role in prepared.ROLES)
                    unaffected.extend((origin + j, (j in numeric, j not in label)) for j in range(32))
                numeric = [j for j, (is_number, _) in unaffected if is_number]
                outside_label = [*range(4 * native_receipt["context_visual_k"]),
                                 *(j for j, (_, unchanged) in unaffected if unchanged)]
                for arm, vector in input_rows.items():
                    if (receipts[arm]["input_ids_sha256"] != native_receipt["input_ids_sha256"]
                            or receipts[arm]["mrope_sha256"] != native_receipt["mrope_sha256"]
                            or not torch.equal(vector[numeric], input_rows[NATIVE][numeric])
                            or not torch.equal(vector[outside_label], input_rows[NATIVE][outside_label])
                            or arm != NATIVE and torch.equal(vector, input_rows[NATIVE])):
                        raise ValueError("A swapped image changed a numeric/nonlabel group or exact receiving geometry")
                image_digests = {arm: row["image_bf16_sha256"] for arm, row in receipts.items()}
                if peer is not None and image_digests != peer:
                    raise ValueError("The two original questions no longer receive exactly the same BF16 images")
                peer = image_digests
                tensors.append({**item, "arms": views, "receipts": receipts,
                                "original_label": evidence["optical"][i]["original_label"],
                                "expected_swapped_answer": members[1 - i]["printed_number"],
                                "expected_swapped_answer_aliases": members[1 - i]["answers"],
                                "numeric_bf16_equal_full_source": True, "nonlabel_bf16_equal_native": True,
                                "optical": evidence})
        if torch.cuda.is_initialized():
            raise ValueError("The CPU protocol unexpectedly initialized CUDA")
    save(out / "manifest.json", {"items": [{key: value for key, value in row.items() if key not in ("optical", "receipts")}
                                          for row in tensors], "arms": MAIN_ARMS,
                                 "optional_arm": SHUFFLE, "source_freeze_sha256": source_pin, "training": False,
                                 "model": model, "patch_size": patch, "source_prepare_directory": str(source),
                                 "source_intake_directory": str(intake),
                                 "model_requests": 0, "source_scope": "same original charts, natural label reciprocity"})
    save(out / "processor.json", {"rows": [{"id": row["id"], "parent": row["parent"], "receipts": row["receipts"]}
                                            for row in tensors], "vlm_weights_loaded": False,
                                 "cpu_ocr_weights_loaded": True, "gpu_requests": 0})
    save(out / "report.json", {"protocol": PROTOCOL, "candidate_parent_count": len(by_parent),
                               "eligible_parent_count": len(eligible), "eligible_shuffle_parent_count": sum(
                                   chosen[4] is not None for chosen in eligible),
                               "model_outcomes_read": False, "model_requests": 0, "source_freeze_sha256": source_pin,
                               "source_intake_freeze_sha256": intake_pin, "parents": audit})
    documents = {source / "freeze.json", source / "manifest.json", source / "processor.json",
                 intake / "freeze.json", intake / "manifest.json", snap,
                 Path(prepared.__file__), Path(ocr.__file__), *ocr_dependencies}
    documents.update(path for path in out.rglob("*") if path.is_file())
    documents.update(Path(view["path"]) for item in tensors for views in item["arms"].values() for view in views)
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(documents)]})
    print(f"Reciprocal label swap admits {len(eligible)} charts and {len(tensors)} fixed original questions. "
          f"Freeze {verify_freeze(out)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--intake-dir", type=Path, default=prepared.INTAKE)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.out.resolve(), args.intake_dir.resolve(strict=True))
