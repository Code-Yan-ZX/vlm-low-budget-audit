"""Try raw reciprocal label identities inside the fixed connected 98K native receivers."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from math import ceil, floor, prod
from pathlib import Path
from shutil import copy2

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_fields_glm_preflight as source_geometry
from scripts.rres_roi_readout import tatdqa_native_connected_field_preflight as source_pack
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


connected = source_geometry.connected
geometry, native, swap, ocr = connected.geometry, connected.native, connected.shuffle, connected.ocr
worker, prior = source_pack.worker, source_pack.prior
OUT = source_pack.joint.ROOT / "cpu_tatdqa_connected_label_swap_preflight_20261203"
NATIVE, SWAP, SHAM = ARMS = "original_connected_labels", "reciprocal_connected_labels", "matched_residual_sham"
PATCH = 16
K = 98


def shifted_box(box, sender, receiver):
    scales = [(receiver[i + 2] - receiver[i]) / (sender[i + 2] - sender[i]) for i in range(2)]
    real = [receiver[i % 2] + (coordinate - sender[i % 2]) * scales[i % 2] for i, coordinate in enumerate(box)]
    return [floor(real[0]), floor(real[1]), ceil(real[2]), ceil(real[3])]


def line_records(image, specs, reader):
    measured = []
    for text, box in specs:
        reading = ocr.witness.transcribe(*reader, image.crop(box))
        measured.append({"printed_label": text, "tight_xyxy": box, "reading": reading,
                         "exact": ocr.exact(text, reading), "exact_confident": ocr.trusted(text, reading)})
    return measured


def supports(candidate, lexical, word_list, raw, renderer, spec):
    source = candidate["source_box_xyxy"]
    guard = candidate["label_support_xyxy"]
    number = candidate["digit_support_xyxy"]
    expected = read_rgb(spec)
    donor, origin = renderer.canvas(raw, tuple(candidate["canvas_wh"]), tuple(candidate["fitted_wh"]), box=source)
    if (list(origin) != candidate["canvas_origin_xy"] or expected.size != donor.size
            or expected.crop(guard).tobytes() != donor.crop(guard).tobytes()
            or expected.crop(number).tobytes() != donor.crop(number).tobytes()):
        raise ValueError("Raw source pixels no longer recreate the frozen label or numeric identity")
    allowed_names = {uid for line in lexical for uid in line["official_word_ids"]}
    excluded = []
    for word in word_list:
        if word["id"] in allowed_names:
            continue
        rect = native.project_box(native.box_from_xywh(word["bbox"]), source, candidate["fitted_wh"], origin)
        if connected.intersection_area(rect, guard):
            excluded.append({"id": word["id"], "text": word["text"]})
    label_rows, digit_rows = (connected.lattice_closure(box, PATCH) for box in (guard, number))
    if connected.intersection_area(label_rows, digit_rows) or candidate["label_patch_overlapping_printed_digits"]:
        raise ValueError("Registered reciprocal label guard reaches a protected digit row")
    return expected, donor, excluded


def audit_pair(registered, directs, reader):
    baseline = [row["baseline"] for row in registered]
    donors = [row["donor"] for row in registered]
    boxes = [row["selected"]["label_support_xyxy"] for row in registered]
    geometry_limits = swap.PROTOCOL["geometry_eligibility"]
    appearance_limits = swap.PROTOCOL["appearance_eligibility"]
    options, receipts = [], []
    for i, row in enumerate(registered):
        other = directs[1 - i]
        _, image, fit = swap.swapped_labels(donors, boxes, i)
        a, b = geometry_limits["allowed_axis_scale"]
        geometric = all(a <= axis <= b for axis in fit["axis_scales"]) and fit["anisotropy"] <= geometry_limits["max_anisotropy"]
        visual = (fit["edge_rms"] <= appearance_limits["max_edge_rms"]
                  and fit["edge_max_channel_median_difference"] <= appearance_limits["max_edge_channel_median_difference"])
        conflicting = row["foreign_author_ocr"]
        original_specs = [(line["text"], line["box_xyxy"]) for line in directs[i]]
        donor_specs = [(line["text"], shifted_box(line["box_xyxy"], boxes[1 - i], boxes[i])) for line in other]
        swapped = baseline[i].copy()
        swapped.paste(image, boxes[i][:2])
        original = line_records(baseline[i], original_specs, reader)
        transferred = line_records(swapped, donor_specs, reader)
        gates = {"authentic_axis_scale": geometric, "comparable_background_border": visual,
                 "only_source_label_words_in_receiving_box": not conflicting,
                 "normal_source_label_ocr_exact": all(record["exact_confident"] for record in original),
                 "reciprocal_donor_ocr_exact": all(record["exact_confident"] for record in transferred)}
        result = {"original_field": row["field"], "donor_field": registered[1 - i]["field"], "geometry": fit,
                  "guard_xyxy": boxes[i], "foreign_author_ocr": conflicting, "labels_before": original,
                  "donor_labels_in_destination": transferred, "gates": gates}
        receipts.append(result)
        if not all(gates.values()):
            options.append(None)
            continue
        sham, dose = swap.matched_shuffle(baseline[i], swapped, boxes[i], patch=PATCH)
        sham_original = line_records(sham, original_specs, reader)
        sham_donor = line_records(sham, donor_specs, reader)
        label_masks = np.ones((baseline[i].height, baseline[i].width), dtype=bool)
        x, y, xx, yy = boxes[i]
        label_masks[y:yy, x:xx] = False
        if any(np.any(np.asarray(image)[label_masks] != np.asarray(baseline[i])[label_masks]) for image in (swapped, sham)):
            raise ValueError("A raw glyph transfer or sham escaped its fixed receiving support")
        states = {NATIVE: baseline[i], SWAP: swapped, SHAM: sham}
        digit_box = row["selected"]["digit_xyxy"]
        digit_ocr = {name: ocr.witness.transcribe(*reader, image.crop(digit_box)) for name, image in states.items()}
        expected = row["printed_number"]
        result.update(sham=dose, sham_original_ocr=sham_original, sham_donor_ocr=sham_donor,
                      both_digits_not_edited_in_this_receiver=True, registered_digit_ocr=digit_ocr,
                      digit_rgb_sha256=sha256(baseline[i].crop(row["selected"]["digit_support_xyxy"]).tobytes()).hexdigest())
        gates.update(matched_native_patch_sham=dose["moved_energy_fraction"] >= .75,
                     sham_destroys_both_candidate_label_identities=not any(all(record["exact"] for record in family)
                                                                         for family in (sham_original, sham_donor)),
                     all_digits_exact_confident=all(ocr.trusted(expected, value) for value in digit_ocr.values()))
        options.append(states if all(gates.values()) else None)
    return options, receipts


def packed_case(item, runtime, guards):
    p, c, cls, torch = runtime
    images = {arm: [read_rgb(spec) for spec in item["arms"][arm]] for arm in ARMS}
    official, proofs = {}, {}
    for arm, view in images.items():
        pack, proof = worker.stock_pack_images(view, item["prompt"], p, c, cls, torch, local_visual_k=(14, 14))
        official[arm], proofs[arm] = pack.pixel_values.bfloat16(), proof
    labels, digits = source_pack.patch_rows(images[NATIVE][0], images[NATIVE][1:], guards)
    untouched = sorted(set(range(4 * K)) - labels)
    if (any(w["actual_visual_k"] != K for w in proofs.values())
            or any(w[key] != proofs[NATIVE][key] for w in proofs.values() for key in prior.LAYOUT)
            or any(not torch.equal(view[untouched], official[NATIVE][untouched]) for view in official.values())
            or any(torch.equal(official[arm], official[NATIVE]) for arm in (SWAP, SHAM))
            or torch.equal(official[SWAP], official[SHAM])):
        raise ValueError("Reciprocal content failed the registered 98K BF16 scope or fixed positional layout")
    return {"id": item["id"], "arms": proofs, "allowed_label_patch_rows": sorted(labels),
            "fixed_numeric_patch_rows": sorted(digits), "numeric_bf16_sha256": worker.tensor_sha(official[NATIVE][sorted(digits)], torch),
            "view_bf16_sha256": {arm: [worker.tensor_sha(chunk, torch) for chunk in view.split(
                [prod(grid) for grid in proofs[arm]["image_grid_thw"]])] for arm, view in official.items()}}


def run(out):
    source = source_pack.CONNECTED
    if (verify_freeze(source) != source_pack.CONNECTED_SHA or verify_freeze(geometry.OUT) != connected.band.GEOMETRY_SHA
            or verify_freeze(geometry.INTAKE) != geometry.INTAKE_SHA):
        raise ValueError("The full five connected parent geometric and source bindings changed")
    verify_freeze(source_pack.OUT)
    panels = read(source / "views.json")["items"]
    if len(panels) != 5 or sum(item["no_extra_printed_numbers"] for item in panels) != 4:
        raise ValueError("Must keep all four predeclared strict parents and the separately reported sensitivity page")
    proof_pages = {row["parent"]: row for row in read(source / "report.json")["pages"]}
    author = {row["parent"]: row for row in read(geometry.OUT / "report.json")["pages"]}
    originals = {row["id"]: row for row in read(geometry.INTAKE / "manifest.json")["items"]}
    question_pack, question_proofs = (read(source_pack.OUT / key) for key in ("manifest.json", "processor.json"))
    reader_model, reader_deps = ocr.model_files()
    reader = ocr.recognizer(reader_model)
    renderer = connected.frozen_renderer()
    out.mkdir(exist_ok=False)
    png = out / "images"
    png.mkdir()
    produced, optical = {}, []
    for item in panels:
        parent = item["parent"]
        page = author[parent]
        raw = read_rgb(page["raw"])
        refs = {field["original_id"]: field for field in proof_pages[parent]["fields"]}
        fields = {field["id"]: field for field in page["fields"]}
        registered, directs = [], []
        for row in item["fields"]:
            fid = row["original_id"]
            candidate = source_geometry.selected_proof(refs[fid], row)
            baseline, donor, excluded = supports(candidate, fields[fid]["lexical_lines"], originals[fid]["official_ocr_words"],
                                                raw, renderer, row["arms"][connected.ARMS[1]])
            registered.append({"field": fid, "selected": candidate, "baseline": baseline, "donor": donor,
                               "foreign_author_ocr": excluded, "printed_number": refs[fid]["printed_number"]})
            directs.append(candidate["lexical_lines"])
        variants, receipts = audit_pair(registered, directs, reader)
        result = {"parent": parent, "blind_parent": page["blind_parent"], "strict_two_numbers_only": item["no_extra_printed_numbers"],
                  "fields": receipts, "reciprocal_and_exact_sham_eligible": all(v is not None for v in variants)}
        optical.append(result)
        if not result["reciprocal_and_exact_sham_eligible"]:
            continue
        field_views = {}
        for idx, (reg, arms) in enumerate(zip(registered, variants, strict=True)):
            view = {arm: native.view_spec(image, f"connected_{idx}", png / f"{page['blind_parent']}_{idx}_{arm}.png", PATCH)
                    for arm, image in arms.items()}
            guard = {key: reg["selected"][key] for key in ("label_support_xyxy", "digit_support_xyxy")}
            guard["numeric_keep_xyxy"] = guard.pop("digit_support_xyxy")
            field_views[reg["field"]] = (view, guard)
        produced[parent] = (item["context"], field_views, result["strict_two_numbers_only"])
    manifest, packs = [], []
    if produced:
        p, c, cls, torch, versions = worker.initialize(question_proofs)
        torch.set_num_threads(4)
        visual = {}
        for item in question_pack["items"]:
            parent = item["parent"]
            if parent not in produced:
                continue
            ctx, field_views, strict = produced[parent]
            order = [field_views[fid] for fid in item["armed_field_order"]]
            arms = {arm: [ctx, *(view[arm] for view, _ in order)] for arm in ARMS}
            uid = item["id"] + "/connected-reciprocal-labels"
            row = {**item, "id": uid, "arms": arms, "strict_two_numbers_only": strict}
            pack = packed_case(row, (p, c, cls, torch), [guard for _, guard in order])
            identity = parent, item["image_order"]
            if visual.setdefault(identity, pack["view_bf16_sha256"]) != pack["view_bf16_sha256"]:
                raise ValueError("Two original questions do not share their exact visual arrays")
            manifest.append(row)
            packs.append(pack)
        for parent in produced:
            first, second = (visual[parent, order] for order in source_pack.joint.ORDERS)
            if any(second[arm] != [parts[0], parts[2], parts[1]] for arm, parts in first.items()):
                raise ValueError("Crop order reversal changed more than the two exact local image chunks")
        if torch.cuda.is_initialized():
            raise ValueError("The connected swap CPU assessment initialized CUDA")
        save(out / "processor.json", {"rows": packs, "runtime": versions, "cpu_packs": 3 * len(packs),
                                      "gpu_requests": 0, "model_weights_loaded": False})
    reasons = Counter(name for row in optical for field in row["fields"] for name, passed in field["gates"].items() if not passed)
    save(out / "manifest.json", {"items": manifest, "study_kind": "connected_98k_raw_reciprocal_label_identity_swap",
                                 "model_outcomes_read": False, "training": False, "vlm_requests": 0})
    save(out / "report.json", {"full_audited_parents": 5, "strict_audited": 4, "sensitivity_audited": 1,
                               "complete_three_arm_parents": len(produced), "completed_strict_parents": sum(entry[2] for entry in produced.values()),
                               "candidate_source_freeze_sha256": source_pack.CONNECTED_SHA, "failure_gate_counts_by_direction": reasons,
                               "signed_dose_origin": "Full reciprocal source label minus the same native original-label receiver, per 16px patch",
                               "physical_rows": optical, "model_outcomes_read": False, "gpu_requests": 0})
    snap = Path(copy2(__file__, out / Path(__file__).name))
    paths = {snap, source / "freeze.json", source / "views.json", source / "report.json", source_pack.OUT / "freeze.json", geometry.OUT / "report.json",
             geometry.OUT / "freeze.json", geometry.INTAKE / "freeze.json", Path(source_geometry.__file__), Path(swap.__file__), *reader_deps}
    paths.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("All five assessed; three-arm qualified", len(produced), "by-direction rejection", dict(reasons), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
