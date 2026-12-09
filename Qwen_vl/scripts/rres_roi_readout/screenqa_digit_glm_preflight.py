"""Re-render the exact six ScreenQA screens and numeric rectangles on the native GLM grid."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_fields_glm_run as glm_run
from scripts.rres_roi_readout import screenqa_digit_shared_qwen3_run as screen
from scripts.rres_roi_readout.source_lowfail_residual_prepare import vector_multiset
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


glm, stock, digit = glm_run.glm, glm_run.stock, screen.digit
ocr, shuffle = digit.ocr, digit.shuffle
OUT = screen.ROOT / "cpu_screenqa_numeric_shared_glm_preflight_20261203_v2"
HANDOFF_SHA = "221eb0a61df84166ce2e690bd8fbfc3e7bf5242fa4daa063f1f395374c52e1fe"
BLIND_SHA = "7e8b8d7b271aea1ea12ec9f8c324896dbda59a2ddca154ad38409d8c78236b4c"
ARMS, ORDERS = screen.ARMS, screen.ORDERS
LOW, REAL, SHAM = ARMS
PATCH, MERGE, K = 14, 28, 100
ROWS = (288, 56, 56)
VISUAL = ("grid_thw", "visual_k", "packed_vision_rows", "image_slots", "rgb_sha256",
          "context_bf16_sha256", "roi_bf16_sha256", "view_bf16_sha256")


def canvas_size(qwen_wh, visual_k):
    native = tuple(side * 7 // 8 for side in qwen_wh)
    if any(side % 32 for side in qwen_wh) or any(side % MERGE for side in native) or prod(native) // MERGE**2 != visual_k:
        raise ValueError("The registered source shape cannot realize the same native visual budget")
    return native


def crop_values(raw, context, transform, old, target, other, renderer, reader):
    source_box = old["source_box"]
    native_wh = canvas_size(old["canvas_wh"], 14)
    fit = renderer.fitted_size(source_box[2] - source_box[0], source_box[3] - source_box[1], native_wh)
    raw_value_box = target["source_xyxy"]
    printed = target["printed_number"]
    donor, base, origin, context_roi = glm_run.native.connected.band.band_crop(
        raw, context, transform, source_box, native_wh, fit, renderer)
    inner = (*origin, origin[0] + fit[0], origin[1] + fit[1])
    projected = digit.native.project_box(raw_value_box, source_box, fit, origin)
    guard = digit.native.integer_box(projected, margin=4)
    receipt = {"source_box_xyxy": source_box, "same_raw_geometry_as_qwen3": True, "raster_wh": native_wh,
               "context_projected_source_box_xyxy": context_roi, "raster_fitted_wh": fit, "raster_origin_xy": origin,
               "raw_value_box_xyxy": raw_value_box, "printed_number": printed, "guard_xyxy": guard}
    containment = tuple(digit.native.clip_box(guard, inner)) == tuple(guard)
    original = (intersection_area(source_box, raw_value_box) == (raw_value_box[2] - raw_value_box[0])
                * (raw_value_box[3] - raw_value_box[1]) and not intersection_area(source_box, other["source_xyxy"]))
    if not containment or not original or min(projected[2] - projected[0], projected[3] - projected[1]) < digit.native.MIN_SIDE:
        return None, receipt | {"eligible": False, "reason": "same_roi_has_no_clean_native14_digit_guard"}
    tight = ocr.tight_box(projected, inner)
    x0, y0, x1, y1 = guard
    real = base.copy()
    real.paste(donor.crop(guard), (x0, y0))
    sham, dose = shuffle.matched_shuffle(base, real, guard, patch=PATCH)
    views = {LOW: base, REAL: real, SHAM: sham}
    initial, true, control = (np.asarray(img, dtype=np.int16) for img in views.values())
    true_delta, sham_delta = true - initial, control - initial
    outside = np.ones(initial.shape[:2], dtype=bool)
    outside[y0:y1, x0:x1] = False
    per_patch = all(np.array_equal(vector_multiset(true_delta[y:y + PATCH, x:x + PATCH].reshape(-1, 3)),
                                   vector_multiset(sham_delta[y:y + PATCH, x:x + PATCH].reshape(-1, 3)))
                    for y, x in product(range(0, base.height, PATCH), range(0, base.width, PATCH)))
    if (np.any(true_delta[outside]) or np.any(sham_delta[outside]) or not per_patch
            or not np.array_equal(np.asarray(real.crop(guard)), np.asarray(donor.crop(guard)))):
        raise ValueError("The native 14px signed-RGB control or its fixed source support failed")
    reads = {arm: ocr.witness.transcribe(*reader, image.crop(tight)) for arm, image in views.items()}
    low_fit, low_offset = (transform[key] for key in ("context_fitted_wh", "context_origin_xy"))
    ctx_box = [value * low_fit[i % 2] / raw.size[i % 2] + low_offset[i % 2] for i, value in enumerate(raw_value_box)]
    ctx_tight = ocr.tight_box(ctx_box, (*low_offset, low_offset[0] + low_fit[0], low_offset[1] + low_fit[1]))
    ctx_reading = ocr.witness.transcribe(*reader, context.crop(ctx_tight))
    gates = {"true_ocr_exact_confident": ocr.trusted(printed, reads[REAL]), "sham_ocr_inexact": not ocr.exact(printed, reads[SHAM]),
             "signed_dose_moved_at_least_75_percent": dose["moved_energy_fraction"] >= .75, "nonzero_optical_edit": bool(np.any(true_delta))}
    result = {**receipt, **dose, "tight_digit_xyxy": tight, "ocr": reads, "context_tight_digit_xyxy": ctx_tight,
              "context_ocr": ctx_reading, "context_exact": ocr.exact(printed, ctx_reading), "low_exact": ocr.exact(printed, reads[LOW]),
              "all_non_support_rgb_exact": True, "exact_signed_rgb_multiset_every_native_patch": True, "gates": gates,
              "eligible": all(gates.values())}
    return views, result


def pack_batch(item, arm, runtime):
    processor, config, torch, cls = runtime
    views = item["arms"][arm]
    content = [{"type": "image"} for _ in views] + [{"type": "text", "text": item["prompt"]}]
    prompt = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    batch = processor(images=[read_rgb(view) for view in views], text=prompt, return_tensors="pt")
    grid = batch.image_grid_thw.tolist()
    actual = int((batch.input_ids == config.image_token_id).sum())
    if (grid != [view["grid"] for view in views] or tuple(map(prod, grid)) != ROWS or actual != K
            or list(batch.pixel_values.shape) != [4 * K, 1176]):
        raise ValueError("The GLM three-image stock route changed the registered 72+14+14 token budget")
    positions, delta = cls.get_rope_index(SimpleNamespace(config=config), input_ids=batch.input_ids,
                                          image_grid_thw=batch.image_grid_thw, attention_mask=batch.attention_mask)
    proof = {"grid_thw": grid, "visual_k": actual, "packed_vision_rows": 4 * K, "image_slots": 3,
             "rgb_sha256": [view["rgb_sha256"] for view in views], "rendered_prompt_sha256": sha256(prompt.encode()).hexdigest(),
             **stock.tensor_identities(batch, positions, delta, torch)}
    return batch, proof


def realize_parent(case, context, fields, runtime):
    torch = runtime[2]
    questions = case["original_questions"]
    records, receipts, arrays_by_case = [], [], {}
    for selected, (order, perm) in product(range(2), ORDERS.items()):
        guard, local = fields[selected]
        slot = perm.index(selected)
        arms = {arm: [context, *(fields[i][1][arm if i == selected else LOW] for i in perm)] for arm in ARMS}
        width, height = local[LOW]["wh"]
        local_rows = digit.block_rows(height // PATCH, width // PATCH, PATCH, 2)
        allow = {ROWS[0] + slot * ROWS[1] + i for i, (_, _, box) in enumerate(local_rows) if digit.intersects(box, guard)}
        fixed = sorted(set(range(4 * K)) - allow)
        statements = [f"{screen.rules.FIXTURE_PROMPT}\n{q['question']}\nAnswer the question using a single word or phrase."
                      for q in questions] + [screen.PROMPT]
        expected = None
        for idx, prompt in enumerate(statements):
            own = questions[idx] if idx < 2 else None
            suffix = f"qa:{idx}" if own else "ordinal"
            uid = f"{case['parent']}/digit/{selected}/{order}/glm/{suffix}"
            item = {key: case[key] for key in ("parent", "blind_parent_id", "optical_stratum",
                                             "possible_country_code_prior_knowledge_sensitivity")}
            item.update(id=uid, prompt=prompt, image_order=order, height_band=case["optical_stratum"], kind=suffix.split(":")[0],
                        selected_original_id=questions[selected]["id"], selected_physical_crop_slot=slot + 1,
                        armed_field_order=[questions[i]["id"] for i in perm], arms=arms)
            if own:
                rival = questions[1 - idx]
                item.update(original_id=own["id"], question=own["question"], answers=own["answers"],
                            printed_number=own["printed_number"], other_printed=rival["printed_number"],
                            role="own" if selected == idx else "rival")
                if (glm.canonical(own["printed_number"]) not in {glm.canonical(x) for x in item["answers"]}
                        or glm.canonical(rival["printed_number"]) in {glm.canonical(x) for x in item["answers"]}):
                    raise ValueError("Original QA answer aliases do not identify the two literal registered values")
            else:
                item["ordered_printed_values"] = [questions[i]["printed_number"] for i in perm]
            mats, packs = {}, {}
            for arm in ARMS:
                batch, proof = pack_batch(item, arm, runtime)
                mats[arm] = batch.pixel_values.bfloat16()
                proof["view_bf16_sha256"] = [glm.tensor_digest(chunk, torch) for chunk in mats[arm].split(ROWS)]
                packs[arm] = proof
            if (not allow or any(not torch.equal(mats[arm][fixed], mats[LOW][fixed]) or torch.equal(mats[arm], mats[LOW]) for arm in ARMS[1:])
                    or any(packs[arm][key] != packs[LOW][key] for arm in ARMS for key in glm_run.native.FIXED)):
                raise ValueError("GLM native input moved protected BF16 evidence or fixed position grids")
            identity = {arm: {key: packs[arm][key] for key in VISUAL} for arm in ARMS}
            if expected is None:
                expected = identity
            if expected != identity:
                raise ValueError("Both author questions and field-free ordinal must share the full GLM visual route")
            records.append(item)
            receipts.append({"id": uid, "arms": packs, "fixed_other_number_view_and_outside_guard_bf16": True,
                             "selected_guard_rows": sorted(allow), "seed": stock.frozen_seed(case["parent"])})
        arrays_by_case[selected, order] = expected
    for selected in range(2):
        a, b = (arrays_by_case[selected, order] for order in ORDERS)
        for arm in ARMS:
            for key in ("grid_thw", "rgb_sha256", "view_bf16_sha256"):
                v = a[arm][key]
                if b[arm][key] != [v[0], v[2], v[1]]:
                    raise ValueError("The two crop orders must exchange only their visual chunks")
    return records, receipts


def run(out):
    if verify_freeze(screen.HANDOFF) != HANDOFF_SHA or verify_freeze(screen.BLIND) != BLIND_SHA:
        raise ValueError("Expected the exact same six frozen, outcome-blind ScreenQA pages")
    handoff = read(screen.HANDOFF / "shared_exact_inputs.json")
    allowed, optical = screen.count_sources(screen.BLIND, handoff, handoff["items"])
    orig = {row["parent"]: row for row in read(optical / "report.json")["candidate_attempts"]}
    candidates = [row for row in handoff["items"] if row["parent"] in allowed]
    if (len(candidates) != 6 or handoff["outcomes_consulted"] or handoff["vlm_requests"]
            or sum(row["blind_parent_id"] == screen.COUNTRY_CODE_SENSITIVITY for row in candidates) != 1):
        raise ValueError("Do not drop any of the six optics denominator or the country-code sensitivity")
    out.mkdir(exist_ok=False)
    images = out / "images"
    images.mkdir()
    engine = digit.native.frozen_renderer()
    engine_path, dependencies = ocr.model_files()
    reader = ocr.recognizer(engine_path)
    runtime = stock.make_processor(stock.MODEL)
    runtime[2].set_num_threads(2)
    report, cases, proofs = [], [], []
    for rank, case in enumerate(candidates, 1):
        raw = read_rgb(case["raw"])
        original = orig[case["parent"]]
        context_qwen = case["shared_question_input_assignments"][0]["arms"][LOW][0]
        context_wh = canvas_size(context_qwen["wh"], 72)
        fit = engine.fitted_size(*raw.size, context_wh)
        context, offset = engine.canvas(raw, context_wh, fit)
        transform = {"context_fitted_wh": fit, "context_origin_xy": offset}
        questions = case["original_questions"]
        layout = original["receiver_layout"]
        if intersection_area(layout[0]["source_box"], layout[1]["source_box"]):
            raise ValueError("The two frozen original physical crop rectangles overlap")
        prepared = [crop_values(raw, context, transform, layout[i], questions[i], questions[1 - i], engine, reader)
                    for i in range(2)]
        status = all(proof["eligible"] for _, proof in prepared)
        new_readable = status and all(not proof["context_exact"] and not proof["low_exact"] for _, proof in prepared)
        stratum = ("both_newly_readable_on_glm" if new_readable else "existing_readability_sensitivity_on_glm"
                   if status else "failed_glm_native_optics")
        sensitive = case["blind_parent_id"] == screen.COUNTRY_CODE_SENSITIVITY
        optical_result = {"parent": case["parent"], "blind_parent_id": case["blind_parent_id"],
                          "qwen_pre_model_optical_stratum": case["optical_stratum"], "glm_optical_stratum": stratum,
                          "possible_country_code_prior_knowledge_sensitivity": sensitive, "optically_qualified": status,
                          "fields": [proof for _, proof in prepared]}
        report.append(optical_result)
        print(f"ScreenQA GLM native optics {rank}/6 {case['blind_parent_id']} {stratum}", flush=True)
        if not status:
            continue
        folder = images / case["blind_parent_id"]
        folder.mkdir()
        ctx = digit.native.view_spec(context, "whole_context", folder / "context.png", PATCH)
        fields = [(proof["guard_xyxy"], {arm: digit.native.view_spec(image, f"local_{idx}", folder / f"{idx}_{arm}.png", PATCH)
                                       for arm, image in armset.items()}) for idx, (armset, proof) in enumerate(prepared)]
        records, packets = realize_parent({**case, "optical_stratum": stratum,
                                           "possible_country_code_prior_knowledge_sensitivity": sensitive}, ctx, fields, runtime)
        cases.extend(records)
        proofs.extend(packets)
    if runtime[2].cuda.is_initialized():
        raise ValueError("GLM native feasibility unexpectedly initialized CUDA")
    manifest, proc, census = (out / f for f in ("manifest.json", "processor.json", "report.json"))
    counts = Counter(item["kind"] for item in cases)
    save(manifest, {"items": cases, "fixed_k": [72, 14, 14], "source_freeze_sha256": HANDOFF_SHA,
                    "blind_freeze_sha256": BLIND_SHA, "model_outcomes_read": False, "training": False})
    versions = glm.author_config(runtime)
    save(proc, {"cases": proofs, "runtime": versions, "manifest_sha256": sha(manifest),
                "cpu_packs": 3 * len(proofs), "gpu_requests": 0, "weights_loaded": False})
    save(census, {"registered_parent_count": 6, "qualified_parent_count": sum(row["optically_qualified"] for row in report),
                  "strict_new_readability_glm_only": sum(row["glm_optical_stratum"] == "both_newly_readable_on_glm" for row in report),
                  "k": [72, 14, 14], "optical_parents": report, "stock_cpu_packs_by_prompt": {key: 3 * count for key, count in counts.items()},
                  "same_source_crop_as_qwen": True, "sham_uses_new_native_14px_per_patch_signed_dose": True,
                  "model_outcomes_read": False, "gpu_requests": 0})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    checked_config, checked_weights = glm.receipt.verify_checkpoint_receipt()
    pins = {row["path"]: row for row in (*checked_config, *checked_weights)}
    paths = (manifest, proc, census, snapshot, *dependencies, screen.HANDOFF / "freeze.json", screen.BLIND / "freeze.json",
             optical / "freeze.json", optical / "report.json", screen.HANDOFF / "shared_exact_inputs.json",
             screen.BLIND / "merged_review.json", Path(screen.__file__), Path(glm_run.native.__file__),
             *(Path(path) for path in versions["native_code"]),
             *(Path(row["raw"]["path"]) for row in candidates), *images.rglob("*.png"))
    pins.update({str(path): pin(path) for path in paths})
    save(out / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print("ScreenQA GLM native 14px feasibility", sum(row["optically_qualified"] for row in report),
          3 * len(proofs), verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out.resolve())
