"""Measure a fixed, descriptive DUDE Cardinals page at its inherited native 79-token grid."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from PIL import Image

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_val_nonfinancial_numeric as source
from scripts.rres_roi_readout.stroke_filter_prepare import rgb_sha


ROOT, STOCK, NUMERIC = source.ROOT, source.stock, source.numeric
PREREG = ROOT / "cpu_dude_cardinals79_sensitivity_prereg_20261203"
OPTICS = ROOT / "cpu_dude_cardinals79_sensitivity_optics_20261203"
PROCESSOR = ROOT / "cpu_dude_cardinals79_sensitivity_stock_qwen3_20261203"
SOURCE_SHA = "40a0e17e6d9b7e0dc634c0653f66896dd96ab0cb0c7e8457a19ff55ca0b04009"
PDF_SHA = "57ab1c705258b3462524f36d643c46cac9c05eac79ec558062ea58b1acfe0114"
DOC = "e0363d019a4345e13eac19811f80ed13"
FIXED_BUDGET = (63, 8, 8)
CONTEXT_HW = (9, 7)
ARMS = NUMERIC.ARMS


def register():
    if (verify_freeze(source.OUT), verify_freeze(source.LARGE)) != (SOURCE_SHA, PDF_SHA):
        raise ValueError("The earlier fixed 86-token exclusion or publisher exact PDF changed")
    audit = read(source.OUT / "report.json")
    case, = [row for row in audit["rows"] if row["docId"] == DOC]
    if case["status"] != "different_native_whole_page_grid_budget" or case["actual_geometry"]["context_grid_hw"] != list(CONTEXT_HW):
        raise ValueError("Use exactly the original page and the previously inherited native grid")
    raster = Path(case["source_raster"]["path"])
    encoded = raster.read_bytes()
    with Image.open(raster) as open_raster:
        image = open_raster.convert("RGB")
    if sha(raster) != case["source_raster"]["sha256"] or visual_identity(encoded) != case["identity"]:
        raise ValueError("The previously hash-verified original raster changed")
    pdf = Path(case["final_pdf_acquisition"]["source_file"])
    if sha(pdf) != case["final_pdf_acquisition"]["pdf_sha256"]:
        raise ValueError("The prior source page PDF changed")
    STOCK.fitz.TOOLS.set_small_glyph_heights(True)
    with STOCK.fitz.open(pdf) as handle:
        words = STOCK.pdf_words(handle[0], image.size)
    fields = [target["field"] for target in case["registered_raw_fields"]]
    renderer = STOCK.baseline.native.frozen_renderer()
    layouts = STOCK.baseline.page_pair(fields, words, image.size, renderer, Counter())
    if not layouts or any(tuple(f["layout"]["canvas_wh"]) != (128, 64) for f in layouts):
        raise ValueError("The two previously source-audited clean original crop geometries did not replay")
    PREREG.mkdir(exist_ok=False)
    path = PREREG / "protocol_and_roster.json"
    save(path, {"scope": "One source-screened, VLM-unasked Cardinals page. Descriptive native sensitivity after the 0/4 formal fixed 86K result.",
                "earlier_strict_86k_feasibility_retained": {"eligible": 0, "registered": 4},
                "eligibility_selected_after_source_and_geometry": True, "prior_79k_ocr_outcomes": False, "vlm_requests": 0,
                "parent": case["parent"], "pdf": case["final_pdf_acquisition"], "source_raster": {**case["source_raster"], "rgb_sha256": rgb_sha(image)},
                "source_decoded_identity": case["identity"], "source_publisher_role": "Published Europe and Italy electoral-cardinal counts.",
                "grid_hw": CONTEXT_HW, "fixed_visual_k": FIXED_BUDGET, "source_fields_with_frozen_receivers": layouts,
                "source_word_inventory": words, "old_native_geometry": case["actual_geometry"],
                "exact_roles": "Two original unchanged questions. For each, use only the existing separately anchored native word box; no numeric or label outlines are shown in any model input.",
                "independent_cpu_checks": "Exact PP-OCR original raw number, 63-token low whole-page at known box, unedited 8-token crop, true "
                                         "original digit guard only, and signed-RGB same-support shuffled guard. Reuse original geom and freeze both orders.",
                "physical_gates": "Same RGB outside the guard and same native patch dose, at least 75% moved energy, original and true exact trusted while sham wrong/empty. "
                                  "Report whether both numbers are absent at whole and local low. Record a passing optical page as descriptive, pending independent source review.",
                "blind": "Original full unedited 200-DPI page, original question, and number marked in orange. Reviewer separately inspects field relationship, uniqueness, and correctness of markers. No answer aliases, modified rasters, or optical endpoints supplied."})
    result = source.freeze(PREREG, path, {source.OUT / "freeze.json", source.LARGE / "freeze.json", raster, pdf,
                                          STOCK.baseline.native.RENDERER, Path(STOCK.baseline.__file__), Path(STOCK.__file__)})
    print("DUDE Cardinals descriptive 79K prereg", result, flush=True)


def optics():
    protocol_pin = verify_freeze(PREREG)
    protocol = read(PREREG / "protocol_and_roster.json")
    source_raster = protocol["source_raster"]
    from scripts.rres_roi_readout.stroke_filter_prepare import read_rgb

    image = read_rgb(source_raster)
    fields = protocol["source_fields_with_frozen_receivers"]
    words = protocol["source_word_inventory"]
    raw_payload = Path(source_raster["path"]).read_bytes()
    original_image = visual_identity(raw_payload)
    if original_image != protocol["source_decoded_identity"]:
        raise ValueError("Original raster does not match the pre-output identity")
    model, dependencies = STOCK.baseline.ocr.model_files()
    reader = STOCK.baseline.ocr.recognizer(model)
    renderer = STOCK.baseline.native.frozen_renderer()
    h, w = protocol["grid_hw"]
    whole_dims = w * 32, h * 32
    fit = renderer.fitted_size(*image.size, whole_dims)
    whole, shift = renderer.canvas(image, whole_dims, fit)
    proofs, raster_sets, raw_ocr = [], [], []
    for field in fields:
        box = STOCK.baseline.native.box_from_xywh(field["value"]["bbox"])
        printed = field["value"]["text"]
        tight_box = NUMERIC.OCR.tight_box(box, (0, 0, *image.size))
        reading = NUMERIC.OCR.witness.transcribe(*reader, image.crop(tight_box))
        raw_ocr.append({"original_id": field["id"], "printed": printed, "source_tight_xyxy": tight_box,
                        "human_answer_box_xyxy": field["official_answer_box"], "source_ocr": reading,
                        "exact_confident": NUMERIC.OCR.trusted(printed, reading)})
        rasters, receipt = NUMERIC.measure_receiver(image, whole, fit, shift, field["layout"],
                  {"printed": printed, "source_digit_xyxy": box}, reader, renderer)
        proofs.append(receipt)
        raster_sets.append(rasters)
    exact_gate = all(raw["exact_confident"] and proof["true_exact_confident"] and not proof["sham_exact"] and proof["moved_energy_fraction"] >= .75
                     for raw, proof in zip(raw_ocr, proofs, strict=True))
    strict = exact_gate and all(not proof["whole_exact"] and not proof["low_exact"] for proof in proofs)
    OPTICS.mkdir(exist_ok=False)
    (OPTICS / "raw").mkdir()
    images = OPTICS / "images"
    images.mkdir()
    native = NUMERIC.DIGIT.native
    base = native.view_spec(whole, "whole_context", images / "context.png", 16)
    views = [{arm: native.view_spec(raster, f"local_{i}", images / f"{i}_{arm}.png", 16) for arm, raster in bag.items()}
             for i, bag in enumerate(raster_sets)]
    assignments = []
    for selected in range(2):
        for name, order in NUMERIC.DIGIT.ORDERS.items():
            start = (63 + 8 * order.index(selected)) * 4
            assignments.append({"selected_index": selected, "order": name, "original_order": list(order),
                                "allowed_input_patch_rows": [start + row for row in proofs[selected]["allowed_local_patch_rows"]],
                                "arms": {arm: [base, *(views[j][arm if selected == j else ARMS[0]] for j in order)] for arm in ARMS}})
    items, pairs, packets = STOCK.baseline.materialize(OPTICS, [(protocol["parent"], DOC, protocol["pdf"]["source_file"], original_image,
                                                  raw_payload, words, fields, protocol["old_native_geometry"], protocol["pdf"])])
    save(OPTICS / "review/pair_index.json", {"pairs": pairs})
    save(OPTICS / "review/method.json", {"instructions": STOCK.baseline.BLIND_METHOD +
         " Read each unchanged question and find the corresponding place name and numeral on the original full infographic. "
         "Check for alternate geographic matches, arithmetic or another printed occurrence of either answer numeral.", "source_split": "DUDE VAL"})
    save(OPTICS / "manifest.json", {"assignment_visual_k": FIXED_BUDGET, "parent": protocol["parent"], "items": items, "pairs": pairs,
                                    "optically_eligible_cpu_packs": exact_gate, "blind_review_pending": True, "shared_exact_inputs": assignments, "vlm_requests": 0})
    path = OPTICS / "report.json"
    save(path, {"preregistered_sha256": protocol_pin, "source_raster": source_raster, "native_visual_k": FIXED_BUDGET,
                "recognized_original_source_digit_probes": raw_ocr, "OCR_and_dose_by_field": proofs,
                "full_context_fit_wh": fit, "full_context_origin_xy": shift, "optical_gates_both": exact_gate,
                "strict_both_new_readability": strict, "blind_packets": packets, "vlm_requests": 0})
    result = source.freeze(OPTICS, path, {PREREG / "freeze.json", Path(NUMERIC.__file__), Path(NUMERIC.DIGIT.__file__), *dependencies})
    print("DUDE Cardinals descriptive 79K optics", exact_gate, strict, result, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--register", action="store_true")
    modes.add_argument("--optics", action="store_true")
    if parser.parse_args().register:
        register()
    else:
        optics()
