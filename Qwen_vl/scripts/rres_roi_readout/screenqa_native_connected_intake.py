"""Freeze native connected field-label controls on original nonfinancial ScreenQA questions."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path
import re
from shutil import copy2

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_numeric_source_intake as source
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as present
from scripts.rres_roi_readout.stroke_filter_prepare import intersection_area, pin, read_rgb


SOURCE_SHA = "963e1e5eb281bfee718f4762b3513cf2d00920369cec66af5d4b9d5f68333115"
OUT = source.connected.ROOT / "cpu_screenqa_native_connected_intake_20261203"
CONNECTED = source.connected
GLOBAL_K = 72
LOCAL_K = CONNECTED.K
ROLES = {
    5324: (("Alabama", (175, 244, 335, 282)), ("Alaska", (175, 358, 301, 398))),
    12442: (("Precipitation:", (33, 1255, 316, 1300)), ("Humidity:", (568, 1184, 776, 1232))),
    2978: (("Download", (68, 1196, 215, 1226)), ("CameraWithStickers", (598, 1196, 889, 1226))),
    5362: (("All music", (120, 428, 276, 466)), ("Folder", (145, 718, 253, 756))),
}
UNREGISTERED = {
    4062: "One question refers to 'this' without uniquely naming its local printed role.",
    6340: "Role text is split across the decorative card title and nearby additional counters. No independent complete lexical boxes were selected in the bounded pilot.",
    2235: "The two printed counts are associated with icons rather than distinct printed word labels.",
}


def xywh(box):
    x0, y0, x1, y1 = box
    return x0, y0, x1 - x0, y1 - y0


def human_targets(page):
    fields, guards = [], {}
    for i, item in enumerate(page["original_pairs"]):
        uid = f"{page['parent']}/number/{i}"
        text, native = item["registered_text"], item["registered_bbox_xyxy"]
        value = {"id": uid, "text": text, "bbox": xywh(native)}
        fields.append({"id": f"{page['parent']}/original/{i}", "question": item["question"], "answers": item["official_aliases"],
                       "value": value, "human_ground_truth": item["human_ground_truth"], "blind_id": ""})
        guards[uid] = {"text": text, "source_xyxy": native, "word_id": uid}
    for word in page["independent_confident_words"]:
        if not (digits := re.findall(r"[0-9]+(?:[,.][0-9]+)*%?", word["text"])):
            continue
        bound = CONNECTED.integral(word["bbox"])
        # A detector span can include a suffix such as the 'songs' next to a human tight numeral.
        # Merge such duplicate support only when it contains exactly the one registered numeral.
        duplicated = len(digits) == 1 and any(digits[0] == known["text"] and intersection_area(bound, known["source_xyxy"])
                                              for known in guards.values())
        if not duplicated:
            uid = "detector-" + word["id"]
            guards[uid] = {"word_id": uid, "text": word["text"], "source_xyxy": bound}
    return fields, guards


def run(out):
    if verify_freeze(source.OUT) != SOURCE_SHA:
        raise ValueError("Original screenshot/annotation identity changed")
    renderer = CONNECTED.connected.frozen_renderer()
    model, model_pins = CONNECTED.connected.ocr.model_files()
    reader = CONNECTED.connected.ocr.recognizer(model)
    from qwen_vl_utils import smart_resize

    originals = read(source.OUT / "report.json")
    out.mkdir(exist_ok=False)
    for leaf in ("raw", "images"):
        (out / leaf).mkdir()
    audit, chosen, packets = [], [], []
    counts = Counter(scoped_original_pages=len(originals["pages"]))
    for page in originals["pages"]:
        sid, parent = page["source_screen_id"], page["parent"]
        proof = {"parent": parent, "source_screen_id": sid}
        audit.append(proof)
        if "fetch_failure" in page or page["explicit_historical_match"] or page["pilot_near_match"]:
            proof["excluded_reason"] = "unavailable_or_prior_image_identity"
            continue
        if not all(item["source_numeric_exact"] for item in page["original_pairs"]):
            proof["excluded_reason"] = "one_official_human_answer_region_fails_independent_source_ocr"
            continue
        counts["both_source_number_boxes_exact"] += 1
        if sid not in ROLES:
            proof["excluded_reason"] = UNREGISTERED[sid]
            continue
        counts["both_source_role_boxes_registered"] += 1
        fields, guards = human_targets(page)
        image = read_rgb(page["source_file"])
        geometry = present.train.dataset.geometry(image.size, fields[0]["value"]["bbox"], smart_resize, renderer)
        rows, cols = geometry["context_grid_hw"] if geometry else (0, 0)
        if rows * cols != GLOBAL_K:
            proof["excluded_reason"] = "different_fixed_native_context_budget"
            continue
        context_wh = (cols * 32, rows * 32)
        fit = renderer.fitted_size(*image.size, context_wh)
        context, origins = renderer.canvas(image, context_wh, fit)
        projection = {"context_fitted_wh": fit, "context_origin_xy": origins}
        optical = []
        for item, (text, box) in zip(fields, ROLES[sid], strict=True):
            lexical = {"text": text, "source_xyxy": box, "source": "manually registered exact printed label before model outcomes"}
            actual = CONNECTED.connected.ocr.witness.transcribe(*reader, image.crop(box))
            field = {"id": item["id"], "question": item["question"], "value_annotation_id": item["value"]["id"],
                     "alignment": "visibly adjacent source UI role", "lexical_lines": [lexical]}
            report, candidate = CONNECTED.attempt(projection, item, field, guards, image, context, renderer, reader)
            report["independent_src_role_ocr"] = actual
            optical.append((report, candidate))
        proof["optical"] = [trial for trial, _ in optical]
        counts["individually_qualified_fields"] += sum(option is not None for _, option in optical)
        if any(option is None for _, option in optical):
            proof["excluded_reason"] = "one_connected_label_numeric_optical_or_same_support_control_gate_failed"
            continue
        counts["dual_fields_optical"] += 1
        if any(result["other_printed_digits"] for _, (result, _) in optical):
            proof["excluded_reason"] = "other_detected_printed_number_inside_connected_crop"
            continue
        counts["dual_fields_clean"] += 1
        panel = []
        for i, (item, (_, (proof_field, rasters))) in enumerate(zip(fields, optical, strict=True)):
            item["layout"] = {"source_box": proof_field["source_box_xyxy"]}
            specs = {arm: CONNECTED.connected.native.view_spec(raster, "connected_field",
                          out / "images" / f"{sid}_{i}_{arm}.png", 16) for arm, raster in rasters.items()}
            panel.append({"original_id": item["id"], "arms": specs, "label_support_xyxy": proof_field["label_support_xyxy"],
                          "numeric_keep_xyxy": proof_field["digit_support_xyxy"]})
        context_spec = CONNECTED.connected.native.view_spec(context, "whole_context", out / "images" / f"{sid}_context.png", 16)
        packets.append({"parent": parent, "context": context_spec, "fields": panel, "no_extra_registered_printed_numbers": True})
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        png = buffer.getvalue()
        provenance = {"source_jpeg": page["source_file"], "mirror_receipts": page["raw_screenshot_receipts"],
                      "native_png_decoded_rgb_is_source_jpeg": True}
        chosen.append((parent, f"RICO/{sid}", page["source_file"]["path"], visual_identity(png), png,
                       page["independent_confident_words"], fields, geometry, provenance))
    items, pairs, blind_batches = present.materialize(out, chosen)
    for field in items:
        field["source_rico_image_provenance"] = field.pop("source_pdf_proof")
        field.pop("source_pdf_archive_member")
    save(out / "review/pair_index.json", {"pairs": pairs})
    save(out / "review/method.json", {"instructions": present.BLIND_METHOD +
          " Verify that both marked counts belong to distinctly printed labels, and that neither local crop contains a third printed number."})
    save(out / "manifest.json", {"items": items, "pairs": pairs, "review_packets": blind_batches, "vlm_requests": 0})
    save(out / "views.json", {"items": packets, "strict_parents": len(packets), "prior_context_visual_k": GLOBAL_K,
                              "local_visual_k": [LOCAL_K, LOCAL_K], "expected_total_visual_k": GLOBAL_K + 2*LOCAL_K, "vlm_requests": 0})
    save(out / "report.json", {"counts": counts, "screens": audit, "source_freeze_sha256": SOURCE_SHA,
                               "strictness": "Dual exact number and true-label OCR, low/sham unreadable for role, exact native signed dose; no extra numeric annotation or detected digit within crops. Blind inspection pending.",
                               "fixed_native_global_k": GLOBAL_K, "fixed_native_local_k": [LOCAL_K, LOCAL_K],
                               "authors": "Google ScreenQA human original questions and human tight numeric anchor regions; unchanged official short aliases.",
                               "scope": "Draw of nine natural RICO source screenshots, four with identified printed lexical roles. No VLM outcomes used.", "vlm_requests": 0})
    pins = {Path(copy2(__file__, out / Path(__file__).name)), source.OUT / "report.json", source.OUT / "freeze.json",
            Path(CONNECTED.__file__), Path(CONNECTED.connected.__file__), Path(present.__file__), CONNECTED.connected.RENDERER,
            *model_pins, *[path for path in out.rglob("*") if path.is_file()]}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    print("Native ScreenQA connected", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    run(cli.parse_args().out.resolve())
