"""Freeze a field-readability hypothesis and independently transcribe actual factorial pixels."""

from argparse import ArgumentParser
from collections import Counter
from math import ceil, floor, isfinite
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from PIL import __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import recognizer
from scripts.rres_roi_readout.source_lowfail_ocr_forecast import bound, model_files
from scripts.rres_roi_readout.stroke_filter_prepare import read_rgb


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
PROTOCOL_DIR = ROOT / "cpu_infovqa_field_ocr_stratum_definition_20261202"
LOW, FULL = "context_lowcrop", "context_sourcecrop"
MEAN, MIN = witness.MEAN_MIN, witness.CHARACTER_MIN
PROTOCOL = {
    "assay": "Tight known-box English PP-OCRv4 on the exact low and source receiver rasters.",
    "transcriber_inputs": "Only RGB crop pixels, no prompt, no target text, and no VLM output.",
    "evaluation_target": "The original chart word-box transcription; never a VQA answer alias.",
    "normalization": "NFKC, casefold, collapse whitespace, preserve punctuation.",
    "integer_footprint": "Floor left/top, ceil right/bottom, clipped to registered real image content. No word margin.",
    "both_sources_number": "Exact printed number with mean and minimum CTC gates in both actual low and full source.",
    "source_only_label": "Exact printed label with both CTC gates in full source and wrong or empty text in actual low. "
                         "A correct low reading with low confidence does not count as source-only.",
    "primary_stratum": "Both sources number and source-only label, evaluated per asked field in its own frozen local view.",
    "secondary_stratum": "Same rules without confidence thresholds, kept as a predeclared sensitivity only.",
    "rival": "Given a paired question, transcribe the rival's known printed number in the same local view only if "
             "its existing registered box is present. Also transcribe its actual low whole-context projection.",
    "hypothesis": "Relative to other rows, label-only restoration more often flips observed printed rivals to exact "
                  "asked-field values in the primary stratum. Compare counts by independent chart parent.",
    "mean_ctc_min": MEAN,
    "minimum_ctc_min": MIN,
    "threshold_origin": "Prior frozen English PP-OCRv4 decoder, no tuning on this outcome.",
    "scope": "Known-position OCR probe and fixed stratification, separate from enrollment and VLM inputs.",
}


def freeze_protocol(output):
    _, sources = model_files()
    with TemporaryDirectory(dir=output.parent, prefix=".field-ocr-definition-") as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        save(stage / "protocol.json", PROTOCOL)
        copy2(__file__, stage / Path(__file__).name)
        return bound(stage, output, sources)


def tight_box(box, content):
    if len(box) != 4 or not all(isfinite(x) for x in box):
        raise ValueError("Malformed word bounding box")
    x0, y0, x1, y1 = box
    left, top, right, bottom = content
    # Registered OCR may touch the physical raster edge; never include letterbox.
    result = (max(left, floor(x0)), max(top, floor(y0)), min(right, ceil(x1)), min(bottom, ceil(y1)))
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError("Tight word footprint is outside the real evidence")
    return result


def chart_box(word, row, layout):
    fw, fh = layout["context_fit_wh"]
    cw, ch = layout["context_wh"]
    sw, sh = row["source_wh"]
    ox, oy = (cw - fw) // 2, (ch - fh) // 2
    x, y, width, height = word["bbox"]
    projected = (ox + x * fw / sw, oy + y * fh / sh, ox + (x + width) * fw / sw, oy + (y + height) * fh / sh)
    return tight_box(projected, (ox, oy, ox + fw, oy + fh))


def exact(reference, reading):
    return witness.normalize(reference) == reading["normalized_text"]


def trusted(reference, reading):
    return (exact(reference, reading) and reading["mean_ctc_confidence"] is not None
            and reading["mean_ctc_confidence"] >= MEAN and reading["min_ctc_confidence"] >= MIN)


def classify(observations):
    number, label = observations["number"], observations["label"]
    if None in (number, label):
        return {"local_word_boxes_present": False, "primary_stratum": None, "ungated_stratum": None}
    digit = number["printed_text"]
    word = label["printed_text"]
    low_number, high_number = (number["local"][arm] for arm in (LOW, FULL))
    low_label, high_label = (label["local"][arm] for arm in (LOW, FULL))
    numeric_ok = all(trusted(digit, reading) for reading in (low_number, high_number))
    label_ok = trusted(word, high_label) and not exact(word, low_label)
    return {"local_word_boxes_present": True, "number_readable_both_exact_confident": numeric_ok,
            "label_only_source_exact_confident": label_ok, "primary_stratum": numeric_ok and label_ok,
            "ungated_stratum": all(exact(digit, reading) for reading in (low_number, high_number))
                               and exact(word, high_label) and not exact(word, low_label)}


def read_case(case, raw, rows, images, ocr, memo):
    layout = case["layout"]
    context, local = images
    content = layout["content_xyxy"]

    def read_word(word, registered_case):
        box = layout["bboxes"].get(word["id"])
        context_box = chart_box(word, registered_case, layout)
        crop_box = tight_box(box, content) if box is not None else None

        def decode(image, sha256, area):
            key = sha256, area
            if key not in memo:
                memo[key] = witness.transcribe(*ocr, image.crop(area))
            return memo[key]

        local_readings = {arm: decode(image, item["rgb_sha256"], crop_box) for arm, (image, item) in local.items()
                          if crop_box is not None}
        context_reading = decode(context[0], context[1]["rgb_sha256"], context_box)
        printed = word["text"]
        return {"ocr_annotation_id": word["id"], "printed_text": printed,
                "local_tight_xyxy": crop_box, "local": local_readings,
                "full_context_low_tight_xyxy": context_box, "full_context_low": context_reading,
                "full_context_low_exact_confident": trusted(printed, context_reading),
                "local_low_exact_confident": trusted(printed, local_readings[LOW]) if local_readings else None}

    observations = {role: read_word(raw[key], raw) for role, key in (("number", "value"), ("label", "label"))}
    if not all(reading["local"] for reading in observations.values()):
        if case["own_local_scope"]:
            raise ValueError("The proper local view lost a registered label or numeric box")
        classification = classify(dict.fromkeys(observations))
    else:
        classification = classify(observations)
    others = []
    for other in case["other_printed"]:
        alternate = rows[other["id"]]
        if alternate["parent"] != raw["parent"] or alternate["source_wh"] != raw["source_wh"]:
            raise ValueError("The rival printed field does not belong to the same chart")
        others.append({"id": other["id"], "number": read_word(alternate["value"], alternate),
                       "label": read_word(alternate["label"], alternate)})
    return {"id": case["id"], "original_id": case["original_id"], "parent": case["parent"],
            "view_id": case["view_id"], "own_local_scope": case["own_local_scope"], "case_type": case["case_type"],
            **classification, "observations": observations, "rivals": others}


def measure(source, intake, protocol, output, phase):
    if (read(protocol / "protocol.json") != PROTOCOL
            or sha(__file__) != sha(protocol / Path(__file__).name)):
        raise ValueError("The fixed OCR implementation changed after defining the hypothesis")
    pins = {path: verify_freeze(path) for path in (source, intake, protocol)}
    raster_manifest, original_manifest = source / "manifest.json", intake / "manifest.json"
    raster, original = read(raster_manifest), read(original_manifest)
    if raster["training"] is not False or original["training"] is not False or original["model_outcomes_used"]:
        raise ValueError("Expected frozen rasters and independent original OCR annotations")
    if "lineage" in raster and raster["lineage"].get(str(intake)) != pins[intake]:
        raise ValueError("Factorial crop manifest is not bound to the supplied official word annotations")
    rows = {row["id"]: row for row in original["items"]}
    model, dependencies = model_files()
    files = {raster_manifest, original_manifest, protocol / "protocol.json", *dependencies,
             *(path / "freeze.json" for path in pins)}
    assets = {entry["path"]: entry["sha256"] for entry in read(source / "freeze.json")["files"]}
    ocr = recognizer(model)
    raster_cache, transcriptions = {}, {}
    results = []

    def image(view):
        return raster_cache[(source / view["path"]).resolve()], view

    for case in raster["items"]:
        row = rows[case["original_id"]]
        if row["parent"] != case["parent"] or row["value"]["text"] != case["printed_number"] or row["label"]["text"] != case["asked_label"]:
            raise ValueError("The original physical word identity changed")
        first, low = case["arms"][LOW]["views"]
        second, full = case["arms"][FULL]["views"]
        if first != second or low["wh"] != full["wh"] or low["grid"] != full["grid"] or first["wh"] != case["layout"]["context_wh"]:
            raise ValueError("Actual low/source receiver geometry differs")
        for view in (first, low, full):
            path = (source / view["path"]).resolve(strict=True)
            if assets.get(str(path)) != view["sha256"]:
                raise ValueError("OCR raster is missing from the factorial freeze")
            if path not in raster_cache:
                raster_cache[path] = read_rgb({**view, "path": str(path)})
                files.add(path)
        results.append(read_case(case, row, rows, (image(first), {LOW: image(low), FULL: image(full)}), ocr, transcriptions))
    own = [row for row in results if row["own_local_scope"]]
    summary = {"cases": len(results), "own_cases": len(own), "parents": len({row["parent"] for row in results}),
               "primary_cases": sum(row["primary_stratum"] for row in own),
               "primary_parents": len({row["parent"] for row in own if row["primary_stratum"]}),
               "ungated_cases": sum(row["ungated_stratum"] for row in own),
               "ungated_parents": len({row["parent"] for row in own if row["ungated_stratum"]}),
               "own_case_types": Counter(row["case_type"] for row in own),
               "joint_rival_low_exact_confident_cases": sum(any(
                   other["number"]["local_low_exact_confident"] for other in row["rivals"]) for row in own),
               "context_rival_low_exact_confident_cases": sum(any(
                   other["number"]["full_context_low_exact_confident"] for other in row["rivals"]) for row in own)}
    with TemporaryDirectory(dir=output.parent, prefix=".field-ocr-measurement-") as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        save(bundle / "predictions.json", {
            "phase": phase, "summary": summary, "source_freeze_sha256": pins[source],
            "intake_freeze_sha256": pins[intake], "protocol_freeze_sha256": pins[protocol],
            "onnx_sha256": sha(model), "pillow_version": pillow_version,
            "recognizer_providers": ocr[0].get_providers(), "recognizer_requests": len(transcriptions),
            "qa_outcomes_read": False, "qa_reference_answers_read_for_recognition": False,
            "qa_reference_answers_used_for_strata": False, "ocr_used_for_enrollment": False,
            "prompts_or_answer_strings_supplied_to_recognizer": False, "gpu_requests": 0, "rows": results,
        })
        return summary, bound(bundle, output, files)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    define = commands.add_parser("define")
    define.add_argument("--output", type=Path, default=PROTOCOL_DIR)
    predict = commands.add_parser("predict")
    for name in ("source", "intake", "output"):
        predict.add_argument(f"--{name}", type=Path, required=True)
    predict.add_argument("--protocol", type=Path, default=PROTOCOL_DIR)
    predict.add_argument("--phase", choices=("prior-exposed-development", "fresh-confirmation"), required=True)
    args = cli.parse_args()
    if args.mode == "define":
        print(freeze_protocol(args.output.resolve()), flush=True)
    else:
        print(*measure(*(getattr(args, name).resolve() for name in ("source", "intake", "protocol", "output")),
                       args.phase), flush=True)
