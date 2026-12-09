"""Render matched EST-VQA crops and forecast OCR disagreement without answer text."""

from argparse import ArgumentParser
import ast
from collections import Counter
from hashlib import sha256
from math import isclose, prod
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

from PIL import Image

from scripts.rres_auto_roi.locator import ORT_ROOT, _pinned_module
from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.operational_worker import inside, tensor_digest


K_REQUEST = 196
CANVAS = (112, 112)
STUDY = "estvqa_receiver_ocr_pregate_20261202"
OUTPUTS = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
OCR_MODEL = OUTPUTS / "cpu_stvqa_receiver_ocr_witness_20261202/en_PP-OCRv4_rec_mobile.onnx"
RENDERER = OUTPUTS / "cpu_operational_oracle_20261202/prepare.py"
RENDERER_SHA = "27d55f4384f84e0fe20068b41363366b5996f05ae128fdb65cff6117b54f0939"


def renderer_functions():
    if sha(RENDERER) != RENDERER_SHA:
        raise ValueError("The frozen operational crop renderer changed")
    tree = ast.parse(RENDERER.read_text(), filename=str(RENDERER))
    names = {"fitted_size", "context_grid", "canvas", "xyxy"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise ValueError("The frozen operational crop geometry is missing a function")
    namespace = {"Image": Image, "BICUBIC": Image.Resampling.BICUBIC, "FILL": (128, 128, 128)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(RENDERER), "exec"), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


def review_decisions(path, stimuli, allowed):
    receipt = read(path)
    if receipt["stimuli_sha256"] != sha(stimuli) or not receipt["review_method"].strip():
        raise ValueError("The accepted review receipt does not bind the blind stimuli")
    decisions = {}
    for row in receipt["items"]:
        code = row["blind_id"]
        if (code not in allowed or code in decisions or row["decision"] not in {"accept", "reject", "uncertain"}
                or not row["reviewer"].strip() or not row["reason"].strip()):
            raise ValueError(f"Invalid or duplicate blind verdict: {code}")
        decisions[code] = row
    if decisions.keys() != allowed:
        raise ValueError("Every physically admitted crop needs a blind verdict")
    return decisions


def rgb_sha(image):
    return sha256(image.tobytes()).hexdigest()


def accepted_inputs(prep, receipt):
    freeze = verify_freeze(prep)
    document = read(prep / "private_manifest.json")
    design = document["requested_native_k"]
    if document["stage"] != "awaiting_blind_review" or design != K_REQUEST:
        raise ValueError("Expected the physically screened Kreq196 review roster")
    declared = {row["blind_id"] for row in document["items"]}
    decisions = review_decisions(receipt, prep / "review/stimuli.json", declared)
    fields = ("id", "parent", "blind_id", "rank", "geometry_k196", "ocr_bbox_xywh", "crop_bbox_normalized_xyxy")
    accepted = []
    for row in document["items"]:
        decision = decisions.get(row["blind_id"])
        if decision is None or decision["decision"] != "accept":
            continue
        selected = {name: row[name] for name in fields}
        selected["raw"] = {key: row["raw"][key] for key in ("path", "sha256", "rgb_sha256", "wh")}
        accepted.append(selected)
    if not accepted or len(accepted) != len({row["parent"] for row in accepted}):
        raise ValueError("Blind review has no accepted independent geometry")
    return accepted, freeze, {"physical_parents": len(declared), "reviewed": len(decisions),
                              "review_decisions": dict(Counter(x["decision"] for x in decisions.values())),
                              "accepted": len(accepted)}


def render(item, prep, renderer, smart_resize):
    uid, raw = item["id"], item["raw"]
    source_path = inside(prep, raw["path"])
    if sha(source_path) != raw["sha256"]:
        raise ValueError(f"The frozen publisher JPEG changed at {uid}")
    with Image.open(source_path) as jpeg:
        if jpeg.format != "JPEG":
            raise ValueError(f"Expected the actual publisher JPEG at {uid}")
        source = jpeg.convert("RGB")
    if list(source.size) != raw["wh"] or rgb_sha(source) != raw["rgb_sha256"]:
        raise ValueError(f"The official coordinate frame or RGB changed at {uid}")
    w, h = source.size
    geometry = item["geometry_k196"]
    h_native, w_native = smart_resize(h, w, factor=28, min_pixels=K_REQUEST * 784, max_pixels=K_REQUEST * 784)
    native_grid = [1, h_native // 14, w_native // 14]
    slack, distortion, _, rows, cols = renderer.context_grid(native_grid)
    context_grid = [1, 2 * rows, 2 * cols]
    context_wh = (cols * 28, rows * 28)
    fit = renderer.fitted_size(w, h, context_wh)
    native_k = prod(native_grid) // 4
    glyph_y = item["ocr_bbox_xywh"][3] * h_native / h
    if (native_grid != geometry["native_grid_thw"] or native_k != geometry["native_actual_k"]
            or context_grid != geometry["context_grid_thw"] or not 0 <= slack <= 3
            or slack != geometry["context_plus_roi_slack"] or distortion > 1.1
            or not isclose(h / fit[1], geometry["raw_to_context_y"], abs_tol=1e-10)
            or not isclose(glyph_y, geometry["bbox_height_native"], abs_tol=1e-10) or not 0 < glyph_y < 12):
        raise ValueError(f"Kreq196 source/context geometry drifted at {uid}")
    context, origin = renderer.canvas(source, context_wh, fit)
    x, y, bw, bh = item["ocr_bbox_xywh"]
    box = item["crop_bbox_normalized_xyxy"]
    direct = [x / w, y / h, (x + bw) / w, (y + bh) / h]
    if not all(isclose(a, b, abs_tol=1e-10) for a, b in zip(box, direct, strict=True)):
        raise ValueError(f"The frozen AABB disagrees with the selected raw word at {uid}")
    pad_x, pad_y = bw / (8 * w), bh / (8 * h)
    padded = [max(0., box[0] - pad_x), max(0., box[1] - pad_y),
              min(1., box[2] + pad_x), min(1., box[3] + pad_y)]
    source_box, low_box = renderer.xyxy(padded, source.size), renderer.xyxy(padded, fit, origin)
    crop_fit = renderer.fitted_size(source_box[2] - source_box[0], source_box[3] - source_box[1], CANVAS)
    low, offset = renderer.canvas(context, CANVAS, crop_fit, low_box)
    original, original_offset = renderer.canvas(source, CANVAS, crop_fit, source_box)
    if (offset != original_offset or rgb_sha(low) == rgb_sha(original) or
            prod(context_grid) // 4 + 16 != native_k - slack):
        raise ValueError(f"The crops do not constitute a distinct matched input at {uid}")
    images = {"shared_context": context, "low_112": low, "src_112": original}
    spec = {"native_grid_thw": native_grid, "context_grid_thw": context_grid, "native_actual_k": native_k,
            "crop_grid_thw": [1, 8, 8], "matched_total_k": native_k - slack, "crop_tokens": 16,
            "native_slack": slack, "native_glyph_height_px": glyph_y, "raw_word_height_px": bh,
            "raw_to_context_y": h / fit[1], "padded_normalized_box_xyxy": padded,
            "original_source_box_xyxy": list(source_box), "context_source_box_xyxy": list(low_box),
            "context_fit_wh": list(fit), "context_origin_xy": list(origin),
            "crop_fit_wh": list(crop_fit), "crop_origin_xy": list(offset)}
    return source_path, images, spec


def write_view(path, image, output):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return {"path": str(path.relative_to(output)), "wh": list(image.size),
            "sha256": sha(path), "rgb_sha256": rgb_sha(image)}


def prepare(prep, receipt, output):
    rows, prep_freeze, review_counts = accepted_inputs(prep, receipt)
    renderer = renderer_functions()
    processor = load_cpu_processor(MODEL, UPSTREAM).image_processor
    import torch
    from qwen_vl_utils import smart_resize

    output.mkdir(parents=True, exist_ok=False)
    script = output / Path(__file__).name
    copy2(Path(__file__), script)
    copied_receipt = output / "review_receipt.json"
    copy2(receipt, copied_receipt)
    rows_out, inputs = [], []
    for item in rows:
        uid = item["id"]
        source_path, images, geometry = render(item, prep, renderer, smart_resize)
        receiving = [geometry["context_grid_thw"], geometry["crop_grid_thw"]]
        measured = {}
        for arm in ("low_112", "src_112"):
            batch = processor(images=[images["shared_context"], images[arm]], return_tensors="pt")
            grid = batch.image_grid_thw.tolist()
            patches = batch.pixel_values.bfloat16()
            boundary = prod(receiving[0])
            if grid != receiving or len(patches) != 4 * geometry["matched_total_k"]:
                raise ValueError(f"The exact stock processor changed grid or total token count at {uid}/{arm}")
            measured[arm] = {"grid_thw": grid, "packed_rows": len(patches),
                             "context_bf16_sha256": tensor_digest(patches[:boundary], torch),
                             "crop_bf16_sha256": tensor_digest(patches[boundary:], torch)}
        low, src = measured.values()
        if low["context_bf16_sha256"] != src["context_bf16_sha256"] or low["crop_bf16_sha256"] == src["crop_bf16_sha256"]:
            raise ValueError(f"Actual processor BF16 failed distinct crop or same context at {uid}")
        views = {name: write_view(output / "images" / uid / f"{name}.png", image, output)
                 for name, image in images.items()}
        band = item["geometry_k196"]["native_height_band"]
        rows_out.append({"id": uid, "parent": item["parent"], "blind_id": item["blind_id"], "rank": item["rank"],
                         "height_band": band, "geometry": geometry, "views": views, "stock_cpu": measured})
        inputs.append(source_path)
    projected = output / "reviewed_crop_inputs.json"
    save(projected, {"study": STUDY, "requested_native_k": K_REQUEST, "source_freeze_sha256": prep_freeze,
                     "review_receipt_sha256": sha(copied_receipt), "review_counts": review_counts,
                     "projection_policy": "IDs, geometry and attested raster identities only", "rows": rows_out})
    files = [prep / "freeze.json", prep / "private_manifest.json", prep / "review/stimuli.json",
             script, projected, copied_receipt, RENDERER, *inputs,
             *(output / view["path"] for row in rows_out for view in row["views"].values())]
    save(output / "render_freeze.json", {"files": [witness.bind(path) for path in files]})


def predict(output, asset):
    if sha(asset) != witness.MODEL_SHA:
        raise ValueError("The published OCR model is not the frozen PP-OCRv4 reader")
    projected = output / "reviewed_crop_inputs.json"
    metadata = read(projected)
    if metadata["study"] != STUDY or metadata["requested_native_k"] != K_REQUEST:
        raise ValueError("OCR may only read the accepted projected crop inputs")
    if (output / "predictions.json").exists():
        raise FileExistsError("Preserving the frozen OCR prediction attempt")
    protocol = output / "ocr_protocol.json"
    save(protocol, {"study": STUDY, "recognizer_model_sha256": witness.MODEL_SHA,
                    "recognizer_source": witness.URL, "rule": "Source contains an alphanumeric character after normalization. "
                    "Source mean CTC is at least .90 and min is at least .70. Source and low normalized transcripts differ.",
                    "receiver": "prepared 112px PNGs, remove declared gray margins as in original witness",
                    "forecast_reads_reference_answers": False, "forecast_reads_questions": False,
                    "forecast_reads_QA_outcomes": False, "gpu_requests": 0})
    ort = _pinned_module("onnxruntime", ORT_ROOT, "1.22.0")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(asset), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("The OCR forecast must remain CPU-only")
    alphabet = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    input_name = session.get_inputs()[0].name
    result = []
    for row in metadata["rows"]:
        geometry = row["geometry"]
        predictions = {}
        for arm in ("low_112", "src_112"):
            spec = row["views"][arm]
            raster, _ = witness.opening(output, spec, geometry["crop_fit_wh"], geometry["crop_origin_xy"])
            predictions[arm] = {**witness.transcribe(session, alphabet, input_name, raster),
                                "raster_rgb_sha256": spec["rgb_sha256"], "png_sha256": spec["sha256"]}
        flag = witness.selected(predictions["src_112"], predictions["low_112"])
        result.append({key: row[key] for key in ("id", "parent", "blind_id", "height_band", "rank")}
                      | {"ocr_disagreement_group": flag, "views": predictions})
    receipt = output / "predictions.json"
    save(receipt, {"study": STUDY, "projected_inputs_sha256": sha(projected), "recognizer_requests": 2 * len(result),
                   "reference_answers_accessed": False, "qwen_outcomes_accessed": False, "gpu_requests": 0,
                   "requests": result})
    precheck = output / "render_freeze.json"
    files = [receipt, protocol, precheck, asset, Path(witness.__file__).resolve()]
    hashes = [witness.bind(path) for path in files]
    save(output / "freeze.json", {"files": [*read(precheck)["files"], *hashes]})
    frozen = verify_freeze(output)
    strata = Counter(row["height_band"] for row in result)
    flags = Counter(row["height_band"] for row in result if row["ocr_disagreement_group"])
    report = {"study": STUDY, "scope": "Enrollment feasibility on high-headroom, blind-accepted EST-VQA small words",
              "accepted_parents": len(result), "flagged": flags.total(), "unflagged": len(result) - flags.total(),
              "by_height_band": {band: {"accepted": strata[band], "flagged": flags[band], "unflagged": strata[band] - flags[band]}
                                 for band in sorted(strata)},
              "review": metadata["review_counts"], "recognizer_requests": 2 * len(result), "gpu_requests": 0,
              "no_actual_qa": True, "freeze_sha256": frozen, "prediction_sha256": sha(receipt)}
    save(output / "report.json", report)
    print(report, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("prep-dir", "review-receipt", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=OCR_MODEL)
    args = parser.parse_args()
    prep = args.prep_dir.resolve(strict=True)
    receipt, output = args.review_receipt.resolve(strict=True), args.output.resolve()
    prepare(prep, receipt, output)
    predict(output, args.model.resolve(strict=True))


if __name__ == "__main__":
    main()
