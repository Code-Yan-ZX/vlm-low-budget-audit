"""Transfer the fixed, label-free ST-VQA OCR witness to historical TextVQA."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

import numpy as np
import PIL

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
MANIFEST = ROOT / "cpu_operational_confirm_20261202/manifest.json"
REFERENCE = ROOT / "cpu_stvqa_receiver_ocr_witness_20261202"
QA_REPORT = ROOT / "operational_confirm_20261202/analysis/report.json"
OUTPUT = ROOT / "cpu_textvqa_receiver_ocr_transfer_20261202"
BANDS = ("h00_06", "h06_09", "h09_12", "h12_24", "h24_64")
COUNTS = (4, 12, 20, 60, 64)
SMALL = BANDS[:3]
SEED = 20261202
RESAMPLES = 20_000


def enroll(manifest):
    frozen = verify_freeze(manifest.parent)
    data = read(manifest)
    items = data["items"]
    if (data["cohort"] != "independent_TextVQA_TRAIN"
            or not len(items) == len({item["id"] for item in items}) == 160
            or len({item["parent"] for item in items}) != 160
            or Counter(item["height_band"] for item in items) != dict(zip(BANDS, COUNTS))):
        raise ValueError("Expected the frozen 160-parent operational TextVQA cohort")
    project = []
    for item in items:
        if item["source_box_review"]["decision"] != "accept":
            raise ValueError(f"Word box has no accepted visual review: {item['id']}")
        geometry = item["crop_status"]
        views = {arm: item["arms"][label]["views"][1] for arm, label in witness.ARMS.items()}
        if views["low_112"]["role"] != "roi_from_context" or views["src_112"]["role"] != "roi_from_original":
            raise ValueError(f"Unexpected recorded crop roles: {item['id']}")
        project.append({"id": item["id"], "parent": item["parent"], "height_band": item["height_band"],
                        "crop_fit_wh": geometry["crop_fit_wh"], "crop_origin_xy": geometry["crop_origin_xy"],
                        "views": views})
    return project, frozen


def predict(manifest, reference, output):
    reference_freeze = verify_freeze(reference)
    protocol_source = reference / "protocol.json"
    model = reference / "en_PP-OCRv4_rec_mobile.onnx"
    predictor = Path(witness.__file__)
    protocol_data = read(protocol_source)
    if sha(model) != witness.MODEL_SHA or sha(predictor) != protocol_data["prediction_script_sha256"]:
        raise ValueError("Live recognizer or rule does not match the frozen ST-VQA witness")
    rows, manifest_freeze = enroll(manifest)
    ort = witness._pinned_module("onnxruntime", witness.ORT_ROOT, "1.22.0")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("Expected the pinned CPU-only recognizer")
    alphabet = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    input_name = session.get_inputs()[0].name

    output.mkdir(parents=True, exist_ok=False)
    script = output / Path(__file__).name
    copy2(Path(__file__), script)
    projected_inputs = output / "prediction_inputs.json"
    protocol = output / "protocol.json"
    save(projected_inputs, {"rows": rows, "manifest_sha256": sha(manifest)})
    save(protocol, {
        "scope": "retrospective transfer to historically answered TextVQA known word boxes",
        "prediction_inputs_sha256": sha(projected_inputs),
        "textvqa_freeze_sha256": manifest_freeze,
        "original_witness_freeze_sha256": reference_freeze,
        "original_witness_protocol_sha256": sha(protocol_source),
        "recognizer_sha256": witness.MODEL_SHA,
        "original_witness_script_sha256": sha(predictor),
        "comparison": "TextVQA consensus score in source crop minus same-box low crop",
        "group_rule": protocol_data["group_rule"],
        "normalization": protocol_data["normalization"],
        "small_bands": list(SMALL),
        "equal_band_group_interaction_requires_both_groups_in_every_band": True,
        "bootstrap": {"group_band_sizes_fixed": True, "resamples": RESAMPLES, "seed": SEED},
        "prediction_uses_question_gold_or_qa_outcomes": False,
        "gpu_requests": 0,
    })
    prediction_rows = []
    crop_files = []
    for row in rows:
        views = {}
        for arm, view in row["views"].items():
            image, path = witness.opening(manifest.parent, view, row["crop_fit_wh"], row["crop_origin_xy"])
            crop_files.append(path)
            views[arm] = {**witness.transcribe(session, alphabet, input_name, image),
                          "raster_rgb_sha256": view["rgb_sha256"], "png_sha256": view["sha256"]}
        prediction_rows.append({**{key: row[key] for key in ("id", "parent", "height_band")},
                                "ocr_disagreement_group": witness.selected(views["src_112"], views["low_112"]),
                                "views": views})
    predictions = output / "predictions.json"
    save(predictions, {
        "protocol_sha256": sha(protocol), "recognizer_requests": len(crop_files),
        "parents": len(prediction_rows), "provider": session.get_providers(),
        "versions": {"pillow": PIL.__version__, "numpy": np.__version__, "onnxruntime": ort.__version__},
        "model_outcomes_accessed": False, "reference_answers_used": False, "rows": prediction_rows,
    })
    assets = (script, projected_inputs, protocol, predictions, manifest, manifest.parent / "freeze.json",
              predictor, protocol_source, reference / "freeze.json", model, *crop_files)
    save(output / "freeze.json", {"files": [witness.bind(path) for path in assets]})
    freeze = verify_freeze(output)
    print({"prediction_freeze_sha256": freeze, "recognizer_requests": len(crop_files),
           "flagged_by_height_band": dict(Counter(row["height_band"] for row in prediction_rows
                                                 if row["ocr_disagreement_group"]))}, flush=True)


def statistics(differences):
    return {"n": len(differences), "delta_pp": float(100 * differences.mean()) if len(differences) else None,
            "positive": int((differences > 1e-9).sum()), "negative": int((differences < -1e-9).sum()),
            "tied": int((np.abs(differences) <= 1e-9).sum())}


def summarize(groups, bands, rng):
    """Parent bootstrap within each observed group-by-height-band cell."""
    total = {}
    for group in ("flagged", "unflagged"):
        cells = [groups[band][group] for band in bands]
        values = np.concatenate(cells)
        cell_draws = [np.zeros(RESAMPLES) if not len(cell)
                      else cell[rng.integers(0, len(cell), (RESAMPLES, len(cell)))].sum(axis=1)
                      for cell in cells]
        if len(values):
            draws = 100 * np.sum(cell_draws, axis=0) / len(values)
            interval = np.quantile(draws, [.025, .975]).tolist()
        else:
            draws, interval = None, None
        complete = all(len(cell) for cell in cells)
        equal_draws = np.mean([100 * draw / len(cell) for cell, draw in zip(cells, cell_draws)], axis=0) if complete else None
        equal_mean = float(np.mean([100 * cell.mean() for cell in cells])) if complete else None
        total[group] = (draws, equal_draws, {**statistics(values), "ci95_pp": interval,
                                         "equal_band_delta_pp": equal_mean})
    left, right = total["flagged"], total["unflagged"]
    contrasts = {}
    for draw_slot, mean_key, name in ((0, "delta_pp", "pooled"), (1, "equal_band_delta_pp", "equal_band")):
        if left[draw_slot] is None or right[draw_slot] is None:
            contrasts[name] = None
        else:
            contrasts[name] = {"difference_pp": left[2][mean_key] - right[2][mean_key],
                               "ci95_pp": np.quantile(left[draw_slot] - right[draw_slot], [.025, .975]).tolist()}
    return {**{group: detail[2] for group, detail in total.items()}, "flagged_minus_unflagged": contrasts,
            "missing_group_cells": [{"height_band": band, "group": group}
                                    for band in bands for group in total if not len(groups[band][group])]}


def score(output, historical_report):
    prediction_freeze = verify_freeze(output)
    frozen = read(output / "predictions.json")
    if (frozen["recognizer_requests"] != 320 or frozen["parents"] != 160
            or frozen["model_outcomes_accessed"] or frozen["reference_answers_used"]):
        raise ValueError("Expected exactly 320 label-free frozen predictions")
    historic = read(historical_report)["quality"]["rows"]
    score_rows = {row["id"]: row for row in historic}
    predictions = frozen["rows"]
    if len(historic) != len(score_rows) or set(score_rows) != {row["id"] for row in predictions}:
        raise ValueError("Historical QA report and frozen predictions have different parent IDs")
    low, source = witness.ARMS["low_112"], witness.ARMS["src_112"]
    scored = []
    for row in predictions:
        qa = score_rows[row["id"]]
        if row["height_band"] != qa["height_band"] or row["parent"] != qa["parent"]:
            raise ValueError(f"Historical QA join disagrees on height band or parent: {row['id']}")
        metric = qa["consensus"]
        scored.append({**{key: row[key] for key in ("id", "parent", "height_band", "ocr_disagreement_group")},
                       "source_consensus": metric[source], "low_consensus": metric[low],
                       "source_minus_low": metric[source] - metric[low]})
    groups = {
        band: {group: np.asarray([row["source_minus_low"] for row in scored
                                 if row["height_band"] == band and row["ocr_disagreement_group"] == flag])
               for group, flag in (("flagged", True), ("unflagged", False))}
        for band in BANDS
    }
    rng = np.random.default_rng(SEED)
    report = {
        "scope": "Retrospective known-box TextVQA transfer of the prospectively frozen ST-VQA rule",
        "prediction_freeze_sha256": prediction_freeze,
        "historical_report": witness.bind(historical_report),
        "parents": len(scored), "recognizer_requests": frozen["recognizer_requests"], "gpu_requests": 0,
        "metric": "TextVQA consensus source minus low; group contrast in percentage points",
        "standardization": "Mean of fixed-band group effects; undefined if any required cell is empty",
        "by_height_band": {band: summarize(groups, (band,), rng) for band in BANDS},
        "under_12": summarize(groups, SMALL, rng),
        "all": summarize(groups, BANDS, rng),
        "rows": scored,
    }
    save(output / "report.json", report)
    print({key: report[key] for key in ("under_12", "all")}, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("predict", "score"))
    args = parser.parse_args()
    if args.phase == "predict":
        predict(MANIFEST, REFERENCE, OUTPUT)
    else:
        score(OUTPUT, QA_REPORT)


if __name__ == "__main__":
    main()
