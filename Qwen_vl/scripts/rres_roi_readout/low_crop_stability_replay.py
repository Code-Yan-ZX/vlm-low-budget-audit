"""Replay source acquisitions ranked by a single low-crop OCR perturbation."""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from PIL import Image
import PIL

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import low_crop_confidence_replay as baseline
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness


ROOT = baseline.OUTPUT
PRIOR = ROOT / "cpu_low_crop_confidence_replay_20261202"
OUTPUT = ROOT / "cpu_low_crop_stability_replay_20261202"
READER = ROOT / "cpu_stvqa_receiver_ocr_witness_20261202"
COHORTS = {
    "TextVQA": ("cpu_operational_confirm_20261202", "cpu_textvqa_receiver_ocr_transfer_20261202", 160),
    "ST-VQA": ("cpu_stvqa_receiver_confirm_20261202", "cpu_stvqa_receiver_ocr_witness_20261202", 64),
}


def distance(left, right):
    steps = list(range(len(right) + 1))
    for i, current in enumerate(left, 1):
        update = [i]
        for j, observed in enumerate(right, 1):
            update.append(min(update[-1] + 1, steps[j] + 1, steps[j - 1] + (current != observed)))
        steps = update
    return Fraction(steps[-1], max(len(left), len(right), 1))


def recognizer(model):
    ort = witness._pinned_module("onnxruntime", witness.ORT_ROOT, "1.22.0")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise ValueError("Expected CPU-only PP-OCRv4")
    alphabet = [""] + session.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    return session, alphabet, session.get_inputs()[0].name


def forecasts(root, saved, n, ocr, files):
    manifest = root / "manifest.json"
    items = read(manifest)["items"]
    previous = read(saved)["rows"]
    indexed = {row["id"]: row for row in previous}
    if not len({row["id"] for row in items}) == len(items) == len(previous) == len(indexed) == n:
        raise ValueError("Unexpected cohort size or duplicate question")
    if set(indexed) != {row["id"] for row in items} or len({row["parent"] for row in items}) != n:
        raise ValueError("Low crops and saved OCR must cover the same unique parents")
    rows = []
    for item in items:
        uid = item["id"]
        recorded = indexed[uid]
        if (recorded["parent"], recorded["height_band"]) != (item["parent"], item["height_band"]):
            raise ValueError(f"OCR and crop parent or height band differs at {uid}")
        view = item["arms"][witness.ARMS["low_112"]]["views"][1]
        geom = item["crop_status"]
        if view["role"] != "roi_from_context":
            raise ValueError(f"Expected only pixels from the low context at {uid}")
        image, path = witness.opening(root, view, geom["crop_fit_wh"], geom["crop_origin_xy"])
        files.add(path)
        original = witness.transcribe(*ocr, image)
        expected = {**original, "raster_rgb_sha256": view["rgb_sha256"], "png_sha256": view["sha256"]}
        if expected != recorded["views"]["low_112"]:
            raise ValueError(f"Saved low OCR does not replay exactly at {uid}")
        half_wh = tuple(max(1, value // 2) for value in image.size)
        half = witness.transcribe(*ocr, image.resize(half_wh, Image.Resampling.BICUBIC))
        difference = distance(original["normalized_text"], half["normalized_text"])
        rows.append({"id": uid, "parent": item["parent"], "low_mean_ctc": original["mean_ctc_confidence"],
                     "height": item["glyph_height_native"], "low_content_wh": image.size, "half_content_wh": half_wh,
                     "low": original, "half": half, "normalized_edit_distance": float(difference),
                     "distance_fraction": [difference.numerator, difference.denominator]})
    rank = sorted(rows, key=lambda row: (-Fraction(*row["distance_fraction"]), baseline.confidence(row), row["id"]))
    selected = {row["id"] for row in rank[:n // 4]}
    return {"parents": n, "quota": n // 4, "rank": [row["id"] for row in rank],
            "rows": [dict(row, stability=row["id"] in selected) for row in rows]}


def score(prediction, prior):
    rows = prediction["rows"]
    old = {row["id"]: row for row in prior["rows"]}
    if not len(rows) == len(old) == prior["n"] or prior["quota"] != prediction["quota"]:
        raise ValueError("Baseline and stability policy must have equal roster size and quota")
    if any(any(row[key] != old[row["id"]][key] for key in ("parent", "height", "low_mean_ctc")) for row in rows):
        raise ValueError("Baseline and stability crops, heights, or confidence differ")
    selected = {row["id"] for row in rows if row["stability"]}
    result = baseline.allocation(list(old.values()), selected)
    comparisons = {}
    for policy, allocation in prior["allocations"].items():
        previous = {uid for uid, row in old.items() if row[policy]}
        if len(previous) != len(selected) or baseline.allocation(list(old.values()), previous) != allocation:
            raise ValueError(f"Prior policy does not replay at the same quota: {policy}")
        comparisons[policy] = {
            "shared_selections": len(selected & previous),
            "stability_minus_baseline_pp": result["gain_pp_over_all_low"] - allocation["gain_pp_over_all_low"],
        }
    return {"metric": prior["metric"], "n": prior["n"], "quota": prior["quota"],
            "transcription_changed": sum(row["normalized_edit_distance"] > 0 for row in rows),
            "all_source": prior["all_source"],
            "random_quota_expected_gain_pp_over_all_low": prior["random_quota_expected_gain_pp_over_all_low"],
            "allocations": {"stability": result, **prior["allocations"]}, "comparisons": comparisons}


def run(output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    model = READER / "en_PP-OCRv4_rec_mobile.onnx"
    witness_source = Path(witness.__file__)
    if sha(model) != witness.MODEL_SHA or sha(witness_source) != read(READER / "protocol.json")["prediction_script_sha256"]:
        raise ValueError("PP-OCRv4 model or witness differs from the prior frozen originals")
    ocr = recognizer(model)
    external = {model, witness_source, READER / "protocol.json", PRIOR / "report.json", PRIOR / "freeze.json",
                Path(baseline.__file__)}
    data = {}
    for name, (manifest, forecast, n) in COHORTS.items():
        root = ROOT / manifest
        saved = ROOT / forecast / "predictions.json"
        external.update((root / "manifest.json", saved, saved.parent / "freeze.json"))
        data[name] = forecasts(root, saved, n, ocr, external)
        print(f"{name}: {n}/{n} saved low OCR rows replayed exactly, {n} half-scale reads", flush=True)

    with TemporaryDirectory(dir=output.parent, prefix=".low-crop-stability-") as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        predict = bundle / "predictions.json"
        save(predict, {
            "scope": "Known ROI and previously answered cohorts; only low content RGB used for prediction",
            "perturbation": "Remove existing 112-canvas letterbox, resize content once with Pillow bicubic to floor half per axis (minimum one), then apply identical pinned OCR preprocessing",
            "ranking": "Descending NFKC casefolded and whitespace-collapsed normalized Levenshtein distance; ascending original low mean CTC confidence (missing first); ascending ID",
            "empty_distance": "0 when both empty; 1 when one empty and the other nonempty",
            "quota_fraction": 0.25, "pillow_version": PIL.__version__, "ocr_requests": 448, "gpu_requests": 0,
            "datasets": data,
        })
        baseline_freeze = verify_freeze(PRIOR)
        previous = read(PRIOR / "report.json")
        if previous["quota_fraction"] != 0.25:
            raise ValueError("Prior source quota changed")
        report = {"scope": "Retrospective fixed policy replay of existing matched QA results on exposed images",
                  "prediction_sha256": sha(predict), "baseline_freeze_sha256": baseline_freeze,
                  "quota_fraction": 0.25, "gpu_requests": 0, "datasets": {
                      name: score(prediction, previous["datasets"][name]) for name, prediction in data.items()}}
        save(bundle / "report.json", report)
        files = [{**witness.bind(path), "path": str(output / path.name)} for path in sorted(bundle.iterdir())]
        save(bundle / "freeze.json", {"files": files + [witness.bind(path) for path in sorted(external)]})
        bundle.rename(output)
    print({"freeze_sha256": verify_freeze(output), "datasets": report["datasets"]}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    run(parser.parse_args().out.resolve())
