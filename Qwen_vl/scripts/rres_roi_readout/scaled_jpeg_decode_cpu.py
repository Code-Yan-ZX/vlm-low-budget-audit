"""Measure same-grid R-res input and word fidelity under stock JPEG scaled decoding."""

from collections import Counter
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from shutil import copy2
from time import perf_counter_ns

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import sampling_phase_replay as source
from scripts.rres_roi_readout import source_lowfail_ocr_forecast as ocr
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


OUT = source.ROOT / "cpu_native_scaled_jpeg_decode_20261203"
ARMS = ("full_decode", "scaled_no_upsample", "forced_half_scale")


def render(data, receiver, arm):
    start = perf_counter_ns()
    with Image.open(BytesIO(data)) as image:
        if image.format != "JPEG":
            raise ValueError("Only a native JPEG offers the stock scaled decode path")
        if arm != "full_decode":
            hint = receiver if arm == "scaled_no_upsample" else tuple(dimension // 2 for dimension in image.size)
            image.draft("RGB", hint)
        decoded = image.convert("RGB")
    result = decoded.resize(receiver, Image.Resampling.BICUBIC)
    return result, decoded.size, perf_counter_ns() - start


def compare(item, folder, reader):
    spec, = item["arms"]["native"]["views"]
    native = source.open_view(folder, spec)
    raw = folder / item["raw"]["path"]
    payload = raw.read_bytes()
    w, h = native.size
    left, top, right, bottom = item["bbox_normalized_xyxy"]
    box = (max(0, floor(left * w) - 1), max(0, floor(top * h) - 1),
           min(w, ceil(right * w) + 1), min(h, ceil(bottom * h) + 1))
    warm = {arm: render(payload, native.size, arm) for arm in ARMS}
    if warm["full_decode"][0].tobytes() != native.tobytes():
        raise ValueError(f"Full decode did not reconstruct R-res at {item['id']}")
    if any(real < needed and real != original for real, needed, original in
           zip(warm["scaled_no_upsample"][1], native.size, item["raw"]["wh"], strict=True)):
        raise ValueError(f"The safe scaled decoder introduced extra upsampling at {item['id']}")
    elapsed = {arm: [] for arm in ARMS}
    for order in (ARMS, tuple(reversed(ARMS)), ARMS, tuple(reversed(ARMS))):
        for arm in order:
            _, _, time = render(payload, native.size, arm)
            elapsed[arm].append(time)
    refs = set(map(ocr.witness.normalize, [item["gold"], *item["answers"]]))
    arms = {}
    for arm, (rgb, decoded_size, _) in warm.items():
        reading = ocr.witness.transcribe(*reader, rgb.crop(box))
        arms[arm] = {"decoded_size": decoded_size, "used_reduced_idct": tuple(item["raw"]["wh"]) != decoded_size,
                     "receiver_rgb_sha256": rgb_sha(rgb), "word": reading["text"],
                     "ocr_exact": reading["normalized_text"] in refs,
                     "elapsed_ns": elapsed[arm]}
    return {"id": item["id"], "parent": item["parent"], "receive_wh": native.size,
            "word_box": box, "jpeg_bytes": len(payload), "arms": arms}


def summarize(rows):
    by_arm = {}
    for arm in ARMS:
        pairs = [(row["arms"]["full_decode"], row["arms"][arm]) for row in rows]
        times = np.array([[np.median(reference["elapsed_ns"]), np.median(candidate["elapsed_ns"])]
                          for reference, candidate in pairs]) / 1e6
        changed = Counter((reference["ocr_exact"], candidate["ocr_exact"]) for reference, candidate in pairs)
        by_arm[arm] = {"reduced_decode": sum(candidate["used_reduced_idct"] for _, candidate in pairs),
                       "identical_receiver_rgb": sum(a["receiver_rgb_sha256"] == b["receiver_rgb_sha256"] for a, b in pairs),
                       "word_exact": changed[False, True] + changed[True, True],
                       "word_exact_gain": changed[False, True], "word_exact_loss": changed[True, False],
                       "parent_median_elapsed_ms": float(np.median(times[:, 1])),
                       "parent_median_ms_saved": float(np.median(times[:, 0] - times[:, 1]))}
    return by_arm


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    asset, files = ocr.model_files()
    reader = ocr.recognizer(asset)
    reports = {}
    for name, (directory, expected) in source.COHORTS.items():
        folder = source.ROOT / directory
        digest = verify_freeze(folder)
        manifest = folder / "manifest.json"
        items = read(manifest)["items"]
        if len(items) != expected or len({item["parent"] for item in items}) != expected:
            raise ValueError("Expected the complete exposed development cohort")
        rows = [compare(item, folder, reader) for item in items]
        reports[name] = {"input_freeze": digest, "parent_count": expected, "summary": summarize(rows), "rows": rows}
        files.extend((manifest, folder / "freeze.json"))
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(report, {"scope": "Both complete exposed development cohorts. Byte-identical JPEG payload in RAM, native receiver size, "
                           "known word box and independent CPU OCR. Four paired repetitions, decode+resize only.",
                  "training": False, "gpu_requests": 0, "model_qa_outcomes_used": False, "results": reports})
    files.extend((report, Path(copy2(__file__, OUT / Path(__file__).name))))
    save(OUT / "freeze.json", {"files": [pin(path) for path in sorted(set(files))]})
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
