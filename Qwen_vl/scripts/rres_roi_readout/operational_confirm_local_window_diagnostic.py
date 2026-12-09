"""Compare full-frame detectors with one or two annotation-free local windows."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

import locator
import operational_confirm_locator_diagnostic as prior
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout.operational_locator_cc import reach


ARMS = ("full384", "full640", "local1", "local2")
OLD_FREEZE = "0dee6efa1906ff5ca5defcdef98361de226c0014ee84f1bcef1dbccfe998d477"
LOCAL_EDGE = 320
PREVIEW_DETAIL_EDGE = 768
MAX_DELTA = 24


def prepare_preview(image, cv, edge):
    if edge == locator.THUMBNAIL_EDGE:
        return locator._thumbnail(image, cv)
    shrink = min(1., edge / max(image.size))
    wh = tuple(max(32, round(axis * shrink / 32) * 32) for axis in image.size)
    return cv.resize(np.asarray(image), wh, interpolation=cv.INTER_AREA)


def components(detector, preview):
    height, width = preview.shape[:2]
    bgr = preview[..., ::-1].astype(np.float32) / 255.
    model_input = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    heatmap = detector.session.run(None, {detector.input_name: model_input})[0]
    if heatmap.shape != (1, 1, height, width) or not np.isfinite(heatmap).all():
        raise ValueError(f"Unexpected detector probability map: {heatmap.shape}")
    return locator._components(heatmap[0, 0], detector.cv2)


def choose_windows(image, low, cv, hints):
    wh = image.size
    ratio = min(1., PREVIEW_DETAIL_EDGE / max(wh))
    detail_wh = tuple(max(1, round(axis * ratio)) for axis in wh)
    detail = cv.cvtColor(cv.resize(np.asarray(image), detail_wh, interpolation=cv.INTER_AREA), cv.COLOR_RGB2GRAY)
    replay = cv.resize(cv.cvtColor(low, cv.COLOR_RGB2GRAY), detail_wh, interpolation=cv.INTER_CUBIC)
    difference = np.minimum(cv.absdiff(detail, replay), MAX_DELTA)
    height, width = difference.shape
    windows = []
    for y in (0., .25, .5):
        for x in (0., .25, .5):
            left, top, right, bottom = (x, y, x + .5, y + .5)
            margin = sum(max(0., lower - hints[key], hints[key] - upper)
                         for lower, upper, key in ((left, right, "x"), (top, bottom, "y"))
                         if hints[key] is not None)
            region = difference[round(top * height):round(bottom * height), round(left * width):round(right * width)]
            coords = tuple(round(point * wh[idx % 2]) for idx, point in enumerate((left, top, right, bottom)))
            windows.append({"source_box": coords, "anchor_distance": margin, "mean_lost_detail": float(region.mean())})
    return sorted(windows, key=lambda row: (row["anchor_distance"], -row["mean_lost_detail"], row["source_box"][1],
                                            row["source_box"][0]))


def project_component(span, window, local_wh, image_wh, global_wh, region_index):
    x0, y0, x1, y1 = window
    coords = span["pixel_box"]
    dx, dy = x1 - x0, y1 - y0
    sx, sy = dx / local_wh[0], dy / local_wh[1]
    mapped = [(x0 + coords[0] * sx), (y0 + coords[1] * sy), (x0 + coords[2] * sx), (y0 + coords[3] * sy)]
    output = [value * global_wh[i % 2] / image_wh[i % 2] for i, value in enumerate(mapped)]
    cut = any((x0 > 0 and coords[0] <= 1, y0 > 0 and coords[1] <= 1,
               x1 < image_wh[0] and coords[2] >= local_wh[0] - 1,
               y1 < image_wh[1] and coords[3] >= local_wh[1] - 1))
    return {**span, "pixel_box": output, "tile_index": region_index, "touches_internal_boundary": cut}


def experiment(detector, image, hints, arm, local_edge=LOCAL_EDGE):
    start = perf_counter()
    edge = 640 if arm == "full640" else locator.THUMBNAIL_EDGE
    full = prepare_preview(image, detector.cv2, edge)
    global_wh = (full.shape[1], full.shape[0])
    spans = components(detector, full)
    windows = []
    if arm.startswith("local"):
        requested = int(arm[-1])
        for index, window in enumerate(choose_windows(image, full, detector.cv2, hints)[:requested], 1):
            patch = image.crop(window["source_box"])
            local = prepare_preview(patch, detector.cv2, local_edge)
            local_wh = (local.shape[1], local.shape[0])
            found = components(detector, local)
            spans.extend(project_component(span, window["source_box"], local_wh, image.size, global_wh, index)
                         for span in found)
            windows.append({**window, "preview_wh": local_wh, "component_count": len(found)})
    ranked = locator._candidate_scores(spans, global_wh, hints)
    selected, reason, margin = locator._decide(ranked)
    elapsed = 1000 * (perf_counter() - start)
    return {"ranked": ranked, "selected_with_gate_bypassed": selected, "reason_with_gate_bypassed": reason,
            "margin": margin, "elapsed_ms": elapsed, "preview_wh": global_wh, "windows": windows,
            "detector_pixels": global_wh[0] * global_wh[1] + sum(w["preview_wh"][0] * w["preview_wh"][1]
                                                               for w in windows)}


def open_image(path):
    started = perf_counter()
    encoded = path.read_bytes()
    with Image.open(BytesIO(encoded)) as original:
        rgb = original.convert("RGB")
    return encoded, rgb, 1000 * (perf_counter() - started)


def predict(manifest, out, arms_set, local_edge):
    if sha(manifest) != prior.MANIFEST_SHA:
        raise ValueError("Expected the exact 160-image confirmation manifest")
    original = read(manifest)["items"]
    inputs = [(row["id"], row["question"], row["raw"]) for row in original]
    if len(inputs) != len({uid for uid, _, _ in inputs}) or len(inputs) != 160:
        raise ValueError("Expected the registered 160 distinct questions")
    detector = locator.Locator()
    _, warm, _ = open_image(manifest.parent / inputs[0][2]["path"])
    for arm in arms_set:
        experiment(detector, warm, locator.question_hints(inputs[0][1]), arm, local_edge)
    status(out, "predicting", parents=len(inputs), arms=arms_set, local_edge=local_edge)
    predictions = []
    for index, (uid, question, raw) in enumerate(inputs):
        encoded, rgb, decode_ms = open_image(manifest.parent / raw["path"])
        if sha256(encoded).hexdigest() != raw["sha256"] or sha256(rgb.tobytes()).hexdigest() != raw["rgb_sha256"]:
            raise ValueError(f"Frozen input image changed: {uid}")
        hints = locator.question_hints(question)
        if not hints["text_readout"]:
            raise ValueError(f"The frozen panel had all text cues admitted: {uid}")
        offset = index % len(arms_set)
        sequence = arms_set[offset:] + arms_set[:offset]
        arms = {arm: experiment(detector, rgb, hints, arm, local_edge) for arm in sequence}
        if "local2" in arms and arms["local1"]["windows"] != arms["local2"]["windows"][:1]:
            raise ValueError(f"The nested local arms disagree on the first detection window: {uid}")
        predictions.append({"id": uid, "image_wh": rgb.size, "decode_ms": decode_ms, "arms": arms})
    path = out / "predictions.json"
    save(path, {"manifest_sha256": sha(manifest), "locator": detector.metadata, "rows": predictions,
                "predicts_from_original_pixels_and_question_only": True})
    frozen = [path, manifest, *sorted((out / "runtime").glob("*.py")), *sorted((out / "runtime").glob("*.md")),
              Path(detector.metadata["model_path"])]
    save(out / "prediction_freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in frozen]})
    return read(path)["rows"], frozen


def scored(predictions, old):
    if verify_freeze(old) != OLD_FREEZE:
        raise ValueError("The original locator diagnosis must match the prior frozen run")
    previous = {r["id"]: r for r in read(old / "locator_predictions.json")["rows"]}
    historical = {r["id"]: r for r in read(old / "report.json")["rows"]}
    rows = []
    for prediction in predictions:
        uid = prediction["id"]
        info = historical[uid]
        if info["image_wh"] != prediction["image_wh"]:
            raise ValueError(f"Source image geometry changed: {uid}")
        target, wh = info["target_bbox"], info["image_wh"]
        current = prediction["arms"]
        for key, edge in (("full384", "384"), ("full640", "640")):
            baseline = previous[uid]["trace_by_edge"][edge]
            for name in ("ranked", "selected_with_gate_bypassed", "reason_with_gate_bypassed", "margin", "preview_wh"):
                if baseline[name] != current[key][name]:
                    raise ValueError(f"Original whole-image decision failed to replay: {uid}/{edge}/{name}")
        rows.append({"id": uid, "question": info["question"], "gold": info["gold"], "target_bbox": target,
                     "historical_gain": info["historical_gain"], "arms": {
                         key: score_arm(arm, target, wh, prediction["decode_ms"]) for key, arm in current.items()}})
    return rows


def score_arm(arm, target, wh, decode_ms):
    target_in_windows = []
    for window in arm["windows"]:
        norm = [value / wh[i % 2] for i, value in enumerate(window["source_box"])]
        target_in_windows.append(reach(norm, target, wh)[0])
    return {**{key: prior.audit_selection(arm, target, wh, True, *threshold) for key, threshold in prior.THRESHOLDS.items()},
            "decode_and_locate_ms": decode_ms + arm["elapsed_ms"], "detector_pixels": arm["detector_pixels"],
            "candidate_count": len(arm["ranked"]), "target_coverage_by_windows": target_in_windows,
            "local_candidates_usable_primary": sum(c.get("tile_index") is not None and coverage >= .99 and h >= 8
                                                    for c in arm["ranked"] for coverage, h in [reach(c["roi"], target, wh)])}


def summarize(rows, arms_set):
    fields = ("pool_covers", "pool_usable", "top8_usable", "top1_usable", "selected_usable", "selected_emitted")
    output = {}
    for name, group in (("all160", rows), ("positive15", [r for r in rows if r["historical_gain"] > 0])):
        methods = {}
        for key in arms_set:
            stages = [row["arms"][key] for row in group]
            times = [row["decode_and_locate_ms"] for row in stages]
            pixels = [row["detector_pixels"] for row in stages]
            methods[key] = {metric: {f: sum(arm[metric][f] for arm in stages) for f in fields}
                            for metric in prior.THRESHOLDS}
            methods[key].update(median_ms=float(np.median(times)), p95_ms=float(np.quantile(times, .95)),
                                median_detector_pixels=float(np.median(pixels)),
                                target_in_a_local_window=sum(max(arm["target_coverage_by_windows"], default=0.) >= .99
                                                             for arm in stages),
                                any_local_candidate_usable=sum(arm["local_candidates_usable_primary"] > 0 for arm in stages))
        output[name] = {"n": len(group), "arms": methods}

    base = [row["arms"]["full640"]["decode_and_locate_ms"] for row in rows]
    for key in arms_set[2:]:
        times = [row["arms"][key]["decode_and_locate_ms"] for row in rows]
        output["all160"]["arms"][key]["paired_latency_vs_640"] = {
            "faster_parents": sum(a < b for a, b in zip(times, base, strict=True)),
            "median_paired_delta_ms": float(np.median(np.subtract(times, base)))}
    return output


def main(manifest, old, out, arms_set=ARMS, local_edge=LOCAL_EDGE):
    predictions, frozen = predict(manifest, out, arms_set, local_edge)
    rows = scored(predictions, old)
    summary = summarize(rows, arms_set)
    if len(rows) != 160 or summary["positive15"]["n"] != 15:
        raise ValueError("Unexpected historical outcome split")
    decision = {}
    for key in arms_set[2:]:
        positive = summary["positive15"]["arms"]
        full = summary["all160"]["arms"]
        gain = positive[key]["full_at_8px"]["pool_usable"] - positive["full640"]["full_at_8px"]["pool_usable"]
        decision[key] = {"net_positive_coverage_vs_640": gain,
                         "median_at_most_640": full[key]["median_ms"] <= full["full640"]["median_ms"],
                         "advance": gain >= 2 and full[key]["median_ms"] <= full["full640"]["median_ms"]}
    report = out / "report.json"
    save(report, {"status": "complete", "scope": "exposed TextVQA CPU detector development only",
                  "original_global_replays": 320, "training": False, "gpu_requests": 0,
                  "local_window_edge": local_edge, "candidate_criteria": prior.THRESHOLDS,
                  "summary": summary, "decision": decision, "rows": rows})
    files = [*frozen, out / "prediction_freeze.json", old / "freeze.json", old / "report.json", report]
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in files]})
    status(out, "complete", parents=160, positives=15, freeze_sha256=verify_freeze(out))
    print(report, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("original_run", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--local-edge", type=int, default=LOCAL_EDGE, choices=(320, 384))
    cli.add_argument("--single-window-only", action="store_true")
    args = cli.parse_args()
    arms_set = ARMS[:3] if args.single_window_only else ARMS
    main(args.manifest.resolve(strict=True), args.original_run.resolve(strict=True), args.output.resolve(strict=True),
         arms_set, args.local_edge)
