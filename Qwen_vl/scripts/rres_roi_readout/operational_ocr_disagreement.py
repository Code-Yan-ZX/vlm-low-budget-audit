"""Probe whether blind OCR disagreement selects recoverable regions on exposed photos."""

from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_natural_readout.pixel_probe import load_recognizer, transcribe, RECOGNIZER_SHA
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_locator_cc import reach


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
MANIFEST = ROOT / "cpu_operational_oracle_20261202/manifest.json"
MANIFEST_SHA = "86659ff2bc188e1c2b8c9a78c6ef246e4c8408c19286f6fece73fb386b67a02a"
QUALITY = ROOT / "operational_oracle_20261202_v2/analysis/report.json"
OUTPUT = ROOT / "cpu_operational_ocr_disagreement_20261202"
EDGES = (384, 640)
SHORTLIST = 8
RULES = {"proposal_repairs_min": 6, "usable_selected_repairs_min": 5, "median_cpu_ms_max": 55}
MIN_COVERAGE, MIN_PROJECTED_HEIGHT = .95, 12


def candidates(detector, image, edge, hints):
    fraction = min(1., edge / max(image.size))
    width, height = (max(32, round(axis * fraction / 32) * 32) for axis in image.size)
    thumbnail = detector.cv2.resize(np.asarray(image), (width, height), interpolation=detector.cv2.INTER_AREA)
    bgr = thumbnail[..., ::-1].astype(np.float32) / 255.
    tensor = np.ascontiguousarray(((bgr - locator._MEAN) / locator._STD).transpose(2, 0, 1)[None])
    scores, = detector.session.run(None, {detector.input_name: tensor})
    if scores.shape != (1, 1, height, width) or not np.isfinite(scores).all():
        raise ValueError("Unexpected OCR detector scores")
    ranked = locator._candidate_scores(locator._components(scores[0, 0], detector.cv2), (width, height), hints)
    for row in ranked:
        x0, y0, x1, y1 = row["pixel_box"]
        pad = .23 * (y1 - y0)
        row["text_box"] = [max(0., (x0 - pad) / width), max(0., (y0 - pad) / height),
                           min(1., (x1 + pad) / width), min(1., (y1 + pad) / height)]
    return ranked


def normalized_crop(image, box):
    return image.crop(tuple(round(value * side) for value, side in zip(box, image.size * 2, strict=True)))


def alphabetic(text):
    return "".join(mark for mark in text.casefold() if mark.isalnum())


def predict(detector, reader, source):
    start = perf_counter()
    with Image.open(source["path"]) as opened:
        image = opened.convert("RGB")
    hints = locator.question_hints(source["question"])
    first = candidates(detector, image, EDGES[0], hints)
    baseline, _, _ = locator._decide(first)
    baseline_ms = (perf_counter() - start) * 1000
    others = candidates(detector, image, EDGES[1], hints)
    pooled = []
    for row in sorted([*first, *others], key=lambda row: (-row["score"], row["text_box"])):
        if not any(locator._overlap(row["text_box"], old["text_box"]) >= .8 for old in pooled):
            pooled.append(row)
    shortlist = pooled[:SHORTLIST]
    geometric, _, _ = locator._decide(shortlist)
    geometric_ms = (perf_counter() - start) * 1000
    low = image.resize(tuple(source["context_content_wh"]), Image.Resampling.BICUBIC)
    for row in shortlist:
        source_crop, low_crop = (normalized_crop(frame, row["text_box"]) for frame in (image, low))
        texts = [transcribe(*reader, crop) if min(crop.size) else "" for crop in (source_crop, low_crop)]
        clear, degraded = map(alphabetic, texts)
        candidate_is_readable = (any(mark.isdigit() for mark in clear) if hints["field"] == "numeric" else len(clear) >= 2)
        delta = 1 - SequenceMatcher(None, clear, degraded, autojunk=False).ratio() if candidate_is_readable else 0.
        row.update(base_score=row["score"], score=row["score"] + .20 * delta, source_read=texts[0],
                   low_read=texts[1], disagreement=delta)
    shortlist.sort(key=lambda row: (-row["score"], row["text_box"]))
    disagreement, reason, margin = locator._decide(shortlist)
    return {"id": source["id"], "image_wh": image.size, "stock_384": baseline, "geometric": geometric,
            "disagreement": disagreement, "disagreement_reason": reason, "disagreement_margin": margin,
            "candidate_pool": [row["roi"] for row in pooled], "ocr_shortlist": shortlist,
            "cpu_ms": {"stock_384": baseline_ms, "geometric": geometric_ms,
                       "disagreement": (perf_counter() - start) * 1000}}


def propose(output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing probe at {output}")
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Expected the fixed exposed TextVQA parent manifest")
    sources = [{"id": row["id"], "question": row["question"], "path": MANIFEST.parent / row["raw"]["path"],
                "sha256": row["raw"]["sha256"], "context_content_wh": row["crop_status"]["context_fit_wh"]}
               for row in read(MANIFEST)["items"]]
    detector = locator.Locator()
    recognizer = load_recognizer()
    alphabet = [""] + recognizer.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    reader = (recognizer, recognizer.get_inputs()[0].name, alphabet)
    rows = []
    for row in sources:
        if sha(row["path"]) != row["sha256"]:
            raise ValueError(f"Photo hash changed for {row['id']}")
        rows.append(predict(detector, reader, row))
    if len(rows) != len({row["id"] for row in rows}) or len(rows) != 56:
        raise ValueError("Expected exactly 56 exposed TextVQA inputs")
    output.mkdir(parents=True)
    proposals = output / "proposals.json"
    save(proposals, {"manifest_sha256": MANIFEST_SHA, "detector": detector.metadata, "recognizer_sha256": RECOGNIZER_SHA,
                     "edges": EDGES, "candidate_limit": SHORTLIST, "gold_or_outcomes_in_prediction": False,
                     "gpu_requests": 0, "rules": RULES, "rows": rows})
    paths = (proposals, MANIFEST, Path(__file__).resolve(), Path(locator.__file__).resolve())
    save(output / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in paths]})
    print(proposals, flush=True)


def score(output):
    path = output / "report.json"
    if path.exists():
        raise FileExistsError(f"Preserving the existing report at {path}")
    freeze = verify_freeze(output)
    historical = read(QUALITY)
    if historical["audit"]["manifest_sha256"] != MANIFEST_SHA:
        raise ValueError("Historical pilot and CPU predictions bind distinct photo manifests")
    targets = {row["id"]: row["bbox_normalized_xyxy"] for row in read(MANIFEST)["items"]}
    repairs = {row["id"] for row in historical["quality"]["rows"]
               if row["consensus"]["context_sourcecrop"] > row["consensus"]["question_uniform118"]}
    if len(repairs) != 10:
        raise ValueError("Expected ten historical oracle improvements")
    selected = ("stock_384", "geometric", "disagreement")
    scored = []
    for row in read(output / "proposals.json")["rows"]:
        uid = row["id"]
        def usable(box):
            coverage, height = reach(box, targets[uid], row["image_wh"])
            return coverage >= MIN_COVERAGE and height >= MIN_PROJECTED_HEIGHT
        scored.append({"id": uid, "historical_repair": uid in repairs,
                       "forwarded": {method: row[method] is not None for method in selected},
                       "usable": {**{method: usable(row[method]) for method in selected},
                                  "pool": any(map(usable, row["candidate_pool"])),
                                  "shortlist": any(usable(item["roi"]) for item in row["ocr_shortlist"])},
                       "cpu_ms": row["cpu_ms"]})
    summary = {}
    for name, rows in (("all", scored), ("historical_repairs", [row for row in scored if row["historical_repair"]])):
        summary[name] = {"n": len(rows),
                         "forwarded": {method: sum(row["forwarded"][method] for row in rows) for method in selected},
                         "usable": {method: sum(row["usable"][method] for row in rows) for method in (*selected, "pool", "shortlist")},
                         "cpu_ms": {method: {"median": float(np.median(timing)), "p95": float(np.quantile(timing, .95))}
                                    for method in selected if (timing := [row["cpu_ms"][method] for row in rows])}}
    passes = (summary["historical_repairs"]["usable"]["shortlist"] >= RULES["proposal_repairs_min"]
              and summary["historical_repairs"]["usable"]["disagreement"] >= RULES["usable_selected_repairs_min"]
              and summary["all"]["cpu_ms"]["disagreement"]["median"] < RULES["median_cpu_ms_max"])
    save(path, {"prediction_freeze_sha256": freeze, "historical_quality_sha256": sha(QUALITY), "exposure": "development_56",
                "new_qa_requests": 0, "gate_passed": passes, "rules": RULES, "target_coverage_min": MIN_COVERAGE,
                "target_projected_height_min": MIN_PROJECTED_HEIGHT, "summary": summary, "rows": scored})
    print(summary, passes, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("propose", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (propose if args.command == "propose" else score)(args.output.resolve())
