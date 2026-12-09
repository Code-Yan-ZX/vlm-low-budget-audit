"""Locate an original InfoVQA field using only its native 70-token raster and question."""

from argparse import ArgumentParser
from collections import Counter
from decimal import Decimal
from math import log1p, sqrt
from pathlib import Path
import re
from shutil import copy2
from time import perf_counter

import numpy as np

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_locator_cpu as predecessor
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = predecessor.ROOT
OUT = ROOT / "cpu_infovqa_native70_field_locator_20261203"
PANEL = (
    (
        "initial4",
        "infovqa_unasked_percentage_author_dose_qwen3_20261203",
        4,
        "a3ca75b15cee992b6b0ccce26d86f312342e2a7529d3ca6c0750598e33502031",
        "cpu_infovqa_unasked_percentage_distractor_intake86_20261203",
        "e234a9bb518a7e57027e024c7376d38ff8da0f785a57938d216a36d6d5d86954",
    ),
    (
        "followup9",
        "infovqa_unasked_percentage_followup24_author_dose_qwen3_20261203",
        9,
        "a426946c729552c77fd0a816fb3884d9e48b6bf5917d63471ddd2c8e73756ad0",
        "cpu_infovqa_unasked_percentage_followup24_intake86_20261203",
        "0a03ecd1321fe69ea07e66f997dbd5be52ca65ca6655d27bb0fd864b1914d7b1",
    ),
)
LOCATOR_MODEL = predecessor.locator.MODEL_PATH
LEGACY_REPORT = predecessor.OUT / "report.json"
NUM = re.compile(r"(?P<num>\d{1,3}(?:\.\d+)?)\s*(?P<pct>%)?")
PERCENT_SPAN = re.compile(
    r"(?<![\w.\d])(?P<num>\d{1,3}(?:\.\d+)?)\s*(?P<pct>%)(?![\w.\d])"
)
STOPS = predecessor.STOPS | set(
    "percentage percent according chart figure infographic numbers number people survey".split()
)
LOW, REAL, SHAM = ("anchor_low", "digit_real", "digit_sham")
METHODS = ("question_geometry", "recognition_confidence")


def frozen_metadata(folder, digest, name):
    freeze = folder / "freeze.json"
    if sha(freeze) != digest:
        raise ValueError(f"The registered input set changed: {folder}")
    path = folder / name
    file_rows = {row["path"]: row for row in read(freeze)["files"]}
    if file_rows[str(path)]["sha256"] != sha(path):
        raise ValueError(f"The registered metadata file changed: {path}")
    return read(path), (path, freeze)


def public_inputs(out):
    rows, deps = [], set()
    for label, run, n, digest, _, _ in PANEL:
        manifest, files = frozen_metadata(ROOT / run, digest, "manifest.json")
        deps.update(files)
        original = [
            r
            for r in manifest["items"]
            if r["dose_eighths"] == 0 and r["image_order"] == "as_registered"
        ]
        if len(original) != n or len({r["parent"] for r in original}) != n:
            raise ValueError(
                "Use all originally admitted sources with no outcome-based exclusions"
            )
        prefix = {}
        for row in manifest["items"]:
            key = row["parent"]
            whole = row["arms"][LOW]["views"][0]
            identity = (row["question"], row["original_question_id"], whole)
            if prefix.setdefault(key, identity) != identity or any(
                row["arms"][arm]["views"][0] != whole for arm in (REAL, SHAM)
            ):
                raise ValueError(
                    "A registered arm, order or dose changed the original whole raster or verbatim question"
                )
        for row in original:
            whole = row["arms"][LOW]["views"][0]
            file = Path(whole["path"])
            if (
                sha(file) != whole["sha256"]
                or file.name != "whole70.png"
                or int(np.prod(whole["wh"])) != 70 * 32 * 32
            ):
                raise ValueError(
                    "Require the exact native 70-token whole source, with no larger source or local crop reads"
                )
            rows.append(
                {
                    "parent": row["parent"],
                    "original_question_id": row["original_question_id"],
                    "question": row["question"],
                    "cohort": label,
                    "native_whole70": whole,
                }
            )
            deps.add(file)
    if len(rows) != 13 or len({row["parent"] for row in rows}) != 13:
        raise ValueError("Admitted samples must have 13 independent chart parents")
    stage = out / "inputs"
    stage.mkdir(parents=True, exist_ok=False)
    path = stage / "question_and_native_pixels_only.json"
    save(
        path,
        {
            "scope": "Verbatim authors' questions and exact 70-token whole RGB only. No author OCR or answer "
            "aliases, local crops, target/rival boxes, raw rasters, or QA logs enter the selector.",
            "rows": rows,
        },
    )
    code = Path(copy2(__file__, stage / Path(__file__).name))
    deps.update((path, code, LEGACY_REPORT))
    save(stage / "freeze.json", {"files": [pin(p) for p in sorted(deps)]})
    print(verify_freeze(stage), len(rows), flush=True)


def terms(text):
    tokens = set()
    for token in predecessor.tokens(text):
        if token not in STOPS and token.isalpha() and len(token) >= 3:
            tokens.add(token.removesuffix("s") if len(token) >= 5 else token)
    return tokens


def numeric(text):
    literal = predecessor.normalize(text).strip()
    matches = list(PERCENT_SPAN.finditer(literal))
    if (match := NUM.fullmatch(literal)) is None:
        if len(matches) != 1:
            return None
        match = matches[0]
    value = Decimal(match["num"])
    if not 0 <= value <= 100:
        return None
    return str(value.normalize()), bool(match["pct"])


def spatial(label, digit):
    a, b = label["bbox"], digit["bbox"]
    ax, ay = predecessor.center(a)
    bx, by = predecessor.center(b)
    h = max((a[3] - a[1] + b[3] - b[1]) / 2, 1)
    dx, dy = max(0, a[0] - b[2], b[0] - a[2]) / h, max(0, a[1] - b[3], b[1] - a[3]) / h
    row = abs(ay - by) / h + dx / 3
    col = abs(ax - bx) / max(h, min(a[2] - a[0], 4 * h)) + dy / 3
    distance = min(row, col)
    return 1 / (1 + distance) if distance <= 5 else 0


def rank_regions(observations, question):
    query = terms(question)
    words = {row["id"]: terms(row["text"]) for row in observations}
    frequency = Counter(term for entries in words.values() for term in entries)
    anchors = []
    for row in observations:
        local = words[row["id"]]
        overlap = query & local
        if not overlap or numeric(row["text"]) is not None:
            continue
        score = sum(log1p(len(words) / frequency[term]) for term in overlap) / sqrt(
            len(local)
        )
        anchors.append((row, score * row["recognition_confidence"], sorted(overlap)))
    all_numeric = []
    for row in observations:
        value = numeric(row["text"])
        if value is None:
            continue
        surrounding = [
            (score * spatial(anchor, row), anchor["id"], overlap)
            for anchor, score, overlap in anchors
        ]
        strength, label_id, matched = max(surrounding, default=(0, -1, []))
        base = row["recognition_confidence"] + 0.15 * value[1]
        all_numeric.append(
            {
                **row,
                "number": value[0],
                "percent_symbol_present": value[1],
                "simple_score": base,
                "lexical_geometry_score": strength,
                "matched_question_terms": matched if strength else [],
                "nearby_anchor_id": label_id if strength else None,
            }
        )
    return {
        key: [r["id"] for r in sorted(all_numeric, key=priority)]
        for key, priority in (
            (
                "question_geometry",
                lambda r: (-r["lexical_geometry_score"], -r["simple_score"], r["id"]),
            ),
            (
                "recognition_confidence",
                lambda r: (-r["simple_score"], -r["detector_score"], r["id"]),
            ),
        )
    }, all_numeric


def predict_one(row, detector, reader):
    start = perf_counter()
    image = read_rgb(row["native_whole70"])
    decoded = perf_counter()
    detected = predecessor.components(detector, image, image, image.size, (0, 0))
    proposals = perf_counter()
    spans = []
    for idx, box in enumerate(detected[: predecessor.MAX_SPANS]):
        witness = predecessor.ocr.witness.transcribe(*reader, image.crop(box["bbox"]))
        spans.append(
            {
                **box,
                "id": idx,
                "text": witness["text"].strip(),
                "recognition_confidence": witness["mean_ctc_confidence"] or 0.0,
            }
        )
    transcribed = perf_counter()
    rankings, numbers = rank_regions(spans, row["question"])
    ranked = perf_counter()
    return {
        "parent": row["parent"],
        "original_question_id": row["original_question_id"],
        "cohort": row["cohort"],
        "native_wh": list(image.size),
        "question": row["question"],
        "all_detector_proposals": detected,
        "spans": spans,
        "numeric_regions": numbers,
        "rankings": rankings,
        "timings_ms": {
            key: 1000 * value
            for key, value in (
                ("decode_verify", decoded - start),
                ("detector", proposals - decoded),
                ("ocr", transcribed - proposals),
                ("rank", ranked - transcribed),
                ("total", ranked - start),
            )
        },
    }


def predict(out):
    inputs = out / "inputs"
    input_digest = verify_freeze(inputs)
    if sha(Path(__file__)) != sha(inputs / Path(__file__).name):
        raise ValueError("Use the frozen code before reading any private geometry")
    data = read(inputs / "question_and_native_pixels_only.json")["rows"]
    if len(data) != 13 or any(
        set(row)
        != {"parent", "original_question_id", "question", "cohort", "native_whole70"}
        for row in data
    ):
        raise ValueError(
            "Only the exact preregistered question and 70-token pixels may enter the locator"
        )
    stage = out / "prediction"
    stage.mkdir(exist_ok=False)
    detector = predecessor.locator.Locator()
    model, deps = predecessor.ocr.model_files()
    reader = predecessor.ocr.recognizer(model)
    # Warm the pinned detector and recognizer before the one measured request per parent.
    warmup = predict_one(data[0], detector, reader)
    output = [predict_one(row, detector, reader) for row in data]
    path = stage / "predictions.json"
    save(
        path,
        {
            "scope": "One warm CPU measured request per chart. Exact native whole70 in, source boxes never read until scoring.",
            "input_freeze_sha256": input_digest,
            "detector_metadata": detector.metadata,
            "detector_cap_for_ocr": predecessor.MAX_SPANS,
            "warmup_ms": warmup["timings_ms"]["total"],
            "model_outcome_reads": 0,
            "gpu_requests": 0,
            "results": output,
        },
    )
    files = {
        path,
        inputs / "freeze.json",
        Path(__file__),
        Path(predecessor.__file__),
        LOCATOR_MODEL,
        Path(predecessor.locator.__file__),
        *deps,
    }
    save(stage / "freeze.json", {"files": [pin(p) for p in sorted(files)]})
    print(
        verify_freeze(stage),
        sum(bool(row["numeric_regions"]) for row in output),
        flush=True,
    )


def field_locations(roster, permitted):
    cases = {}
    for row in roster:
        if row["parent"] not in permitted:
            continue
        whole = row["context70"]
        frame = row["identity"]["image_size"]
        scale = [
            fitted / source
            for fitted, source in zip(whole["fitted_wh"], frame, strict=True)
        ]
        fields = {}
        for role in ("target", "competitor"):
            word = row[role]["value"]
            x, y, w, h = word["bbox"]
            box = [
                p * scale[i % 2] + whole["origin_xy"][i % 2]
                for i, p in enumerate((x, y, x + w, y + h))
            ]
            fields[role] = {"bbox": box, "number": numeric(word["text"])[0]}
        cases[row["parent"]] = {
            "original_question_id": row["question_id"],
            "question": row["question"],
            "native_wh": whole["canvas_wh"],
            "fields": fields,
        }
    return cases


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def label_region(proposal, references):
    box = proposal["bbox"]
    covered = [
        name
        for name, entry in references.items()
        if predecessor.coverage(box, entry["bbox"]) >= 0.7
    ]
    if len(covered) == 2:
        return "both_composite"
    if not covered:
        return "other"
    label = covered[0]
    truth = references[label]["bbox"]
    x, y = predecessor.center(truth)
    if area(box) > 5 * area(truth) or not (
        box[0] <= x <= box[2] and box[1] <= y <= box[3]
    ):
        return "coarse_" + label
    return label


def evaluate(row, reference):
    if any(
        row[key] != reference[key]
        for key in ("original_question_id", "question", "native_wh")
    ):
        raise ValueError(
            "Public input and downstream scoring geometry do not bind the same original query"
        )
    truth = reference["fields"]
    detected = [
        label_region(proposal, truth) for proposal in row["all_detector_proposals"]
    ]
    candidate = {
        r["id"]: {**r, "source_region": label_region(r, truth)}
        for r in row["numeric_regions"]
    }
    ranked = {}
    for name in METHODS:
        order = [candidate[i] for i in row["rankings"][name]]
        top = order[0] if order else None
        role = top["source_region"] if top else "abstain"
        ranked[name] = {
            "top1_location": role,
            "has_target_in_top3": any(
                r["source_region"] == "target" for r in order[:3]
            ),
            "top1_location_and_correct_coefficient": bool(
                top and role in truth and top["number"] == truth[role]["number"]
            ),
            "top1": top,
        }
    return {
        "parent": row["parent"],
        "cohort": row["cohort"],
        "references": truth,
        "geometric_detector_ceiling": {role: role in detected for role in truth},
        "coverage_only_detector_ceiling": {
            role: role in detected
            or "coarse_" + role in detected
            or "both_composite" in detected
            for role in truth
        },
        "numeric_candidate_ceiling": {
            role: any(c["source_region"] == role for c in candidate.values())
            for role in truth
        },
        "exact_coefficient_and_geometric_ceiling": {
            role: any(
                c["source_region"] == role and c["number"] == t["number"]
                for c in candidate.values()
            )
            for role, t in truth.items()
        },
        "uniform_expected_target_top1": sum(
            c["source_region"] == "target" for c in candidate.values()
        )
        / max(1, len(candidate)),
        "candidates_by_location": dict(
            Counter(c["source_region"] for c in candidate.values())
        ),
        "candidate_count": len(candidate),
        "ranked": ranked,
        "timings_ms": row["timings_ms"],
    }


def summarize(rows):
    locations = {
        name: dict(Counter(r["ranked"][name]["top1_location"] for r in rows))
        for name in METHODS
    }
    ceilings = {
        key: {
            role: sum(row[key][role] for row in rows)
            for role in ("target", "competitor")
        }
        for key in (
            "geometric_detector_ceiling",
            "coverage_only_detector_ceiling",
            "numeric_candidate_ceiling",
            "exact_coefficient_and_geometric_ceiling",
        )
    }
    return {
        "parents": len(rows),
        "top1_location_counts": locations,
        "ceilings": ceilings,
        "target_at_top3_counts": {
            name: sum(r["ranked"][name]["has_target_in_top3"] for r in rows)
            for name in METHODS
        },
        "uniform_random_expected_target_count": sum(
            row["uniform_expected_target_top1"] for row in rows
        ),
        "median_p95_cpu_ms": {
            key: np.quantile(
                [row["timings_ms"][key] for row in rows], [0.5, 0.95]
            ).tolist()
            for key in rows[0]["timings_ms"]
        },
    }


def score(out):
    stage = out / "prediction"
    predictions_pin = verify_freeze(stage)
    predictions = read(stage / "predictions.json")["results"]
    answers, deps = {}, {stage / "freeze.json", Path(__file__)}
    for label, _, _, _, name, digest in PANEL:
        roster, pinned = frozen_metadata(ROOT / name, digest, "roster.json")
        deps.update(pinned)
        answers.update(
            field_locations(
                roster["items"],
                {row["parent"] for row in predictions if row["cohort"] == label},
            )
        )
    if len(answers) != len(predictions):
        raise ValueError(
            "Private field coordinates could not be matched for every frozen public prediction"
        )
    rows = [evaluate(row, answers[row["parent"]]) for row in predictions]
    target = out / "report.json"
    if target.exists():
        raise FileExistsError(target)
    save(
        target,
        {
            "scope": "Prospective deterministic locator ranking on these fixed admitted InfoVQA charts. Coverage-only "
            "requires ≥0.70 projected word-box recall. Tight matching additionally requires center capture, "
            "≤5x area and no simultaneous rival overlap.",
            "prediction_freeze_sha256": predictions_pin,
            "prior": "The TAT-DQA sheet locator also read the original "
            "raster for transcription; this assay reads only already available native 70-token pixels and checks "
            "number crops on public charts instead of same-crop labels and digits.",
            "summaries": {
                "all13": summarize(rows),
                **{
                    label: summarize([r for r in rows if r["cohort"] == label])
                    for label, *_ in PANEL
                },
            },
            "model_outcomes_read": 0,
            "gpu_requests": 0,
            "rows": rows,
        },
    )
    deps.add(target)
    save(out / "freeze.json", {"files": [pin(p) for p in sorted(deps)]})
    print(verify_freeze(out), summarize(rows), flush=True)


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, default=OUT)
    steps = args.add_mutually_exclusive_group(required=True)
    for action in ("public-inputs", "predict", "score"):
        steps.add_argument(f"--{action}", action="store_true")
    cfg = args.parse_args()
    action = public_inputs if cfg.public_inputs else predict if cfg.predict else score
    action(cfg.out.resolve())


if __name__ == "__main__":
    main()
