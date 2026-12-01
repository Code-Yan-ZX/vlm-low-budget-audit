"""Independently recompute published HAWK results from the completed journal."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import fmean
import unicodedata

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha

from .protocol import ARMS, CALIBRATION_SCALES, DIRECT, LATENCY_TOLERANCE, expected, inspect_manifest


def equal_score(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-9)


def size_of(grid):
    return grid[2] * 14, grid[1] * 14


def raster_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def raster_hashes(item, entries):
    """Rebuild received pixels without importing the processor or runner."""
    with Image.open(item["image_path"]) as source:
        if source.mode == "RGBA":
            rgb = Image.new("RGB", source.size, (255, 255, 255))
            rgb.paste(source, mask=source.getchannel("A"))
        else:
            rgb = source.convert("RGB")
    resample = Image.Resampling.BICUBIC
    low = rgb.resize(size_of(item["A_grid"]), resample=resample)
    low_hash = raster_hash(low)
    rasters = {
        "low": low_hash,
        "up": raster_hash(low.resize(size_of(item["C_grid"]), resample=resample)),
        "high": raster_hash(rgb.resize(size_of(item["C_grid"]), resample=resample)),
    }
    other = {}
    for outer_arm, grid, metadata in entries:
        arm = outer_arm
        if arm in ("hawk_up", "uniform_up", "dense_up"):
            expected_low, expected_delivered = rasters["low"], rasters["up"]
        elif arm == DIRECT:
            expected_low = expected_delivered = rasters["low"]
        elif arm in (*ARMS, "dense_hd"):
            expected_low, expected_delivered = None, rasters["high"]
        else:
            shape = size_of(grid)
            if shape not in other:
                other[shape] = raster_hash(rgb.resize(shape, resample=resample))
            expected_low, expected_delivered = None, other[shape]
        if (metadata["low_rgb_sha256"], metadata["delivered_rgb_sha256"]) != (expected_low, expected_delivered):
            raise ValueError(f"Independent RGB differs from delivered model input {item['id']}/{arm}")
    return len(entries)


def exact_field(text):
    stripped = unicodedata.normalize("NFKC", text).casefold().strip()
    return " ".join(stripped.rstrip(".!?").split())


def consensus(raw_answer, votes, normalize):
    normalized = normalize(raw_answer)
    count = sum(normalize(vote) == normalized for vote in votes)
    return min(1, .3 * count)


def audit(run, analysis_dir=None):
    analysis_dir = analysis_dir or run / "analysis"
    items, _, _ = inspect_manifest(run)
    references = read(run / "data/references.json")
    targets = read(run / "data/targets_private.json")["targets"]
    published = read(analysis_dir / "report.json")
    choice = read(run / "data/latency_choice.json")
    if published["status"] != "complete":
        raise ValueError("Independent audit expects the completed report")
    score_path = analysis_dir / "scores.jsonl"
    with score_path.open(encoding="utf-8") as stream:
        score_rows = [json.loads(line) for line in stream]
    reported_scores = {r["id"]: r for r in score_rows}
    expected_labels = {uid for uid, item in items.items() if item["group"] != "calibration"}
    if len(reported_scores) != len(score_rows) or reported_scores.keys() != expected_labels:
        raise ValueError("Published per-question roster differs from the declared panel")
    normalize = official_metrics().namespace["process_answer"]
    scored = defaultdict(dict)
    raster_checks = defaultdict(list)
    native = defaultdict(dict)
    times = defaultdict(lambda: defaultdict(list))
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempt_counts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        joined = db.execute(
            "SELECT COUNT(*) FROM records r WHERE EXISTS (SELECT 1 FROM attempts a "
            "WHERE a.kind=r.kind AND a.id=r.id AND a.arm=r.arm AND a.repeat=r.repeat AND a.cap=r.cap "
            "AND a.status='qualified' AND a.payload_json=r.payload_json)"
        ).fetchone()[0]
        if (db.execute("PRAGMA quick_check").fetchone() != ("ok",)
                or counts != expected(latency_confirmed=choice["confirmed"]) or counts != published["journal_counts"]
                or joined != sum(counts.values()) or attempt_counts.get("qualified") != joined
                or attempt_counts.get("started", 0) or attempt_counts != published["attempts"]):
            raise ValueError("Completed journal counts or qualified-attempt provenance differs")
        for kind, uid, dataset, parent, arm, repeat, cap, value in db.execute(
                "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records"):
            item = items[uid]
            payload = json.loads(value)
            grid, = payload["image_grid_thw"]
            view = payload["same_pixel_view"]
            n = math.prod(grid) // 4
            k = (n + 4) // 5 if arm in ARMS else n
            if ((dataset, parent, payload["prompt"]) != (item["dataset"], item["parent"], item["prompt"])
                    or n != payload["initial_visual_tokens"] or k != payload["actual_keep_tokens"]
                    or view["vision_calls"] != 1 or view["delivered_size"] != list(size_of(grid))):
                raise ValueError(f"Request identity or N/K drift: {kind}/{uid}/{arm}")
            raster_checks[uid].append((arm, grid, view))
            if arm in (*ARMS, DIRECT):
                native[kind, uid, repeat][arm] = (grid, n, k, payload["input_ids_sha256"],
                                                  payload["keep_indices_sha256"], view)
            if kind in ("calibration", "timing"):
                if cap != 16 or len(payload["output_token_ids"]) != 16 or payload["resource"]["resource_competed"]:
                    raise ValueError(f"Invalid fixed timing: {kind}/{uid}/{arm}")
                times[kind][arm].append(payload["elapsed_ms"])
            if kind != "qa":
                continue
            raw = payload["text"]
            label = targets[uid]
            if item["group"] == "edit":
                score = float(exact_field(raw) == exact_field(label["exact_answer"]))
            else:
                score = consensus(raw, label["answers"], normalize)
            published_row = reported_scores[uid]
            if (not equal_score(score, published_row["scores"][arm]) or published_row["arms"][arm]["prediction"] != raw
                    or published_row["arms"][arm]["output_token_ids"] != payload["output_token_ids"]):
                raise ValueError(f"Published score or generated answer differs: {uid}/{arm}")
            if item["group"] == "historical":
                prior = references[uid]["dense_up"]
                if prior is not None and prior["resized_input_rgb_sha256"] != view["delivered_rgb_sha256"]:
                    raise ValueError(f"Historic dense same-pixel view mismatch: {uid}")
            scored[uid][arm] = score

    checked_pairs = 0
    for identity, block in native.items():
        if not all(arm in block for arm in ARMS):
            continue
        rows = [block[arm] for arm in ARMS]
        if (any(row[:4] != rows[0][:4] for row in rows)
                or rows[2][4] != rows[3][4]
                or rows[0][5]["delivered_rgb_sha256"] != rows[2][5]["delivered_rgb_sha256"]
                or rows[1][5]["delivered_rgb_sha256"] != rows[3][5]["delivered_rgb_sha256"]
                or rows[1][5]["low_rgb_sha256"] != rows[3][5]["low_rgb_sha256"]
                or (DIRECT in block and rows[1][5]["low_rgb_sha256"] != block[DIRECT][5]["delivered_rgb_sha256"])):
            raise ValueError(f"Unmatched decoded interface for {identity}")
        checked_pairs += 1

    if any(set(scored[uid]) != set(row["scores"]) for uid, row in reported_scores.items()):
        raise ValueError("Published arm roster differs from the journal")
    historical = Counter("full" if s["hawk_up"] == 1 else "zero" if s["hawk_up"] == 0 else "partial"
                         for uid, s in scored.items() if items[uid]["group"] == "historical")
    if any(historical[bucket] != count for bucket, count in published["historical"]["hawk_up_zero_partial_full"].items()):
        raise ValueError("Historical summary differs from recomputed scores")
    fresh = [s for uid, s in scored.items() if items[uid]["group"] == "fresh"]
    interaction = 100 * fmean(s["hawk_hd"] - s["hawk_up"] - s["uniform_hd"] + s["uniform_up"] for s in fresh)
    means = {arm: 100 * fmean(s[arm] for s in fresh) for arm in fresh[0]}
    if not equal_score(interaction, published["fresh"]["continuous_contrasts"]["raster_by_selector_interaction"]["delta_pp"]):
        raise ValueError("Primary interaction differs from independently recomputed scores")
    if any(not equal_score(score, published["fresh"]["mean_score_pct"][arm]) for arm, score in means.items()):
        raise ValueError("Fresh mean score differs from independently recomputed scores")
    edited = defaultdict(list)
    for uid, scores in scored.items():
        if items[uid]["group"] == "edit":
            edited[items[uid]["family_id"]].append(scores)
    edit_full = {arm: sum(all(row[arm] == 1 for row in family) for family in edited.values()) for arm in ARMS}
    if any(count != published["edits"]["by_arm"][arm]["all_correct"] for arm, count in edit_full.items()):
        raise ValueError("Edited family success differs from independently recomputed scores")
    means_timing = {arm: fmean(values) for arm, values in times["timing"].items()}
    ratio = means_timing["scaled"] / means_timing["hawk_hd"]
    calibration = {arm: fmean(values) for arm, values in times["calibration"].items()}
    candidate = min(CALIBRATION_SCALES, key=lambda arm: (abs(calibration[arm] / calibration["hawk_hd"] - 1), arm))
    if (any(not equal_score(ms, published["timing"]["arms"][arm]["mean_ms"]) for arm, ms in means_timing.items())
            or candidate != choice["candidate_calibration"] or not equal_score(ratio, choice["heldout_ratio"])
            or (abs(ratio - 1) <= LATENCY_TOLERANCE) != choice["confirmed"]):
        raise ValueError("Calibrated ratio, held-out eligibility, or published timing differs")
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = sum(pool.map(lambda uid: raster_hashes(items[uid], raster_checks[uid]), raster_checks))
    if checks != sum(counts.values()):
        raise ValueError("Raster audit did not cover every accepted request")
    return {"passed": True, "counts": counts, "attempts": attempt_counts, "raster_checks": checks,
            "matched_interfaces": checked_pairs, "scored_questions": len(scored), "scored_requests": counts["qa"],
            "historical_hawk_up": dict(historical), "fresh_scores_pct": means, "interaction_pp": interaction,
            "edit_all_correct": edit_full, "timing_ms": means_timing, "heldout_ratio": ratio,
            "report_sha256": sha(analysis_dir / "report.json"), "scores_sha256": sha(score_path)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, help="Read reports from a separate analysis version")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = audit(run, args.analysis_dir)
    save(run / "independent_audit/completion.json", result)
    print(f"Independent audit passed for {result['scored_requests']} answers and {result['raster_checks']} rasters")


if __name__ == "__main__":
    main()
