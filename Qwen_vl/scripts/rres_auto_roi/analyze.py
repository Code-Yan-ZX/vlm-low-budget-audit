"""Read-only evaluation of single-pass automatic ROI warping on TextVQA."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics


FRESH, VAL = "fresh", "val"
NATIVE, AUTO, KNOWN, UNIFORM = "native", "auto", "known_box", "uniform118"
ARMS = {FRESH: (NATIVE, AUTO, KNOWN, UNIFORM), VAL: (NATIVE, AUTO, UNIFORM)}
LIVE_QA_ARMS = {FRESH: ARMS[FRESH], VAL: (AUTO,)}
CONTRASTS = {FRESH: ((AUTO, NATIVE), (AUTO, UNIFORM), (KNOWN, AUTO), (KNOWN, NATIVE), (UNIFORM, NATIVE)),
             VAL: ((AUTO, NATIVE), (AUTO, UNIFORM), (UNIFORM, NATIVE))}
NAMES = {NATIVE: "原生 R-res", AUTO: "自动定位", KNOWN: "已知框", UNIFORM: "整图 +18%"}
COUNTS = {FRESH: 256, VAL: 5000}
TIMING_COUNTS = {FRESH: 16, VAL: 24}
EPS = 1e-10
DRAWS = 20_000
SEED = 20261126
REPEATS = (0, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def exact(value):
    # Same literal normalization as the frozen foveated-canvas diagnostic.
    return " ".join(unicodedata.normalize("NFKC", value).casefold().strip().rstrip(".!?").split())


def box_area(box):
    x0, y0, x1, y1 = box
    require(0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, f"Invalid normalized ROI {box}")
    return (x1 - x0) * (y1 - y0)


def overlap(pred, target):
    target_area = box_area(target)
    if pred is None:
        return {"iou": 0.0, "target_fraction": 0.0}
    pred_area = box_area(pred)
    x = max(0.0, min(pred[2], target[2]) - max(pred[0], target[0]))
    y = max(0.0, min(pred[3], target[3]) - max(pred[1], target[1]))
    intersection = x * y
    return {"iou": intersection / (pred_area + target_area - intersection),
            "target_fraction": intersection / target_area}


def read_panel(run, counts, timing_counts):
    manifest = load(run / "manifest.json")
    items = {row["id"]: row for row in manifest["items"]}
    targets = load(run / "targets_private.json")["targets"]
    history = load(run / "references.json")
    require(len(items) == len(manifest["items"]) and items.keys() == targets.keys(),
            "The frozen roster has duplicate IDs or target mismatches")
    roles = {role: [uid for uid, item in items.items() if item["role"] == role] for role in COUNTS}
    require(sum(map(len, roles.values())) == len(items) and {role: len(ids) for role, ids in roles.items()} == counts,
            "Unexpected fresh or VAL roster size")
    parents = {role: {items[uid]["parent"] for uid in ids} for role, ids in roles.items()}
    require(len(parents[FRESH]) == counts[FRESH] and not parents[FRESH] & parents[VAL],
            "Fresh parent reuse or overlap with VAL")
    require(set(roles[VAL]) == history.keys(), "Published native/+18 reference IDs do not match the VAL roster")
    for role, ids in roles.items():
        timing = manifest["timing"][role]
        require(len(timing) == len(set(timing)) == len({items[uid]["parent"] for uid in timing}) == timing_counts[role]
                and set(timing) <= set(ids), f"Timing roster is not parent-unique in {role}")
        gates = manifest["gates"][role]
        require(len(gates) == len(set(gates)) == 2 and set(gates) <= set(ids), f"Wrong GPU gate roster in {role}")
    for uid, item in items.items():
        target = targets[uid]
        require(len(target["answers"]) == 10 and all(isinstance(vote, str) for vote in target["answers"]),
                f"Invalid original TextVQA votes for {uid}")
        if item["role"] == FRESH:
            box_area(item["known_roi"])
            require(exact(target["gold_text"]), f"Missing known field for {uid}")
        else:
            require("known_roi" not in item, f"VAL inference item contains a grounded answer box for {uid}")
    return manifest, items, roles, targets, history


def receipt(row):
    view = row["view"]
    return view["rgb_sha256"], view["delivered_wh"], view["plan"], view["locator"]


def snapped_roi(box, wh):
    width, height = (side // 28 for side in wh)
    result = []
    for idx, (coordinate, cells) in enumerate(zip(box, (width, height, width, height), strict=True)):
        boundary = math.floor(coordinate * cells + 1e-9) if idx < 2 else math.ceil(coordinate * cells - 1e-9)
        result.append(boundary / cells)
    return result


def validate_request(key, row, item):
    kind, uid, dataset, parent, arm, repeat, cap = key
    require(uid == row["id"] == item["id"] and dataset == row["dataset"] == item["dataset"]
            and parent == row["parent"] == item["parent"] and row["role"] == item["role"]
            and arm == row["arm"] and repeat == row["repeat"], f"Raw request identity mismatch {kind}/{uid}/{arm}")
    require(row["status"] == "complete" and not row.get("deadline_exceeded_on_return")
            and not row.get("budget_interrupted") and all(row["runtime_integrity"].values())
            and bool(row["runtime_integrity"]) and row["vision_calls"] == 1,
            f"Unexpected generation path or ViT count {kind}/{uid}/{arm}")
    require(row["prompt"] == item["prompt"] and row["kept_prompt_tokens"] == row["original_prompt_tokens"],
            f"Prompt or unpruned prefix differs for {uid}/{arm}")
    raster = "C" if arm == UNIFORM else "A"
    grid = item[f"{raster}_grid"]
    k = item[f"{raster}_tokens"]
    t, height, width = grid
    rgb, wh, plan, locator = receipt(row)
    require(t == 1 and row["image_grid_thw"] == [grid] and row["initial_visual_tokens"] == row["actual_keep_tokens"] == k
            and row["pixel_values_shape"][0] == 4 * k == t * height * width and wh == [14 * width, 14 * height]
            and row["min_pixels"] == row["max_pixels"] == item[f"{raster}_pixels"],
            f"Input geometry does not match the frozen {raster} plan for {uid}/{arm}")
    require(isinstance(row["text"], str) and 0 < len(row["output_token_ids"]) == row["generated_tokens"] <= cap,
            f"Missing raw answer or token stream {uid}/{arm}")
    forced = kind in ("timing", "warmup", "gate")
    require(cap == (16 if forced else 2048), f"Unexpected output budget {kind}/{uid}/{arm}")
    require(row["force_length"] is forced and (not forced or
            cap == row["generated_tokens"] == 16 and not row["resource"]["resource_competed"]),
            f"Unqualified natural/fixed-length return {kind}/{uid}/{arm}")
    if arm in (NATIVE, UNIFORM):
        require(plan is None and locator is None and rgb == item["expected_rgb_sha256"][raster],
                f"Stock comparison arm changed its pixels {uid}/{arm}")
    elif arm == AUTO:
        require(isinstance(locator, dict) and math.isfinite(locator["elapsed_ms"]) and locator["elapsed_ms"] >= 0,
                f"Invalid locator accounting {uid}/{arm}")
        roi = locator["roi"]
        if roi is None:
            require(plan is None and rgb == item["expected_rgb_sha256"]["A"], f"Auto fallback changed native pixels {uid}")
        else:
            box_area(roi)
            require(plan and plan["source_box"] == snapped_roi(roi, wh),
                    f"Auto warp did not use the snapped reported box {uid}")
    elif arm == KNOWN:
        require(locator is None and plan and plan["source_box"] == snapped_roi(item["known_roi"], wh),
                f"Known-box arm did not use the frozen OCR reference {uid}")
    elif arm == "identity":
        require(rgb == item["expected_rgb_sha256"]["A"], f"Identity changed the source pixels {uid}")
    else:
        raise ValueError(f"Unexpected arm {arm}")


def read_ledger(run, manifest, items):
    location = (run / "requests.sqlite").as_uri()
    qa, timing, gates, replays = {}, {}, {}, {}
    warmups = set()
    counts = Counter()
    with closing(sqlite3.connect(location + "?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA quick_check").fetchone() == ("ok",), "SQLite integrity check failed")
        attempts = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        unmatched = db.execute("""
            SELECT COUNT(*) FROM records r LEFT JOIN attempts a ON
            a.kind=r.kind AND a.id=r.id AND a.arm=r.arm AND a.repeat=r.repeat AND a.cap=r.cap
            AND a.status='qualified' AND a.payload_json=r.payload_json
            WHERE a.attempt_id IS NULL
        """).fetchone()[0]
        require(not unmatched, "Qualified payloads do not match their raw attempts")
        for entry in db.execute("SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records"):
            kind, uid, dataset, parent, arm, repeat, cap, payload = entry
            item = items[uid]
            role = item["role"]
            row = json.loads(payload)
            validate_request(entry[:-1], row, item)
            counts[kind] += 1
            if kind == "qa":
                require(repeat == 0 and (uid, arm) not in qa, f"Duplicate natural QA {uid}/{arm}")
                qa[uid, arm] = row
            elif kind == "timing":
                require((uid, arm, repeat) not in timing, f"Duplicate fixed timing {uid}/{arm}/{repeat}")
                timing[uid, arm, repeat] = row
            elif kind == "gate":
                require(uid in manifest["gates"][role] and repeat == 0 and (uid, arm) not in gates,
                        f"Unexpected GPU gate record {uid}/{arm}")
                gates[uid, arm] = row
            elif kind == "warmup":
                require(repeat == 0 and (uid, arm) not in warmups, f"Unexpected warmup {uid}/{arm}")
                warmups.add((uid, arm))
            elif kind == "replay":
                require(repeat == 0 and (uid, arm) not in replays, f"Unexpected natural replay {uid}/{arm}")
                replays[uid, arm] = row
            else:
                raise ValueError(f"Unexpected request kind {kind}")
    expected_qa = {(uid, arm) for uid, item in items.items() for arm in LIVE_QA_ARMS[item["role"]]}
    expected_timing = {(uid, arm, repeat) for role, ids in manifest["timing"].items() for uid in ids
                       for arm in ARMS[role] for repeat in REPEATS}
    expected_gates = {(uid, arm) for role, ids in manifest["gates"].items() for uid in ids
                      for arm in (*ARMS[role], "identity")}
    expected_replays = {(uid, arm) for uid in manifest["gates"][VAL] for arm in (NATIVE, UNIFORM)}
    expected_warmups = {(manifest["timing"][FRESH][0], arm) for arm in ARMS[FRESH]}
    require(qa.keys() == expected_qa and timing.keys() == expected_timing, "Missing or extraneous QA/timing results")
    require(gates.keys() == expected_gates and replays.keys() == expected_replays and warmups == expected_warmups,
            "Missing or extraneous GPU gate, replay or warmup results")
    require(attempts.get("qualified") == sum(counts.values()), "Qualified attempt count differs from qualified records")
    return qa, timing, gates, replays, dict(counts), attempts


def assess_gates(run, manifest, gates, replays, history):
    observed = load(run / "gpu_gates.json")
    expected = {}
    delta_fields = ("output_token_ids", "first_logits_sha256", "embeddings_sha256")
    for role, ids in manifest["gates"].items():
        for uid in ids:
            arms = (*ARMS[role], "identity")
            rows = {arm: gates[uid, arm] for arm in arms}
            native = rows[NATIVE]
            expected[uid] = {
                "finite": all(row["first_logits_finite"] is True for row in rows.values()),
                "native_ids_positions_cache": all(rows[arm]["runtime"] == native["runtime"]
                                                  and rows[arm]["input_ids_sha256"] == native["input_ids_sha256"]
                                                  for arm in arms if arm != UNIFORM),
                "identity_same_pixels_logits_generation": all(rows["identity"][field] == native[field]
                                                             for field in delta_fields),
                "auto_fallback_identity": rows[AUTO]["view"]["plan"] is not None
                or all(rows[AUTO][field] == native[field] for field in delta_fields),
                "known_box_alters_embedding": role == VAL
                or rows[KNOWN]["embeddings_sha256"] != native["embeddings_sha256"],
            }
    require(observed == expected and all(all(checks.values()) for checks in expected.values()),
            "Could not independently reproduce the GPU gate invariants")
    for (uid, arm), row in replays.items():
        reference = history[uid]["A" if arm == NATIVE else "C"]
        require(all(row[k] == reference[k] for k in ("text", "output_token_ids", "input_ids_sha256")),
                f"VAL native/+18 stock replay differs for {uid}/{arm}")
    return expected


def assess_inputs(items, roles, qa, timing, gates, history):
    one_pass = {}
    for role, uids in roles.items():
        for uid in uids:
            native = (qa[uid, NATIVE]["input_ids_sha256"] if role == FRESH
                      else history[uid]["A"]["input_ids_sha256"])
            one_pass[uid] = native
            for arm in LIVE_QA_ARMS[role]:
                if arm != UNIFORM:
                    require(qa[uid, arm]["input_ids_sha256"] == native,
                            f"Fixed-canvas arm changed templated input {uid}/{arm}")
    for (uid, arm, _), output in timing.items():
        if arm != UNIFORM:
            require(output["input_ids_sha256"] == one_pass[uid],
                    f"Timing prompt IDs differ from natural generation {uid}/{arm}")
        elif items[uid]["role"] == VAL and "input_ids_sha256" in history[uid]["C"]:
            require(output["input_ids_sha256"] == history[uid]["C"]["input_ids_sha256"],
                    f"Uniform VAL fixed-cost arm changed the historical prompt {uid}")
    for (uid, arm), output in gates.items():
        if arm != UNIFORM:
            require(output["input_ids_sha256"] == one_pass[uid], f"GPU gate changed the native prefix {uid}/{arm}")


def scored_cases(items, targets, qa, history):
    metrics = official_metrics()
    results = {}
    for uid, item in items.items():
        role = item["role"]
        annotation = targets[uid]
        alternatives = {arm: qa[uid, arm] for arm in LIVE_QA_ARMS[role]}
        if role == VAL:
            alternatives.update({arm: history[uid][key] for arm, key in ((NATIVE, "A"), (UNIFORM, "C"))})
        answer = {arm: alternatives[arm]["text"] for arm in ARMS[role]}
        scores = {arm: metrics.score("TextVQA_VAL", text, annotation)["raw_score"] for arm, text in answer.items()}
        if role == VAL:
            for arm in (NATIVE, UNIFORM):
                require(abs(scores[arm] - alternatives[arm]["score"]) < EPS, f"Historical score mismatch {uid}/{arm}")
        auto_locator = alternatives[AUTO]["view"]["locator"]
        roi = auto_locator["roi"]
        prepared_plan = alternatives[AUTO]["view"]["plan"]
        warped_roi = prepared_plan["source_box"] if prepared_plan is not None else None
        native = alternatives[NATIVE]
        fallback_identity = None
        if roi is None:
            fallback_identity = {
                "text": alternatives[AUTO]["text"] == native["text"],
                "tokens": alternatives[AUTO]["output_token_ids"] == native["output_token_ids"],
            }
        values = {
            "id": uid, "parent": item["parent"], "role": role, "question": item["question"],
            "predictions": answer, "scores": scores, "auto_roi": roi, "auto_warped_roi": warped_roi,
            "locator": auto_locator,
            "source": {arm: "frozen_history" if role == VAL and arm != AUTO else "new"
                       for arm in ARMS[role]},
            "fallback_native_identity": fallback_identity,
            "generation_flags": {
                arm: {"empty": not generation["text"].strip(), "truncated": generation.get("truncated"),
                      "competed": generation.get("resource", {}).get("resource_competed")}
                for arm, generation in alternatives.items()
            },
        }
        if role == FRESH:
            values.update(gold_text=annotation["gold_text"], known_roi=item["known_roi"],
                          literal={arm: exact(text) == exact(annotation["gold_text"]) for arm, text in answer.items()},
                          overlap=overlap(roi, item["known_roi"]),
                          warped_overlap=overlap(warped_roi, item["known_roi"]))
        results[uid] = values
    return results, metrics.metadata


def cluster_interval(deltas, parents):
    codes = {parent: i for i, parent in enumerate(dict.fromkeys(parents))}
    indices = np.array([codes[parent] for parent in parents])
    sums = np.bincount(indices, weights=deltas, minlength=len(codes))
    counts = np.bincount(indices, minlength=len(codes))
    rng = np.random.default_rng(SEED)
    output = np.empty(DRAWS)
    for start in range(0, DRAWS, 128):
        end = min(start + 128, DRAWS)
        sample = rng.integers(len(sums), size=(end - start, len(sums)))
        output[start:end] = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    return (100 * np.quantile(output, [.025, .975])).tolist()


def comparison(cases, arm, baseline, metric, *, interval=True):
    if not cases:
        return {"questions": 0}
    observed, reference = np.array([(case[metric][arm], case[metric][baseline]) for case in cases], dtype=float).T
    delta = observed - reference
    good = observed >= 1 - EPS
    all_wrong_before = reference <= EPS
    all_correct_before = reference >= 1 - EPS
    repaired = all_wrong_before & good
    damaged = all_correct_before & (observed <= EPS)
    parents = [case["parent"] for case in cases]
    return {
        "questions": len(cases), "parents": len(set(parents)),
        "pp": float(100 * delta.mean()), "ci_pp": cluster_interval(delta, parents) if interval else None,
        "gains": int((delta > EPS).sum()), "losses": int((delta < -EPS).sum()),
        "strict_repair": int(repaired.sum()), "strict_damage": int(damaged.sum()),
        "baseline_zero": int(all_wrong_before.sum()), "baseline_full": int(all_correct_before.sum()),
        "from_full": int((all_correct_before & ~good).sum()),
    }


def group_quality(cases, role):
    scores = {arm: 100 * float(np.mean([case["scores"][arm] for case in cases])) for arm in ARMS[role]}
    quality = {
        "questions": len(cases), "parents": len({case["parent"] for case in cases}), "scores_pct": scores,
        "score_contrasts": {f"{arm}-{base}": comparison(cases, arm, base, "scores")
                            for arm, base in CONTRASTS[role]},
        "generation_flags": {
            arm: {key: sum(case["generation_flags"][arm][key] is True for case in cases)
                  for key in ("empty", "truncated", "competed")}
            for arm in LIVE_QA_ARMS[role]
        },
    }
    if role == FRESH:
        quality["literal_exact"] = {arm: sum(case["literal"][arm] for case in cases) for arm in ARMS[role]}
        quality["literal_contrasts"] = {f"{arm}-{base}": comparison(cases, arm, base, "literal")
                                       for arm, base in CONTRASTS[role]}
    return quality


def series(values):
    if not values:
        return None
    return {"count": len(values), "mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.quantile(values, .95))}


def overlap_summary(cases, field):
    n = len(cases)
    if not n:
        return {"questions": 0}
    iou = [case[field]["iou"] for case in cases]
    coverage = [case[field]["target_fraction"] for case in cases]
    return {
        "questions": n, "mean_iou": float(np.mean(iou)), "median_iou": float(np.median(iou)),
        "mean_target_fraction": float(np.mean(coverage)),
        "iou_at_least_0_5": sum(value >= .5 - EPS for value in iou),
        "target_fraction_at_least_0_5": sum(value >= .5 - EPS for value in coverage),
        "any_target_overlap": sum(value > EPS for value in coverage),
    }


def group_locator(cases, role):
    active = [case for case in cases if case["auto_roi"] is not None]
    fallback = [case for case in cases if case["auto_roi"] is None]
    values = {
        "questions": len(cases), "active": len(active), "fallback": len(fallback),
        "active_pct": 100 * len(active) / len(cases),
        "active_distinct_parents": len({case["parent"] for case in active}),
        "fallback_text_differences": sum(not case["fallback_native_identity"]["text"] for case in fallback),
        "fallback_token_differences": sum(not case["fallback_native_identity"]["tokens"] for case in fallback),
        "reason_counts": dict(Counter(case["locator"]["reason"] for case in cases)),
        "fallback_reason_counts": dict(Counter(case["locator"]["reason"] for case in fallback)),
        "elapsed_ms": series([case["locator"]["elapsed_ms"] for case in cases]),
        "normalized_roi_area": series([box_area(case["auto_roi"]) for case in active]),
        "active_auto_minus_native": comparison(active, AUTO, NATIVE, "scores", interval=False),
        "fallback_auto_minus_native": comparison(fallback, AUTO, NATIVE, "scores", interval=False),
    }
    if role == FRESH:
        values["overlap_with_known_box"] = {"all": overlap_summary(cases, "overlap"),
                                           "active_only": overlap_summary(active, "overlap")}
        values["warped_overlap_with_known_box"] = {"all": overlap_summary(cases, "warped_overlap"),
                                                  "active_only": overlap_summary(active, "warped_overlap")}
    return values


def costs(row):
    elapsed = row["complete_wall_ms"] if "complete_wall_ms" in row else row["elapsed_ms"]
    ttft = row["first_token_seconds"] * 1000
    require(math.isfinite(elapsed) and math.isfinite(ttft) and 0 < ttft <= elapsed + EPS,
            f"Invalid timing record {row['id']}/{row['arm']}")
    return elapsed, ttft


def group_timing(records, ids, role):
    durations = {
        arm: np.array([[costs(records[uid, arm, repeat]) for repeat in REPEATS] for uid in ids])
        for arm in ARMS[role]
    }
    rng = np.random.default_rng(SEED)
    choices = rng.integers(len(ids), size=(DRAWS, len(ids)))
    resampled = {arm: durations[arm].mean(axis=1)[choices].mean(axis=1) for arm in ARMS[role]}
    averages = {arm: durations[arm].mean(axis=(0, 1)) for arm in ARMS[role]}
    compare = {}
    for arm, ref in CONTRASTS[role]:
        diff = averages[arm] - averages[ref]
        ratio = 100 * (averages[arm] / averages[ref] - 1)
        boot = 100 * (resampled[arm] / resampled[ref] - 1)
        bounds = np.quantile(boot, [.025, .975], axis=0)
        compare[f"{arm}-{ref}"] = {
            "fixed16_ms": float(diff[0]), "ttft_ms": float(diff[1]),
            "fixed16_pct": float(ratio[0]), "ttft_pct": float(ratio[1]),
            "fixed16_ci_pct": bounds[:, 0].tolist(), "ttft_ci_pct": bounds[:, 1].tolist(),
        }
    auto = [records[uid, AUTO, repeat]["view"]["locator"] for uid in ids for repeat in REPEATS]
    return {
        "parents": len(ids), "repeats_per_parent": len(REPEATS),
        "arm": {
            arm: {"fixed16_ms": series(durations[arm][:, :, 0].ravel().tolist()),
                  "ttft_ms": series(durations[arm][:, :, 1].ravel().tolist()),
                  "image_process_ms": series([records[uid, arm, repeat]["view"]["image_process_ms"]
                                              for uid in ids for repeat in REPEATS]),
                  "actual_visual_tokens": sorted({records[uid, arm, repeat]["actual_keep_tokens"]
                                                  for uid in ids for repeat in REPEATS})}
            for arm in ARMS[role]
        },
        "compared": compare, "locator_ms": series([row["elapsed_ms"] for row in auto]),
        "auto_timing_active": sum(row["roi"] is not None for row in auto),
    }


def analyze(run, counts=COUNTS, timing_counts=TIMING_COUNTS):
    manifest, items, roles, targets, history = read_panel(run, counts, timing_counts)
    qa, timing, gates, replays, record_counts, attempt_counts = read_ledger(run, manifest, items)
    assess_inputs(items, roles, qa, timing, gates, history)
    gate_checks = assess_gates(run, manifest, gates, replays, history)
    scored, metrics = scored_cases(items, targets, qa, history)
    groups = {role: [scored[uid] for uid in ids] for role, ids in roles.items()}
    report = {
        "state": "complete",
        "records": record_counts, "attempts": attempt_counts,
        "gate_checks": gate_checks,
        "artifact_hashes": {name: digest(run / name) for name in ("manifest.json", "targets_private.json",
                                                                 "references.json", "requests.sqlite", "gpu_gates.json")},
        "quality": {role: group_quality(groups[role], role) for role in COUNTS},
        "locator": {role: group_locator(groups[role], role) for role in COUNTS},
        "timing": {role: group_timing(timing, manifest["timing"][role], role) for role in COUNTS},
        "historical_reference": "VAL native and uniform118 historical responses rescored against current pinned official votes",
        "metrics": metrics,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "parent image", "method": "paired percentile",
                      "VAL_question_weight": True},
    }
    return report, scored


def interval(values, suffix=""):
    lo, hi = values
    return f"[{lo:+.2f}{suffix}, {hi:+.2f}{suffix}]"


def render(report):
    rows = [
        "# 固定画布自动定位的 TextVQA 验证",
        "",
        f'本轮完成 {report["records"]["qa"]:,} 条新自然问答和 {report["records"]["timing"]} 条固定 16 token 计时。'
        "自动臂在生成前选框，每道题执行一次原生预算的视觉编码。未激活时走原生像素路径。",
        "",
        "|面板|父图／问题|原生 R-res|自动定位|已知框|整图 +18%|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    names = {FRESH: "独立 TextOCR 可定位 TRAIN", VAL: "官方全量 VAL"}
    for role in COUNTS:
        q = report["quality"][role]
        scores = [f'{q["scores_pct"][a]:.3f}%' if a in q["scores_pct"] else "—"
                  for a in (NATIVE, AUTO, KNOWN, UNIFORM)]
        rows.append(f'|{names[role]}|{q["parents"]:,}／{q["questions"]:,}|' + "|".join(scores) + "|")
    rows += [
        "",
        "以上为十票共识分。TRAIN 四臂从同一次新面板取得。VAL 原生和整图 +18% 使用冻结的同题历史答复，"
        "本轮以相同人类投票重算两组分数。计时三臂均为本轮新测。",
        "",
        "|面板与配对|共识分差与 95% 区间|提分／掉分|严格得失 0→1／1→0|",
        "|---|---:|---:|---:|",
    ]
    for role in COUNTS:
        for arm, base in CONTRASTS[role]:
            outcome = report["quality"][role]["score_contrasts"][f"{arm}-{base}"]
            rows.append(
                f'|{names[role]} {NAMES[arm]}−{NAMES[base]}|'
                f'{outcome["pp"]:+.3f}pp {interval(outcome["ci_pp"])}|{outcome["gains"]}／{outcome["losses"]}|'
                f'{outcome["strict_repair"]}／{outcome["strict_damage"]}|'
            )
    exact_scores = report["quality"][FRESH]["literal_exact"]
    exact_table = "，".join(f"{NAMES[arm]} {exact_scores[arm]}" for arm in ARMS[FRESH])
    rows += [
        "",
        f'独立 TRAIN 面板字面匹配答对数为 {exact_table}，每臂分母 {report["quality"][FRESH]["questions"]}。'
        "配对区间按父图重采样，VAL 仍按官方题目等权汇总。",
    ]
    for arm, base in CONTRASTS[FRESH][:3]:
        outcome = report["quality"][FRESH]["literal_contrasts"][f"{arm}-{base}"]
        rows.append(
            f'- TRAIN {NAMES[arm]}对{NAMES[base]}字面匹配 {outcome["pp"]:+.3f}pp '
            f'{interval(outcome["ci_pp"])}，多答对 {outcome["gains"]} 题，少答对 {outcome["losses"]} 题。'
        )
    rows += [
        "",
        "|面板|实际激活／问题|激活率|定位均值／P95 ms|回退文本／token 差异|",
        "|---|---:|---:|---:|---:|",
    ]
    for role in COUNTS:
        loc = report["locator"][role]
        rows.append(
            f'|{names[role]}|{loc["active"]:,}／{loc["questions"]:,}|{loc["active_pct"]:.2f}%|'
            f'{loc["elapsed_ms"]["mean"]:.2f}／{loc["elapsed_ms"]["p95"]:.2f}|'
            f'{loc["fallback_text_differences"]}／{loc["fallback_token_differences"]}|'
        )
    loc = report["locator"][FRESH]["overlap_with_known_box"]
    active = loc["active_only"]
    if active["questions"]:
        warped = report["locator"][FRESH]["warped_overlap_with_known_box"]["active_only"]
        rows.append(
            f'\n独立面板的 {active["questions"]} 道激活题中，预测框与 TextOCR 已知框'
            f'均值 IoU 为 {active["mean_iou"]:.3f}，平均覆盖已知框面积的 {active["mean_target_fraction"]:.2%}。'
            f'{active["iou_at_least_0_5"]} 道 IoU 至少 0.5。未激活按零重叠计入，全组均值 IoU '
            f'{loc["all"]["mean_iou"]:.3f}。对齐到实际重采样网格后，激活题均值 IoU '
            f'{warped["mean_iou"]:.3f}，平均覆盖率 {warped["mean_target_fraction"]:.2%}。'
        )
    rows += [
        "",
        "|计时面板|条件|父图×重复|端到端均值 ms|首 token 均值 ms|实际视觉 token|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for role in COUNTS:
        summary = report["timing"][role]
        for arm in ARMS[role]:
            v = summary["arm"][arm]
            k = v["actual_visual_tokens"]
            rows.append(f'|{names[role]}|{NAMES[arm]}|{summary["parents"]}×{summary["repeats_per_parent"]}|'
                        f'{v["fixed16_ms"]["mean"]:.2f}|{v["ttft_ms"]["mean"]:.2f}|{k[0]}–{k[-1]}|')
    rows.append("")
    for role in COUNTS:
        timings = report["timing"][role]
        pair = timings["compared"][f"{AUTO}-{NATIVE}"]
        uniform = timings["compared"][f"{AUTO}-{UNIFORM}"]
        rows.append(
            f'- {names[role]} 的自动臂固定 16 token 平均端到端相对原生 {pair["fixed16_pct"]:+.2f}% '
            f'{interval(pair["fixed16_ci_pct"], "%")}，相对整图 +18% {uniform["fixed16_pct"]:+.2f}% '
            f'{interval(uniform["fixed16_ci_pct"], "%")}。每次实际计入的 CPU 定位均值为 '
            f'{timings["locator_ms"]["mean"]:.2f}ms。'
        )
    rows += [
        "",
        "独立 TRAIN 面板限定有可唯一匹配 TextOCR 框的题，已知框与自动定位的差值描述该样本上的定位空间。"
        "全量 VAL 混合了各类 TextVQA 问题，观察到的时延限于这两组固定长度计时父图。"
        "本轮结论覆盖这个冻结定位器和一次生成的工作点。",
    ]
    return "\n".join(rows) + "\n"


def publish(run, report, cases):
    destination = run / "analysis"
    with TemporaryDirectory(prefix=".analysis-", dir=run) as temporary:
        draft = Path(temporary)
        (draft / "report.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                           encoding="utf-8")
        (draft / "report.md").write_text(render(report), encoding="utf-8")
        with (draft / "scores.jsonl").open("w", encoding="utf-8") as stream:
            for value in cases.values():
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        if destination.exists():
            require(all((destination / file.name).is_file() and (destination / file.name).read_bytes() == file.read_bytes()
                        for file in draft.iterdir()), "Refusing to replace a different published analysis")
        else:
            draft.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", "--run-dir", dest="run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    report, cases = analyze(run)
    publish(run, report, cases)
    print(run / "analysis" / "report.json")


if __name__ == "__main__":
    main()
