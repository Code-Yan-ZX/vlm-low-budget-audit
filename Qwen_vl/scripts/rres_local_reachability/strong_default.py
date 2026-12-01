"""CPU screen of one fixed, baseline-relative linear selector on old splits."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_keep_where.runner import BASELINE, BOXES, THUMBNAIL
from scripts.rres_keep_where.selector import Extractor, FEATURE_NAMES, RIDGE_PENALTY_PER_PARENT, THRESHOLDS
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha

from .diagnostic import ACTION_RUN, completed_db, json_lines


DEFAULT = ROOT / "Qwen_vl/outputs/rres_local_reachability/strong_default_cpu_20261127"
ARMS = (*BOXES, THUMBNAIL)
REGIONS = (*BOXES.values(), (0., 0., 1., 1.))
FEATURES = (*FEATURE_NAMES, "is_unwarped_thumbnail")


def score_split(db, scope, score_rows, items, extractor):
    actions, base_k, local_k, features, deltas, valid, times = [], [], [], [], [], [], []
    kind = "oracle_qa" if scope == "oracle" else f"{scope}_qa"
    baseline_kind = "heldout_qa" if scope == "oracle" else kind
    active_items = [item for item in items if (kind, item["id"]) in score_rows]
    ids = [item["id"] for item in active_items]
    if len(ids) != {"fit": 640, "dev": 160, "oracle": 256}[scope] or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected historical QA roster: {scope}")
    for item in active_items:
        uid = item["id"]
        rows = score_rows[kind, uid]
        strong = score_rows[baseline_kind, uid][BASELINE]
        if strong["action"] not in ("rres20", "uniform118"):
            raise ValueError(f"Unknown old strong route: {uid}")
        if (strong["action"] == "rres20" and (rows[THUMBNAIL]["prediction"] != strong["prediction"]
                                               or rows[THUMBNAIL]["visual_tokens"] != strong["visual_tokens"])):
            raise ValueError(f"Old strong route does not reproduce the unwarped thumbnail: {uid}")
        record = db.execute("SELECT record_id FROM records WHERE kind=? AND id=? AND arm=?",
                            (baseline_kind, uid, BASELINE)).fetchone()
        if record is None or record[0] != strong["record_id"] or any(
                rows[arm]["visual_tokens"] > strong["visual_tokens"] for arm in ARMS):
            raise ValueError(f"Missing true strong row or an unexpectedly larger candidate: {uid}")
        started = perf_counter()
        with Image.open(item["image_path"]) as photo:
            matrix = extractor.features(to_rgb(photo), item["question"], REGIONS)
        is_thumbnail = np.zeros((len(ARMS), 1))
        is_thumbnail[-1, 0] = 1.
        features.append(np.hstack((matrix, is_thumbnail)))
        times.append(1000 * (perf_counter() - started))
        baseline = strong["score"]
        actions.append(strong["action"])
        base_k.append(strong["visual_tokens"])
        local_k.append([rows[arm]["visual_tokens"] for arm in ARMS])
        deltas.append([rows[arm]["score"] - baseline for arm in ARMS])
        valid.append([True] * len(BOXES) + [strong["action"] == "uniform118"])
    return {"ids": ids, "features": np.stack(features), "actions": np.array(actions),
            "strong_k": np.array(base_k), "candidate_k": np.array(local_k),
            "effect": np.array(deltas), "valid": np.array(valid), "front_ms": np.array(times),
            "scores": np.array([score_rows[baseline_kind, uid][BASELINE]["score"] for uid in ids])}


def fit_rows(rows):
    valid = rows["valid"]
    x, y = rows["features"][valid], rows["effect"][valid]
    # Use the old per-parent penalty and give each parent the weight of five local rows.
    weights = (np.broadcast_to((len(BOXES) / valid.sum(axis=1))[:, None], valid.shape))[valid]
    mean_x = np.average(x, weights=weights, axis=0)
    mean_y = np.average(y, weights=weights)
    spread = np.sqrt(np.average((x - mean_x)**2, weights=weights, axis=0))
    scales = np.where(spread > 1e-8, spread, 1.)
    standardized = (x - mean_x) / scales
    penalty = RIDGE_PENALTY_PER_PARENT * len(rows["ids"])
    lhs = standardized.T @ (weights[:, None] * standardized) + penalty * np.eye(x.shape[1])
    rhs = standardized.T @ (weights * (y - mean_y))
    w = np.linalg.solve(lhs, rhs) / scales
    return w, float(mean_y - mean_x @ w)


def predict(rows, model):
    weights, intercept = model
    value = rows["features"] @ weights + intercept
    if not np.isfinite(value).all():
        raise ValueError("Prescreen encountered a nonfinite gain estimate")
    return np.where(rows["valid"], value, -np.inf)


def evaluate(rows, prediction, threshold):
    first = prediction.argmax(axis=1)
    index = np.arange(len(first))
    chosen = np.zeros(len(first), dtype=bool) if threshold is None else prediction[index, first] > threshold
    signed = np.where(chosen, rows["effect"][index, first], 0.)
    counts = Counter(ARMS[action] if switched else BASELINE for action, switched in zip(first, chosen, strict=True))
    actual_k = np.where(chosen, rows["candidate_k"][index, first], rows["strong_k"])
    return {"threshold": threshold, "quality": paired(rows["scores"] + signed, rows["scores"]),
            "switched": int(chosen.sum()), "chosen_counts": dict(counts), "mean_actual_k": float(actual_k.mean()),
            "mean_strong_k": float(rows["strong_k"].mean()), "score_delta_round": round(float(signed.mean()), 12)}


def latency(rows):
    spaces = {"all": rows["front_ms"], "strong_high": rows["front_ms"][rows["actions"] == "uniform118"],
              "strong_native": rows["front_ms"][rows["actions"] == "rres20"]}
    return {name: {"n": len(value), "mean_ms": float(value.mean()), "median_ms": float(np.median(value)),
                   "p95_ms": float(np.quantile(value, .95))} for name, value in spaces.items()}


def read_fit_dev(db, labels_path, actions_path):
    target = read(labels_path)["targets"]
    measured = read(actions_path)
    if target.keys() != measured.keys() or len(target) != 800:
        raise ValueError("The historical fit/development scores or labels are incomplete")
    scores = defaultdict(dict)
    metric = official_metrics()
    for rid, kind, uid, arm, body in db.execute(
            "SELECT record_id,kind,id,arm,payload_json FROM records WHERE kind IN ('fit_qa', 'dev_qa')"):
        row = json.loads(body)
        value = (metric.score("TextVQA_VAL", row["text"], target[uid])["raw_score"]
                 if arm == BASELINE else measured[uid][arm])
        if row["vision_calls"] != 1 or row["status"] != "complete" or not row["runtime_integrity"]:
            raise ValueError(f"Incomplete true fit/development response: {uid}/{arm}")
        scores[kind, uid][arm] = {"record_id": rid, "action": row["action"], "prediction": row["text"],
                                  "score": value, "visual_tokens": row["actual_keep_tokens"]}
    return scores


def run(output):
    if output.exists():
        raise FileExistsError(f"Preserving the existing screening result: {output}")
    manifest_path = ACTION_RUN / "data/manifest.json"
    scores_file = ACTION_RUN / "analysis/scores.jsonl"
    labels_path = ACTION_RUN / "data/fit_dev_targets_private.json"
    actions_path = ACTION_RUN / "fit_dev_scores.json"
    manifest = read(manifest_path)
    items = {role: [item for item in manifest["items"] if item["role"] == role] for role in ("fit", "dev", "test")}
    extractor = Extractor()
    with completed_db(ACTION_RUN, "inference_complete") as (db, _):
        fit_dev = read_fit_dev(db, labels_path, actions_path)
        fit = score_split(db, "fit", fit_dev, items["fit"], extractor)
        model = fit_rows(fit)
        dev = score_split(db, "dev", fit_dev, items["dev"], extractor)
        outputs = predict(dev, model)
        trial = [evaluate(dev, outputs, threshold) for threshold in THRESHOLDS]
        # A larger threshold is more conservative, including the baseline-only endpoint.
        best = max(enumerate(trial), key=lambda t: (t[1]["score_delta_round"], t[0]))[1]
        heldout = None
        if best["switched"]:
            test_scores = defaultdict(dict)
            for row in json_lines(scores_file):
                if row["kind"] in ("heldout_qa", "oracle_qa"):
                    test_scores[row["kind"], row["id"]][row["arm"]] = row
            oracle = score_split(db, "oracle", test_scores, items["test"], extractor)
            heldout = evaluate(oracle, predict(oracle, model), best["threshold"])
            heldout["cpu_frontend"] = latency(oracle)
    sources = [manifest_path, labels_path, actions_path, ACTION_RUN / "requests.sqlite"]
    if heldout is not None:
        sources.append(scores_file)
    result = {"source_scope": "completed historical Keep-Where, never active axis confirmation",
              "method_sha256": sha(__file__), "source_hashes": {str(p): sha(p) for p in sources},
              "fit_parents": len(fit["ids"]), "dev_parents": len(dev["ids"]),
              "fit_valid_action_labels": int(fit["valid"].sum()), "dev_valid_action_labels": int(dev["valid"].sum()),
              "fit_positive_labels": int(np.count_nonzero((fit["effect"] > 1e-9) & fit["valid"])),
              "dev_positive_labels": int(np.count_nonzero((dev["effect"] > 1e-9) & dev["valid"])),
              "target": "actual action score minus actual same-question strong baseline", "default_candidate": BASELINE,
              "candidate_actions": list(ARMS), "fit_feature_names": list(FEATURES),
              "model": {"weights": model[0].tolist(), "intercept": model[1]}, "extractor": extractor.metadata,
              "threshold_sweep_dev_only": trial, "locked_dev_choice": best,
              "one_historical_test_after_lock": heldout, "dev_cpu_frontend": latency(dev),
              "true_fixed_generation_cost_measured_for_switched_actions": False, "new_gpu_calls": 0,
              "historical_test_selection_note": "Use only one after lock if development selects an override. These old QA rows informed prior reachability analysis, so an untouched parent panel would still be required."}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    receipt = run(parser.parse_args().output.resolve())
    print(json.dumps({k: receipt[k] for k in ("fit_valid_action_labels", "dev_valid_action_labels", "locked_dev_choice",
                                            "one_historical_test_after_lock", "dev_cpu_frontend")}, indent=2))
