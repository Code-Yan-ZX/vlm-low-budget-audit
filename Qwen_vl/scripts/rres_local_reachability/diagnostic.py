"""Measure local action reachability and deployed ranking in completed histories."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager, closing
from math import comb
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_keep_where.runner import BASELINE, BOXES, SELECTOR, THUMBNAIL
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
ACTION_RUN = OUTPUTS / "rres_keep_where/run_20261127"
AUTO_RUN = OUTPUTS / "rres_auto_roi/run_20261126"
GROUND_RUN = OUTPUTS / "rres_evidence_full/run_20261126/grounded_diagnostic"
DEFAULT = OUTPUTS / "rres_local_reachability/cpu_20261127"
EPS = 1e-9


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


@contextmanager
def completed_db(run, stage):
    if read(run / "status.json")["stage"] != stage:
        raise ValueError(f"Expected only completed historical inputs: {run}")
    path = run / "requests.sqlite"
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Incomplete checkpoint or pending historical records: {wal}")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Corrupt historical ledger: {path}")
        meta = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if meta.get("freeze_sha256") != sha(run / "freeze.json"):
            raise ValueError(f"Historical ledger belongs to different source: {run}")
        yield db, meta


def history_row(db, kind, uid, arm):
    record_id, data = db.execute("SELECT record_id,payload_json FROM records WHERE kind=? AND id=? AND arm=?",
                                 (kind, uid, arm)).fetchone()
    return record_id, json.loads(data)


def compare_ceilings(rows):
    stock = [row["strong_score"] for row in rows]
    single = [max(row["strong_score"], max(row["local_scores"].values())) for row in rows]
    robust = [max(row["strong_score"], row["best_overlapping_pair_minimum"]) for row in rows]
    counts = Counter()
    for row in rows:
        base, all_local = row["strong_score"], list(row["local_scores"].values())
        local_better = row["helpful_local_arms"]
        counts.update(any_gain=bool(local_better), one_arm_gain=len(local_better) == 1,
                      overlapping_pair_gain=row["best_overlapping_pair_minimum"] > base + EPS,
                      strict_zero_to_full=base <= EPS and max(all_local) >= 1 - EPS,
                      strict_overlapping_zero_to_full=base <= EPS and row["best_overlapping_pair_minimum"] >= 1 - EPS,
                      some_local_harm=min(all_local) < base - EPS, all_local_harm=max(all_local) < base - EPS)
    return {"counts": dict(counts), "single_action_oracle_with_strong_fallback": paired(single, stock),
            "overlapping_pair_minimum_with_strong_fallback": paired(robust, stock)}


def actions():
    run = ACTION_RUN
    artifacts = read(run / "selector.json")
    model = artifacts["model"]
    saved_report = read(run / "analysis/report.json")
    manifest = read(run / "data/manifest.json")
    groups = {role: {item["id"]: item for item in manifest["items"] if item["role"] == role}
              for role in ("fit", "dev", "test")}
    if ({role: len(by_id) for role, by_id in groups.items()} != {"fit": 640, "dev": 160, "test": 768}
            or len({item["parent"] for item in manifest["items"]}) != 1568
            or any(set(artifacts[f"{role}_ids"]) != set(groups[role]) for role in ("fit", "dev"))
            or sha(run / "fit_dev_scores.json") != artifacts["score_rows_sha256"]
            or artifacts["actions"] != [THUMBNAIL, *BOXES] or model["threshold"] is not None):
        raise ValueError("Locked historical selector identity or independent parent split changed")
    scores = defaultdict(dict)
    for row in json_lines(run / "analysis/scores.jsonl"):
        scores[row["kind"], row["id"]][row["arm"]] = row
    all_rows = {}
    with completed_db(run, "inference_complete") as (db, meta):
        if meta["selector_sha256"] != sha(run / "selector.json"):
            raise ValueError("Held-out scores were generated under a different selector")
        after = db.execute("SELECT MIN(record_id) FROM records WHERE kind='oracle_qa'").fetchone()[0]
        before = db.execute("SELECT MAX(record_id) FROM records WHERE kind IN ('heldout_qa','timing')").fetchone()[0]
        if not after > before:
            raise ValueError("The action cube was available before deployed QA or timing ended")
        for output, kind, comparison in (("fit", "fit_qa", "fit_qa"), ("dev", "dev_qa", "dev_qa"),
                                         ("oracle", "oracle_qa", "heldout_qa")):
            all_rows[output] = []
            for (scope, uid), values in scores.items():
                if scope != kind:
                    continue
                source = scores[comparison, uid]
                ref_id, ref = history_row(db, comparison, uid, BASELINE)
                if ref_id != source[BASELINE]["record_id"] or ref["text"] != source[BASELINE]["prediction"] or ref["vision_calls"] != 1:
                    raise ValueError(f"Strong baseline row mismatch: {uid}")
                base = source[BASELINE]["score"]
                candidate = {}
                for arm in BOXES:
                    rid, raw = history_row(db, kind, uid, arm)
                    row = values[arm]
                    if (rid != row["record_id"] or raw["text"] != row["prediction"] or raw["prompt"] != ref["prompt"]
                            or raw["vision_calls"] != 1 or raw["actual_keep_tokens"] != row["visual_tokens"]
                            or raw["actual_keep_tokens"] > ref["actual_keep_tokens"] or raw["action"] != arm):
                        raise ValueError(f"Local action fails same-question or K qualification: {uid}/{arm}")
                    candidate[arm] = row["score"]
                entry = {"id": uid, "strong_score": base, "strong_action": ref["action"],
                         "strong_tokens": ref["actual_keep_tokens"], "thumbnail_score": values[THUMBNAIL]["score"],
                         "local_scores": candidate, "local_tokens": {a: values[a]["visual_tokens"] for a in BOXES},
                         "helpful_local_arms": [arm for arm, score in candidate.items() if score > base + EPS],
                         "best_overlapping_pair_minimum": max(min(candidate[arm], candidate["center"])
                                                               for arm in BOXES if arm != "center")}
                if output == "oracle":
                    rid, deployed = history_row(db, "heldout_qa", uid, SELECTOR)
                    predictions = deployed["view"]["predicted_deltas"]
                    if (deployed["action"] != THUMBNAIL or rid != source[SELECTOR]["record_id"]
                            or not np.isfinite(predictions).all() or len(predictions) != len(BOXES)):
                        raise ValueError(f"Locked deployed selector evidence changed: {uid}")
                    ranked = sorted(zip(BOXES, predictions, strict=True), key=lambda action: -action[1])
                    entry |= {"deployed_action": deployed["action"], "deployed_record_id": rid,
                              "local_model_predictions_vs_thumbnail": dict(ranked)}
                all_rows[output].append(entry)
        timing_actions = Counter((arm, json.loads(raw)["action"]) for arm, raw in db.execute(
            "SELECT arm,payload_json FROM records WHERE kind='timing'"))
    if {role: len(rows) for role, rows in all_rows.items()} != {"fit": 640, "dev": 160, "oracle": 256}:
        raise ValueError("Incomplete historical action matrix or oracle split")
    if not set(row["id"] for row in all_rows["oracle"]) <= groups["test"].keys():
        raise ValueError("The local opportunity matrix overlaps locked training or development")

    oracle = all_rows["oracle"]
    useful = [row for row in oracle if row["helpful_local_arms"]]
    rank_lists = {row["id"]: list(row["local_model_predictions_vs_thumbnail"]) for row in oracle}
    no_gate_ranking = [row["local_scores"][rank_lists[row["id"]][0]] for row in oracle]
    top_score = lambda row: max(row["local_model_predictions_vs_thumbnail"].values())
    expected_random_k = lambda k: sum(1 - comb(5 - len(row["helpful_local_arms"]), k) / comb(5, k) for row in useful)
    rank_witness = {"n_opportunity": len(useful), "deployed_local_hits": sum(row["deployed_action"] in row["helpful_local_arms"]
                                                                           for row in useful),
                    "rank_first_hits": sum(rank_lists[row["id"]][0] in row["helpful_local_arms"] for row in useful),
                    "rank_first_two_hits": sum(bool(set(rank_lists[row["id"]][:2]).intersection(row["helpful_local_arms"]))
                                               for row in useful),
                    "uniform_top_one_expected_hits": expected_random_k(1), "uniform_top_two_expected_hits": expected_random_k(2),
                    "positive_top_predicted_delta_any_image": sum(top_score(row) > 0 for row in oracle),
                    "positive_top_predicted_delta_in_opportunities": sum(top_score(row) > 0 for row in useful),
                    "actual_gain_against_both_strong_and_thumbnail": sum(any(
                        row["local_scores"][arm] > row["thumbnail_score"] + EPS for arm in row["helpful_local_arms"]) for row in useful),
                    "median_best_predicted_delta_in_opportunities": float(np.median([top_score(row) for row in useful])),
                    "median_best_predicted_delta_elsewhere": float(np.median([top_score(row) for row in oracle if not row["helpful_local_arms"]])),
                    "forced_rank_first_replay_diagnostic": paired(no_gate_ranking, [row["strong_score"] for row in oracle])}
    out = {"ceilings": {role: compare_ceilings(rows) for role, rows in all_rows.items()}, "where_ranking": rank_witness,
           "history_partition": {role: len(rows) for role, rows in groups.items()},
           "training_target": model["model"], "feature_names": model["feature_names"],
           "extractor": artifacts["extractor"], "deployed_threshold": model["threshold"],
           "dev_threshold_audit": model["dev_threshold_audit"], "true_timing_actions": [
               {"arm": arm, "action": action, "requests": count} for (arm, action), count in sorted(timing_actions.items())],
           "true_reported_timing": saved_report["timing"], "true_reported_selector_latency": saved_report["selector_vs_question_timing"],
           "actual_selector_actions": saved_report["heldout_action_counts"][SELECTOR],
           "cpu_extractor_only_timing": read(run / "cpu_selector_timing_final.json")["summary"]}
    return out, oracle


def source_pixels():
    old = {row["id"]: row for row in json_lines(AUTO_RUN / "analysis/scores.jsonl") if row["role"] == "fresh"}
    joint = []
    with completed_db(AUTO_RUN, "complete") as (ref_db, _), completed_db(GROUND_RUN, "complete") as (local_db, _):
        for row in read(GROUND_RUN / "scores.json"):
            uid = row["id"]
            prior = old[uid]
            strong = "uniform118" if question_hints(prior["question"])["text_readout"] else "native"
            rid, base = history_row(ref_db, "qa", uid, strong)
            if base["text"] != prior["predictions"][strong] or base["vision_calls"] != 1:
                raise ValueError(f"Prior strong matched QA evidence changed: {uid}")
            arms = {}
            for arm in ("original", "low_pixels", "shifted"):
                lrid, action = history_row(local_db, "qa", uid, arm)
                value = row["conditions"][arm]
                if (action["text"] != value["text"] or action["view"]["vision_calls"] != 1
                        or action["prompt"] != base["prompt"] or action["actual_keep_tokens"] > base["actual_keep_tokens"]):
                    raise ValueError(f"Source pixel control changes the matched question or exceeds K: {uid}/{arm}")
                arms[arm] = {"score": value["consensus"], "record_id": lrid}
            joint.append({"id": uid, "detector_activated": row["evidence"]["reason"] == "local_object",
                          "box_target_coverage": row["target_coverage"]["original"], "strong_score": prior["scores"][strong],
                          "known_box_score": prior["scores"]["known_box"], "strong_record_id": rid, "controls": arms})
        kinds = dict(local_db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
    if len(joint) != 256 or set(old) != {row["id"] for row in joint} or kinds != {"qa": 768, "replay": 2}:
        raise ValueError("The old measured source-pixel controls or timing scope changed")
    groups = {"all": joint, "detector_activated": [r for r in joint if r["detector_activated"]],
              "at_least_half_target_covered": [r for r in joint if r["box_target_coverage"] >= .5]}
    output = {}
    for name, rows in groups.items():
        stock = [row["strong_score"] for row in rows]
        strict = [row for row in rows if row["controls"]["original"]["score"] > EPS + max(
            row["strong_score"], row["controls"]["low_pixels"]["score"], row["controls"]["shifted"]["score"])]
        output[name] = {"known_box_vs_strong": paired([r["known_box_score"] for r in rows], stock),
                        "grounded_original_vs_strong": paired([r["controls"]["original"]["score"] for r in rows], stock),
                        "strong_and_both_controls_strictly_improved": len(strict),
                        "strict_improvements_from_zero_to_full": sum(row["strong_score"] <= EPS
                                                                     and row["controls"]["original"]["score"] >= 1 - EPS
                                                                     for row in strict)}
    return output, joint


def run(output):
    selection, action_rows = actions()
    control, control_rows = source_pixels()
    files = {path: sha(path) for root, names in (
        (ACTION_RUN, ("freeze.json", "requests.sqlite", "data/manifest.json", "analysis/scores.jsonl", "analysis/report.json",
                      "selector.json", "fit_dev_scores.json", "cpu_selector_timing_final.json", "data/independent_identity_audit.json")),
        (AUTO_RUN, ("freeze.json", "requests.sqlite", "analysis/scores.jsonl")),
        (GROUND_RUN, ("freeze.json", "requests.sqlite", "scores.json")),
    ) for name in names for path in (str(root / name),)}
    summary = {"scope": "post-hoc CPU diagnostic on completed experiments only", "method_sha256": sha(__file__),
               "new_gpu_requests": 0, "active_confirmation_labels_or_outputs_accessed": False,
               "sources_sha256": files, "local_actions": selection, "source_pixel_controls": control}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "summary.json", summary)
    save(output / "action_rows.json", action_rows)
    save(output / "source_pixel_rows.json", control_rows)
    return summary


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    data = run(parser.parse_args().output.resolve())
    print(json.dumps({"where": data["local_actions"]["where_ranking"],
                      "source_pixels": data["source_pixel_controls"]["all"]}, ensure_ascii=False, indent=2))
