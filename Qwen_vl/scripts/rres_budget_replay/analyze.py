"""Read-only replay of completed stock-R-res outcomes and a shared-grid hypothesis."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sqlite3
import sys

import numpy as np

from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_repair.common import ROOT, UPSTREAM, read, save, sha


OUTPUTS = ROOT / "Qwen_vl/outputs"
RUN = OUTPUTS / "rres_budget_replay/cpu_20261127"
VAL = OUTPUTS / "rres_uniform18_same_pixel/run_20261124"
VAL_GEOMETRY = OUTPUTS / "rres_evidence_full/run_20261126/geometry.json"
VAL_SIZES = OUTPUTS / "rres_shallow_dense/run_20261124/data/source_sizes.json"
TRAIN_RUNS = ("rres_keep_where", "rres_counterfactual_train", "rres_effect_distill")
SCORE_ARMS = ("A", "U106", "U112", "C")
GEOMETRY_ARMS = ("rres20", "uniform106", "uniform112", "uniform118")


def paired_stats(rows):
    by_parent = defaultdict(list)
    for parent, delta in rows:
        by_parent[parent].append(delta)
    if not by_parent:
        return {"questions": 0, "parents": 0}
    counts = np.array([len(values) for values in by_parent.values()])
    sums = np.array([sum(values) for values in by_parent.values()])
    deltas = [delta for values in by_parent.values() for delta in values]
    rng = np.random.default_rng(20261127)
    bootstrap = []
    for _ in range(20):
        draw = rng.integers(0, len(counts), size=(500, len(counts)))
        bootstrap.extend(sums[draw].sum(axis=1) / counts[draw].sum(axis=1))
    lo, hi = 100 * np.quantile(bootstrap, [.025, .975])
    return {"questions": len(deltas), "parents": len(counts), "mean_pp": 100 * sums.sum() / counts.sum(),
            "ci95_pp": [lo, hi], "wins": sum(delta > 0 for delta in deltas), "losses": sum(delta < 0 for delta in deltas)}


def stock_rows():
    scores_path = VAL / "analysis/scores.jsonl"
    manifest_path = VAL / "data/manifest.json"
    sources = [scores_path, manifest_path, VAL_GEOMETRY, VAL_SIZES]
    items = {item["id"]: item for item in read(manifest_path)["items"]}
    geoms, sizes = read(VAL_GEOMETRY), read(VAL_SIZES)
    result = {}
    with scores_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            uid = row["id"]
            if uid in result or row["parent"] != items[uid]["parent"]:
                raise ValueError("Historical scoring parents differ from frozen official roster")
            result[uid] = row | {"geometry": geoms[uid], "image_sha256": items[uid]["image_sha256"], "source_wh": sizes[uid]}
    if result.keys() != items.keys() or len(items) != 5000:
        raise ValueError("Historical VAL roster must account for all official 5,000 questions")
    return result, sources


def train_rows():
    sources, roster = [], {}
    for name in TRAIN_RUNS:
        path = OUTPUTS / name / "run_20261127"
        manifest = path / "data/manifest.json"
        filename = "scores.jsonl" if name == TRAIN_RUNS[0] else "scores.json"
        score_path = path / "analysis" / filename
        sources.extend((score_path, manifest))
        items = {item["id"]: item for item in read(manifest)["items"]}
        if filename.endswith(".jsonl"):
            with score_path.open() as handle:
                scores = [json.loads(line) for line in handle]
        else:
            scores = read(score_path)
        baseline_arm = "thumbnail" if name == TRAIN_RUNS[0] else "rres20"
        by_uid = defaultdict(dict)
        for row in scores:
            if row["arm"] in (baseline_arm, "question_uniform118"):
                by_uid[row["id"]][row["arm"]] = row["score"]
        cases = []
        for uid, pair in by_uid.items():
            if len(pair) != 2:
                continue
            source = items[uid]
            cases.append(source | {"scores": {"A": pair[baseline_arm], "C": pair["question_uniform118"]}})
        roster[name] = cases
    all_train = [row for batch in roster.values() for row in batch]
    if len({row["source_image_id"] for row in all_train}) != len(all_train):
        raise ValueError("The TRAIN aggregate contains a duplicate image parent")
    return roster | {"TRAIN_pooled": all_train}, sources


def readout_geometry(rows):
    groups = defaultdict(list)
    for row in rows:
        hints = question_hints(row["question"])
        if not hints["text_readout"]:
            continue
        delta = row["scores"]["C"] - row["scores"]["A"]
        a, c = (row["geometry"][arm]["grid"] for arm in ("rres20", "uniform118"))
        growth = (c[2]-a[2]) // 2, (c[1]-a[1]) // 2
        for name in ("all_readout", hints["field"], f"columns_{growth[0]}_rows_{growth[1]}"):
            groups[name].append((row["parent"], delta))
    return {name: paired_stats(group) for name, group in sorted(groups.items())}


def marginal_axis(rows):
    changes = defaultdict(list)
    for row in rows:
        if not question_hints(row["question"])["text_readout"]:
            continue
        grids = [tuple(axis // 2 for axis in row["geometry"][arm]["grid"][1:]) for arm in GEOMETRY_ARMS]
        scores = [row["scores"][arm] for arm in SCORE_ARMS]
        available = {}
        for index, ((h0, w0), (h1, w1)) in enumerate(zip(grids, grids[1:])):
            delta = scores[index+1] - scores[index]
            if (h0, w0) == (h1, w1) and delta:
                raise ValueError("Identical historical stock grids gave unequal official gains")
            axis = {(1, 0): "vertical", (0, 1): "horizontal"}.get((h1-h0, w1-w0))
            if axis:
                available[axis] = delta, h1*w1-h0*w0, index
        if available.keys() != {"horizontal", "vertical"}:
            continue
        h, v = available["horizontal"], available["vertical"]
        sample = (row["parent"], v[0]-h[0])
        changes["both_single_axis_steps"].append(sample)
        changes["horizontal_first" if h[2] < v[2] else "vertical_first"].append(sample)
        if max(h[1], v[1]) <= 1.10 * min(h[1], v[1]):
            changes["within_ten_percent_K_delta"].append(sample)
    return {key: paired_stats(group) for key, group in changes.items()}


def shared_image_replay(rows, resize):
    by_parent = defaultdict(list)
    for row in rows:
        by_parent[row["parent"]].append(row)
    groups = {"multiple": [], "mixed": []}
    mixed_geometry = []
    for parent, cases in by_parent.items():
        if len(cases) == 1:
            continue
        if len(cases) != 2 or len({row["image_sha256"] for row in cases}) != 1:
            raise ValueError("Expected the same bytes and exactly two questions per repeated VAL image")
        actions = ["C" if question_hints(row["question"])["text_readout"] else "A" for row in cases]
        grids = {tuple(cases[0]["geometry"][GEOMETRY_ARMS[SCORE_ARMS.index(arm)]]["grid"]) for arm in actions}
        share_action = "C" if "C" in actions else "A"
        baseline = [row["scores"][arm] for row, arm in zip(cases, actions, strict=True)]
        shared = [row["scores"][share_action] for row in cases]
        deltas = [b - a for a, b in zip(baseline, shared, strict=True)]
        values = (parent, sum(baseline), sum(shared), len(grids), deltas)
        groups["multiple"].append(values)
        if len(grids) == 2:
            groups["mixed"].append(values)
            geo = cases[0]["geometry"]
            width, height = cases[0]["source_wh"]
            a_cells = geo["rres20"]["pixels"] // 784
            target = ceil(1.24 * a_cells) * 784
            new_h, new_w = resize(height, width, factor=28, min_pixels=target, max_pixels=target)
            mixed_geometry.append((geo["uniform118"]["tokens"], new_h * new_w // 784))
    score = {}
    for kind, cases in groups.items():
        questions = 2 * len(cases)
        score[kind] = {"parents": len(cases), "questions": questions,
                       "best_existing_rule_pct": 100 * sum(a for _, a, _, _, _ in cases) / questions,
                       "shared18_pct": 100 * sum(c for _, _, c, _, _ in cases) / questions,
                       "shared18_minus_baseline": paired_stats((pid, delta) for pid, *_, outcomes in cases
                                                               for delta in outcomes),
                       "strong_baseline_encodes_with_legal_same_grid_cache": sum(cost for _, _, _, cost, _ in cases),
                       "one_shared_grid_encodes": len(cases)}
    changes = [high-old for old, high in mixed_geometry]
    return score, {"proposed_mixed_plus24_mean_incremental_visual_K": float(np.mean(changes)),
                   "proposed_mixed_plus24_same_K": sum(change == 0 for change in changes),
                   "proposed_mixed_plus24_larger_K": sum(change > 0 for change in changes),
                   "proposed_mixed_plus24_smaller_K": sum(change < 0 for change in changes)}


def latency_proxy(ledger):
    timings = defaultdict(dict)
    with sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        for uid, arm, repeat, payload in db.execute(
                "SELECT id, arm, repeat, payload_json FROM records WHERE kind='timing' AND arm IN ('A','C')"):
            row = json.loads(payload)
            if row["resource"]["resource_competed"] or row["generated_tokens"] != 16:
                raise ValueError("Historical timing fixture differs from its exact fixed-16 uncontended contract")
            timings[uid, repeat][arm] = row["elapsed_ms"], row["stage_milliseconds"]["vision_encoder"]
    if len(timings) != 24 or any(rows.keys() != {"A", "C"} for rows in timings.values()):
        raise ValueError("Missing historical paired measurements")
    stock_a = np.mean([row["A"][0] for row in timings.values()])
    stock_c = np.mean([row["C"][0] for row in timings.values()])
    vision_c = np.mean([row["C"][1] for row in timings.values()])
    return {"scope": "Arithmetic proxy from observed isolated A/C requests, not an executed two-question cache",
            "fixed_length_timing_parents": len({uid for uid, _ in timings}), "timing_pairs": len(timings),
            "observed_mean_native_ms": stock_a, "observed_mean_high_ms": stock_c,
            "observed_mean_high_visual_encoder_ms": vision_c,
            "proxy_mixed_pair_ms_without_reuse": stock_a + stock_c, "proxy_shared_high_pair_ms": 2 * stock_c - vision_c,
            "proxy_available_ms_before_reuse_overhead": stock_a - stock_c + vision_c}


def fresh_source_counts():
    from scripts.rres_axis_confirm.data import RUN as CONFIRM, TEXT, checked_roster, historical_registry, val_and_train_rows
    from scripts.rres_axis_sampling.data import extend_registry

    confirm, witness = checked_roster(CONFIRM, 2048)
    history, _ = historical_registry()
    extend_registry(history, confirm, witness["manifest"])
    candidates = defaultdict(list)
    for row in val_and_train_rows(sorted(TEXT.glob("train-*.parquet")), "train").values():
        parent = row["image_id"]
        if parent not in history.parents:
            candidates[parent].append(question_hints(row["question"])["text_readout"])
    multiple = Counter("mixed" if len(set(roles)) == 2 else "two_readout" if roles[0] else "two_native"
                       for roles in candidates.values() if len(roles) >= 2)
    return {"available_parent_ids_before_exact_and_near_image_checks": len(candidates),
            "candidate_parent_roles_with_at_least_two_questions": dict(multiple),
            "axis_confirmation_exclusion_source_manifest": witness["manifest"],
            "axis_confirmation_exclusion_source_sha256": witness["manifest_sha256"],
            "running_confirmation_answers_or_annotations_read": False,
            "scope": "Source metadata counts before image identity screening and enrollment only"}


def analyze(run):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    val, val_sources = stock_rows()
    train, train_sources = train_rows()
    shared, new_geometry = shared_image_replay(val.values(), smart_resize)
    ledger = VAL / "requests.sqlite"
    report = {
        "scope": "Completed historical VAL and previously used project TRAIN outcomes only. Current confirmation manifest is used solely to exclude source identities from a metadata feasibility count.",
        "sources_sha256": {str(path): sha(path) for path in [*val_sources, *train_sources, ledger]},
        "font_readout_historical_deltas": {"VAL": readout_geometry(val.values()),
                                            **{name: readout_geometry(rows) for name, rows in train.items()}},
        "historical_vertical_minus_horizontal_steps": marginal_axis(val.values()),
        "shared_grid_old_quality_and_exact_encode_counts": shared,
        "source_only_proposed_geometry": new_geometry,
        "future_source_availability": fresh_source_counts(),
        "historical_mixed_pair_latency_proxy": latency_proxy(ledger),
    }
    path = run / "replay_v2.json"
    if path.exists() and read(path) != report:
        raise ValueError(f"Preserving a differing earlier report at {path}")
    if not path.exists():
        save(path, report)
    return path


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(analyze(parser.parse_args().run_dir.resolve()))
