"""Score paired natural questions on identical within-arm visual inputs."""

from math import comb

import numpy as np

from scripts.rres_roi_readout.stvqa_dual_union_worker import ARMS, score_family, verify_family
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import delta_stats


def audit_and_score_family(photo, requests, expected):
    ids = {question["id"] for question in photo["questions"]}
    if set(requests) != ids or any(set(arms) != set(ARMS) for arms in requests.values()):
        raise ValueError(f"Incomplete original-question pairs at {photo['id']}")
    verify_family(requests, expected=expected)
    return score_family(photo, requests)


def exact_mcnemar(wins, losses):
    discordant = wins + losses
    if not discordant:
        return 1.0
    return min(1., 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)


def compare_families(rows):
    count = len(rows)
    if count not in (16, 24) or count != len({row["parent"] for row in rows}):
        raise ValueError("The pilot requires 16 or 24 independent parents")
    values = {}
    for arm in ARMS:
        scores = [row["arms"][arm] for row in rows]
        values[arm] = {metric: np.asarray([score[metric] for score in scores], dtype=float)
                       for metric in ("both_exact", "same_target_output")}
        for metric in ("target_exact", "anls", "other_target_exact"):
            values[arm][f"per_question_{metric}"] = np.asarray([
                sum(row[metric] for row in score["questions"].values()) / 2 for score in scores])
    take = np.random.default_rng(20261202).integers(count, size=(10_000, count))
    comparisons = {}
    for metric in values["context_sourcecrop"]:
        delta = values["context_sourcecrop"][metric] - values["context_lowcrop"][metric]
        comparisons[metric] = delta_stats(delta, delta[take].mean(axis=1))
        if metric == "both_exact":
            comparisons[metric]["exact_two_sided_mcnemar_p"] = exact_mcnemar(int((delta > 0).sum()), int((delta < 0).sum()))
    primary = comparisons["both_exact"]
    return {"parents": count, "question_count": 2 * count,
            "by_arm": {arm: {metric: float(100 * series.mean()) for metric, series in scores.items()} for arm, scores in values.items()},
            "source_minus_low": comparisons,
            "expand_gate_passed": primary["delta_pp"] >= 10. and primary["ci95_pp"][0] > 0.}
