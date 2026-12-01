"""Small scientific regression cases; no GPU and no model dependencies."""
import copy
import json

import numpy as np
import pytest

from scripts.context_substitution.analysis import ARMS, build_report


def panel(parent_counts=(4, 4, 4)):
    scores = dict(full1024=.90, rres256=.64, dense_keep=.80, sparse_keep=.60,
                  lr_context=.72, zero_context=.68, wrong_context=.68, mixed_context=.70)
    timing = {"dense_keep": (200, 300), "lr_context": (150, 220), "rres256": (145, 215)}
    roster, rows = [], []
    for domain, count in zip(("Doc", "Text", "Info"), parent_counts):
        for i in range(count):
            item = dict(dataset=domain, item_id=f"{domain}-{i}", parent_id=f"{domain}-parent-{i}")
            roster.append(item)
            for arm in ARMS:
                row = dict(**item, arm=arm, phase="screen", score=scores[arm], truncated=False)
                if arm in timing:
                    ttft, total = timing[arm]
                    row["timing"] = dict(ttft_ms=ttft, total_ms=total,
                                         source="independent_dev_panel", fixed_tokens=16)
                rows.append(row)
    return roster, rows


def report(rows, roster, **kwargs):
    options = dict(expected_items=roster, expected_per_dataset=4,
                   bootstrap_samples=1000, seed=91, timing_scope="deployment")
    options.update(kwargs)
    return build_report(rows, **options)


def set_score(rows, arm, score):
    for row in rows:
        if row["arm"] == arm:
            row["score"] = score


def test_complete_screen_go_means_confirmation_not_training_and_does_not_mutate():
    roster, rows = panel()
    original = copy.deepcopy(rows)
    result = report(rows, roster)
    assert result["decision"] == "go"
    assert result["mechanism"]["decision"] == result["deployability"]["decision"] == "go"
    assert result["gap_recovery"]["macro"]["recovery_fraction"] == pytest.approx(.6)
    assert result["paired_comparisons"]["dense_keep_vs_sparse_keep"]["macro"]["ci_pp"] == pytest.approx([20, 20])
    assert result["next_stage"]["action"] == "independent_confirmation"
    assert result["next_stage"]["training_started"] is False
    assert result["mechanism"]["multiplicity_corrected"] is False
    assert rows == original
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("arm,new_score,failed_gate", [
    ("dense_keep", .62, "dense_sparse_gap_at_least_3pp_with_positive_ci"),
    ("dense_keep", .90, "lr_recovers_at_least_half_gap_with_positive_gain_ci"),
    ("zero_context", .71, "lr_beats_zero_context_by_2pp"),
    ("wrong_context", .71, "lr_beats_wrong_context_by_2pp"),
    ("mixed_context", .715, "lr_beats_mixed_context_by_1pp"),
])
def test_each_mechanism_gate_can_stop_an_otherwise_complete_panel(arm, new_score, failed_gate):
    roster, rows = panel()
    set_score(rows, arm, new_score)
    result = report(rows, roster)
    assert result["decision"] == "stop"
    assert result["coverage"]["complete"]
    assert failed_gate in result["mechanism"]["reasons"]


def test_positive_mean_gap_with_ci_crossing_zero_does_not_pass():
    roster, rows = panel()
    # Parent deltas [-.3, -.3, .4, .4] have a positive five-point mean,
    # but the experiment cannot establish a positive gap on four parents.
    for row in rows:
        if row["arm"] == "dense_keep":
            row["score"] = .30 if int(row["item_id"].split("-")[-1]) < 2 else 1.0
    result = report(rows, roster)
    gap = result["paired_comparisons"]["dense_keep_vs_sparse_keep"]["macro"]
    assert gap["delta_pp"] == pytest.approx(5)
    assert gap["ci_pp"][0] < 0
    assert result["mechanism"]["decision"] == "stop"


def test_positive_macro_does_not_hide_a_worst_domain_drop_over_two_points():
    roster, rows = panel()
    for row in rows:
        if row["arm"] == "lr_context":
            row["score"] = .57 if row["dataset"] == "Doc" else .90
    result = report(rows, roster)
    gain = result["paired_comparisons"]["lr_context_vs_sparse_keep"]["macro"]
    assert gain["delta_pp"] == pytest.approx(19)
    assert gain["ci_pp"][0] > 0
    assert result["decision"] == "stop"
    assert result["mechanism"]["reasons"] == ["lr_worst_domain_vs_sparse_at_least_minus_2pp"]
    # The inclusive -2pp boundary passes the additional domain gate.
    for row in rows:
        if row["arm"] == "lr_context" and row["dataset"] == "Doc":
            row["score"] = .58
    assert report(rows, roster)["decision"] == "go"


@pytest.mark.parametrize("fault", ["missing", "error_with_numeric_score", "duplicate", "wrong_parent", "missing_whole_item", "bad_score"])
def test_missing_or_invalid_predictions_hold_without_complete_case_claim(fault):
    roster, rows = panel()
    index = next(i for i, row in enumerate(rows) if row["arm"] == "lr_context")
    if fault == "missing":
        rows.pop(index)
    elif fault == "error_with_numeric_score":
        rows[index]["error"] = "CUDA allocation failed; raw evidence retained"
    elif fault == "duplicate":
        rows.append(copy.deepcopy(rows[index]))
    elif fault == "wrong_parent":
        rows[index]["parent_id"] = "another_document"
    elif fault == "missing_whole_item":
        rows = [r for r in rows if (r["dataset"], r["item_id"]) != (roster[0]["dataset"], roster[0]["item_id"])]
    else:
        rows[index]["score"] = float("nan")
    result = report(rows, roster)
    assert result["decision"] == "hold"
    assert not result["coverage"]["complete"]
    assert result["paired_comparisons"]["lr_context_vs_sparse_keep"]["macro"]["delta_pp"] is None
    assert result["scores"]["lr_context"]["macro_percent"] is None
    if fault == "error_with_numeric_score":
        assert result["coverage"]["error_rows"][0]["error"] == rows[index]["error"]
    json.dumps(result, allow_nan=False)


def test_truncated_zero_scored_answer_stays_in_primary_denominator():
    roster, rows = panel()
    index = next(i for i, r in enumerate(rows) if r["arm"] == "lr_context")
    rows[index].update(score=0.0, truncated=True)
    result = report(rows, roster)
    assert result["coverage"]["complete"]
    assert result["coverage"]["arms"]["lr_context"]["valid_items"] == 12
    assert result["coverage"]["truncated_rows"][0]["retained_in_primary"]
    # Three domains receive equal weight: (.54 + .72 + .72) / 3.
    assert result["scores"]["lr_context"]["macro_percent"] == pytest.approx(66)
    assert result["decision"] == "stop"


def test_macro_weights_domains_equally_even_with_unequal_qa_counts():
    roster, rows = panel((4, 8, 12))
    for row in rows:
        if row["arm"] == "lr_context":
            row["score"] = {"Doc": .9, "Text": .6, "Info": .3}[row["dataset"]]
    result = report(rows, roster, expected_per_dataset=None)
    assert result["scores"]["lr_context"]["macro_percent"] == pytest.approx(60)
    assert result["scores"]["lr_context"]["macro_percent"] != pytest.approx(50)


def test_bootstrap_resamples_source_parents_not_questions_and_is_paired():
    # Two source documents: one has three identical questions, one has one.
    # Parent bootstrap of deltas {0,0,0,1} has outcomes {0,.25,1}; ordinary
    # QA resampling has an upper 95% endpoint of .75. Thus this checks the
    # estimand and clustering without reconstructing the implementation.
    roster, rows = [], []
    for i, parent in enumerate(("a", "a", "a", "b")):
        item = dict(dataset="D", item_id=str(i), parent_id=parent)
        roster.append(item)
        for arm in ARMS:
            rows.append(dict(**item, arm=arm, phase="screen", score=float(parent == "b") if arm == "lr_context" else 0.0))
    result = report(rows, roster, datasets=("D",), expected_domain_count=1,
                    expected_per_dataset=2, bootstrap_samples=10000)
    contrast = result["paired_comparisons"]["lr_context_vs_sparse_keep"]["macro"]
    assert contrast["delta_pp"] == 25
    assert contrast["ci_pp"] == [0, 100]
    assert result["gap_recovery"]["macro"]["recovery_fraction"] is None
    # Identical arm scores must give an exactly zero paired interval despite
    # variation between source documents.
    for row in rows:
        if row["arm"] == "sparse_keep":
            row["score"] = float(row["parent_id"] == "b")
    paired = report(rows, roster, datasets=("D",), expected_domain_count=1, expected_per_dataset=2)
    assert paired["paired_comparisons"]["lr_context_vs_sparse_keep"]["macro"]["ci_pp"] == [0, 0]


def test_row_order_and_other_phases_do_not_change_paired_results():
    roster, rows = panel()
    baseline = report(rows, roster)
    rng = np.random.default_rng(10)
    rng.shuffle(rows)
    rows.append(dict(rows[0], phase="confirm", score=0))
    result = report(rows, roster)
    assert result["paired_comparisons"] == baseline["paired_comparisons"]
    assert result["provenance"]["selected_rows_sha256"] == baseline["provenance"]["selected_rows_sha256"]
    assert result["provenance"]["input_rows_sha256"] != baseline["provenance"]["input_rows_sha256"]


def test_timing_scope_and_missing_timing_cannot_authorize_confirmation():
    roster, rows = panel()
    diagnostic = report(rows, roster, timing_scope="diagnostic")
    assert diagnostic["mechanism"]["decision"] == "go"
    assert diagnostic["decision"] == diagnostic["deployability"]["decision"] == "hold"
    next(r for r in rows if r["arm"] == "lr_context").pop("timing")
    missing = report(rows, roster)
    assert missing["coverage"]["complete"]
    assert missing["decision"] == "hold"
    assert "incomplete_valid_dev_timing:Doc:lr_context" in missing["deployability"]["reasons"]


def test_cost_gates_can_stop_good_mechanism_and_report_rres_domination():
    roster, rows = panel()
    set_score(rows, "rres256", .75)
    for row in rows:
        if row["arm"] == "rres256":
            row["timing"].update(ttft_ms=120, total_ms=180)
    result = report(rows, roster)
    assert result["mechanism"]["decision"] == "go"
    assert result["decision"] == "stop"
    assert result["deployability"]["rres_point_estimate_dominates_lr"]
    assert not result["deployability"]["gates"][1]["passed"]


def test_rres_speed_route_and_inclusive_boundaries():
    roster, rows = panel()
    set_score(rows, "rres256", .72)
    for row in rows:
        if row["arm"] == "lr_context":
            row["timing"].update(ttft_ms=90, total_ms=100)
        elif row["arm"] == "rres256":
            row["timing"].update(ttft_ms=100, total_ms=100)
    result = report(rows, roster)
    assert result["decision"] == "go"
    gate = result["deployability"]["gates"][1]
    assert gate["speed_route_passed"] and not gate["quality_route_passed"]
    # Quality route accepts equality at +2pp, 110% TTFT, 105% total16.
    set_score(rows, "rres256", .70)
    for row in rows:
        if row["arm"] == "lr_context":
            row["timing"].update(ttft_ms=110, total_ms=105)
    boundary = report(rows, roster)
    assert boundary["decision"] == "go"
    assert boundary["deployability"]["gates"][1]["quality_route_passed"]


def test_dense_latency_savings_are_an_independent_necessary_gate():
    roster, rows = panel()
    for row in rows:
        if row["arm"] == "dense_keep":
            row["timing"].update(ttft_ms=150, total_ms=220)
    result = report(rows, roster)
    assert result["mechanism"]["decision"] == "go"
    assert result["decision"] == "stop"
    assert result["deployability"]["gates"][1]["passed"]
    assert not result["deployability"]["gates"][0]["passed"]


def test_default_parent_count_missing_domain_empty_panel_and_confirm_guard():
    roster, rows = panel()
    small = build_report(rows, expected_items=roster, bootstrap_samples=20)
    assert small["decision"] == "hold"
    assert any("expected:100" in issue for issue in small["coverage"]["roster_problems"])
    empty = build_report([], bootstrap_samples=20, timing_scope="deployment")
    assert empty["decision"] == "hold"
    missing_domain = report(rows, roster, datasets=("Doc", "Text", "Info", "Absent"), expected_domain_count=4)
    assert missing_domain["decision"] == "hold"
    confirm_rows = [dict(row, phase="confirm") for row in rows]
    confirm = report(confirm_rows, roster, phase="confirm")
    assert confirm["decision"] == "hold"
    assert any("screen_only" in reason for reason in confirm["reasons"])
    assert confirm["confirmation_summary"]["mechanism_thresholds_match"]
    assert confirm["confirmation_summary"]["cost_thresholds_match"]
    assert "no new promotion" in confirm["confirmation_summary"]["scope"]
