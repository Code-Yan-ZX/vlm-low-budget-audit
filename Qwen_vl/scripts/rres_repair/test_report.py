"""CPU checks for native scoring, parent pairing and incomplete denominators."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys

import pytest


QWEN = Path(__file__).resolve().parents[2]
if str(QWEN) not in sys.path:
    sys.path.insert(0, str(QWEN))

from scripts.rres_repair import report
from scripts.hawk_full.analyze_full import OfficialMetrics
from scripts.hawk_full.storage import Journal


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def payload(item, text, elapsed=10., first=3.):
    return dict(id=item["id"], dataset=item["dataset"], parent=item["parent"],
                text=text, image_path=item["image_path"], prompt=item["prompt"],
                elapsed_ms=elapsed, elapsed_seconds=elapsed / 1000,
                first_token_seconds=first / 1000, generated_tokens=1,
                peak_allocated_bytes=123, output_token_ids=[5], truncated=False)


@pytest.fixture
def report_input(tmp_path, monkeypatch):
    run, old = tmp_path / "new", tmp_path / "old"
    items, targets = [], {}
    for dataset in ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA"):
        for index in range(8):
            uid = f"{dataset}_{index}"
            item = dict(id=uid, dataset=dataset, parent=f"{dataset}_parent{index}",
                        image_path=f"/original/{dataset}/{index}.png", prompt="Read the original question")
            items.append(item)
            answers = ["cat"] * 10 if dataset == "TextVQA_VAL" else ["100"] if dataset == "ChartQA_TEST" else ["A"]
            targets[uid] = dict(answers=answers, options={"A": "cat", "B": "dog"},
                                source_annotation_fields={"split": "test_human" if index % 2 else "test_augmented"})
    dump(run / "data/manifest.json", dict(items=items))
    dump(run / "data/targets_private.json", dict(targets=targets))
    dump(run / "training/trained_freeze.json", {})
    monkeypatch.setattr(report, "OLD_RUN", old)
    monkeypatch.setattr(report, "COUNTS", {dataset: 8 for dataset in ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA")})
    journal = Journal(run / "results.sqlite")

    def add(kind, item, arm, text="wrong", cap=2048, repeat=0, **kwargs):
        key = journal.key(kind, item, arm, repeat, cap)
        attempt = journal.begin(key)
        journal.finish(attempt, key, item, payload(item, text, **kwargs), "qualified", True)

    yield run, old, items, targets, add
    journal.close()


def test_paired_estimate_preserves_question_weights_inside_parent_clusters():
    # Ten questions on one parent must not acquire the weight of one question.
    rows = [({"parent": "many"}, {"base": 0., "new": 1.}) for _ in range(10)]
    rows.append(({"parent": "one"}, {"base": 1., "new": 0.}))
    result = report.paired_interval(rows, "base", "new")
    assert result["difference_pp"] == pytest.approx(900 / 11)
    assert result["parents"] == 2 and result["questions"] == 11
    assert result["score_improved_questions"] == 10
    assert result["score_harmed_questions"] == 1
    assert result["paired_parent_bootstrap_95ci_pp"] == pytest.approx([-100., 100.])
    assert result == report.paired_interval(rows, "base", "new")
    assert report.paired_interval(rows, "missing", "new") is None


def test_native_metrics_retain_ten_votes_chart_tolerance_and_mcq_mapping():
    metrics = OfficialMetrics()
    text = metrics.score("TextVQA_VAL", "cat", dict(answers=["cat"] * 3 + ["dog"] * 7))
    assert text["answer_vote_count"] == 10
    assert text["raw_score"] == pytest.approx(.9)
    assert metrics.score("ChartQA_TEST", "104", dict(answers=["100"]))["raw_score"] == 1.
    assert metrics.score("ChartQA_TEST", "106", dict(answers=["100"]))["raw_score"] == 0.
    mcq = dict(answers=["A"], options={"A": "cat", "B": "dog"})
    assert metrics.score("RealWorldQA", "cat", mcq)["raw_score"] == 1.
    assert metrics.score("RealWorldQA", "no answer", mcq)["raw_score"] == 0.
    with pytest.raises(ValueError, match="ten original votes"):
        metrics.score("TextVQA_VAL", "cat", dict(answers=["cat"]))


def test_partial_quality_never_presents_observed_only_as_full_score(report_input):
    run, _, items, _, add = report_input
    item = items[0]
    add("qa", item, "rres20", "cat")
    result = report.analyze(run)
    entry = result["quality"][item["dataset"]]["rres20"]
    assert entry == dict(completed=1, expected=8, complete=False, score_percent=None)
    assert all(not comparisons for comparisons in result["paired_differences"].values())
    assert result["natural_costs"][item["dataset"]]["rres20"]["requests"] == 1
    assert "partial 1/8" in (run / "analysis/report.md").read_text()


def test_complete_arm_native_scores_and_paired_contrasts(report_input):
    run, _, items, _, add = report_input
    for item in items:
        correct = {"TextVQA_VAL": "cat", "ChartQA_TEST": "100", "RealWorldQA": "A"}[item["dataset"]]
        for arm in ("rres20", "qk_targeted"):
            add("qa", item, arm, correct if arm == "qk_targeted" else "no answer")
    result = report.analyze(run)
    for dataset in report.COUNTS:
        assert result["quality"][dataset]["qk_targeted"]["score_percent"] == 100.
        assert result["quality"][dataset]["rres20"]["score_percent"] == 0.
        paired = result["paired_differences"][dataset]["qk_targeted_minus_rres20"]
        assert paired["questions"] == 8 and paired["parents"] == 8
        assert paired["difference_pp"] == 100.
    # Analysis outputs carry scores, not original answer lists or training gold.
    assert all("answers" not in row and "training_answer" not in row for row in json.loads((run / "analysis/scores.json").read_text()))


def test_fixed_latency_uses_eight_parents_three_repeats_and_median(report_input):
    run, _, items, _, add = report_input
    selected = [item for item in items if item["dataset"] == "TextVQA_VAL"]
    for item in selected:
        for repeat, elapsed in enumerate((10., 20., 3000.)):
            add("timing", item, "rres20", cap=16, repeat=repeat, elapsed=elapsed, first=elapsed / 2)
    result = report.analyze(run)
    timing = result["fixed_length_costs"]["TextVQA_VAL"]["rres20"]["16"]
    assert timing["complete"] and timing["completed"] == 24 and timing["parents"] == 8
    assert timing["elapsed_ms_parent_median"] == 20.
    assert timing["first_token_ms_parent_median"] == 10.


def test_old_outputs_are_cross_run_reference_without_paired_cost_claim(report_input):
    run, old, items, _, add = report_input
    item = items[0]
    add("qa", item, "rres20", "cat")
    old.mkdir()
    with sqlite3.connect(old / "results.sqlite") as database:
        database.execute("CREATE TABLE records(kind TEXT,id TEXT,arm TEXT,cap INTEGER,repeat INTEGER,payload_json TEXT)")
        old_payload = payload(item, "cat")
        for arm in ("full", "hawk20", "rres20"):
            database.execute("INSERT INTO records VALUES(?,?,?,?,?,?)", ("qa", item["id"], arm, 2048, 0, json.dumps(old_payload)))
    result = report.analyze(run)
    assert result["historical_cross_run_reference"]["TextVQA_VAL"]["full"]["score_percent"] is None
    assert not result["fixed_length_costs"]
    assert result["baseline_output_identity_against_historical"] == dict(compared=1, different_output_ids=0)
    assert all("full" not in key and "hawk" not in key for rows in result["paired_differences"].values() for key in rows)


def test_historical_changed_prompt_is_rejected(report_input):
    run, old, items, _, _ = report_input
    item = items[0]
    old.mkdir()
    with sqlite3.connect(old / "results.sqlite") as database:
        database.execute("CREATE TABLE records(kind TEXT,id TEXT,arm TEXT,cap INTEGER,repeat INTEGER,payload_json TEXT)")
        wrong = payload(item, "cat")
        wrong["prompt"] += " changed"
        database.execute("INSERT INTO records VALUES(?,?,?,?,?,?)", ("qa", item["id"], "full", 2048, 0, json.dumps(wrong)))
    with pytest.raises(ValueError, match="Historical reference input differs"):
        report.analyze(run)


def test_targets_are_opened_only_by_explicit_analysis_call(report_input, monkeypatch):
    run, _, _, _, _ = report_input
    accessed = []
    original = report.read
    def tracked(path):
        accessed.append(Path(path).name)
        return original(path)
    monkeypatch.setattr(report, "read", tracked)
    report.read_records(run / "results.sqlite")
    assert "targets_private.json" not in accessed
    report.analyze(run)
    assert accessed.count("targets_private.json") == 1


def test_partial_before_training_completion_keeps_attempt_costs_separate(report_input):
    run, _, items, _, add = report_input
    (run / "training/trained_freeze.json").unlink()
    add("qa", items[0], "rres20", "cat", elapsed=10.)
    # A contaminated timing return consumed work but is not an accepted latency.
    with sqlite3.connect(run / "results.sqlite") as database:
        database.execute("INSERT INTO attempts(kind,id,arm,repeat,cap,started_unix,finished_unix,status,payload_json) VALUES(?,?,?,?,?,?,?,?,?)",
                         ("timing", items[0]["id"], "rres20", 0, 16, 1., 2., "resource_competed",
                          json.dumps(payload(items[0], "cat", elapsed=500.))))
    result = report.analyze(run)
    assert result["training"] == {}
    assert result["generation_attempts_by_status"] == {"qualified": 1, "resource_competed": 1}
    assert result["natural_costs"]["TextVQA_VAL"]["rres20"]["total_request_seconds"] == .01
    assert result["fixed_length_costs"] == {}
    assert any("qualified returns only" in text for text in result["limitations"])
