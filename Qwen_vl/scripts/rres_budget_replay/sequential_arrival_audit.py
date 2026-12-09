"""Summarize parent-paired first and second latency in a terminal sequential trial."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
from shutil import copy2
import sqlite3

from scripts.rres_counterfactual_train.report import time_comparison
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_budget_replay import sequential_arrival as trial


METRICS = ("first_arrival_to_answer", "second_arrival_to_answer", "both_answers_wall")


def timing_by_parent(run, digest):
    items = trial.panel(run).items
    report = read(run / "analysis/report.json")
    ledger = run / "requests.sqlite"
    if report["freeze_sha256"] != digest or report["ledger_sha256"] != sha(ledger):
        raise ValueError("Official results do not refer to this terminal causal trial")
    by_key = defaultdict(dict)
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for uid, arm, rep, raw in db.execute("SELECT id,arm,repeat,payload_json FROM records WHERE kind='timing'"):
            if arm in by_key[uid, rep]:
                raise ValueError("A qualified timing trial is duplicated")
            by_key[uid, rep][arm] = json.loads(raw)
    if len(by_key) != 2 * trial.SESSION_COUNT:
        raise ValueError("No complete paired timing census")
    groups = defaultdict(lambda: defaultdict(list))
    for (uid, repeat), arms in by_key.items():
        if set(arms) != set(trial.ARMS):
            raise ValueError("A timing comparison lost one of its arms")
        base, reuse = [arms[key] for key in trial.ARMS]
        first, second = base["requests"]
        distinct = first["requested_action"] != second["requested_action"]
        group = ("high_then_native" if first["requested_action"] == trial.HIGH else "native_then_high") if distinct else "same_grid"
        if ((base["vision_encoder_calls"], reuse["vision_encoder_calls"])
                != (2 if distinct else 1, 2 if group == "native_then_high" else 1)):
            raise ValueError("Observed encoder counts disagree with the causal routes")
        observation = {arm: dict(zip(METRICS, (
            row["requests"][0]["arrival_to_answer_seconds"], row["requests"][1]["arrival_to_answer_seconds"],
            row["pair_elapsed_seconds"]), strict=True)) for arm, row in arms.items()}
        groups[group][items[uid]["parent"]].append(observation)
    return groups


def summarize(run):
    digest = verify_freeze(run)
    groups = timing_by_parent(run, digest)
    if {name: len(group) for name, group in groups.items()} != {"high_then_native": 12, "native_then_high": 12, "same_grid": 2}:
        raise ValueError("The authentic parent clusters changed")
    summaries = {}
    for group, parents in groups.items():
        arms = {arm: {metric: [[record[arm][metric] for record in replicates] for replicates in parents.values()]
                      for metric in METRICS} for arm in trial.ARMS}
        summaries[group] = {"parents": len(parents), "timing_ratios": {
            metric: time_comparison(arms[trial.REUSE][metric], arms[trial.BASELINE][metric]) for metric in METRICS}}
    out = run / "paired_audit"
    out.mkdir(exist_ok=False)
    report = out / "timing.json"
    save(report, {"scope": "Terminal paired controlled arrival. Replicates and both orders of a same-grid parent stay together. "
                           "A ratio below one favors reusing the existing high resolution.",
                  "run_freeze_sha256": digest, "groups": summaries})
    scripts = [Path(copy2(__file__, out / Path(__file__).name)), Path(trial.__file__)]
    files = [*scripts, report, *(run / name for name in ("analysis/report.json", "status.json", "requests.sqlite", "freeze.json"))]
    save(out / "freeze.json", {"files": [{"path": str(file), "sha256": sha(file)} for file in files]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=trial.RUN)
    summarize(parser.parse_args().run_dir.resolve())
