"""Paired terminal six-turn timing, including cold-to-warm and warm-to-warm changes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
from shutil import copy2
import sqlite3

import numpy as np

from scripts.rres_budget_replay import tatdqa_six_question_run as trial
from scripts.rres_repair.common import read, save, sha, verify_freeze


def ratio_ci(groups):
    values = np.asarray([(len(rows), np.asarray(rows).sum(axis=0)[0], np.asarray(rows).sum(axis=0)[1]) for rows in groups.values()])
    samples = np.random.default_rng(20261203).integers(0, len(values), size=(10000, len(values)))
    draws = values[samples].sum(axis=1)
    count, base, candidate = values.sum(axis=0)
    return {"parents": len(values), "paired_observations": int(count), "baseline_mean_ms": 1000 * base / count,
            "reuse_mean_ms": 1000 * candidate / count, "ratio": candidate / base,
            "descriptive_parent_bootstrap_95": np.quantile(draws[:, 2] / draws[:, 1], [0.025, 0.975]).tolist()}


def timing(run, digest):
    panel = trial.panel(run)
    receipt = read(run / "analysis/cost_report.json")
    ledger = run / "requests.sqlite"
    if receipt["freeze_sha256"] != digest or receipt["ledger_sha256"] != sha(ledger):
        raise ValueError("The original cost report is not from the bound terminal run")
    records = defaultdict(dict)
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for uid, arm, rep, payload in db.execute("SELECT id,arm,repeat,payload_json FROM records WHERE kind='timing'"):
            if arm in records[uid, rep]:
                raise ValueError("One timing arm is duplicated")
            records[uid, rep][arm] = json.loads(payload)
    if len(records) * len(trial.ARMS) != trial.COUNTS["timing"]:
        raise ValueError("No complete paired timing records")
    groups = defaultdict(lambda: defaultdict(list))
    transitions = Counter()
    for (uid, _), v in records.items():
        a, b = (v[key] for key in trial.ARMS)
        item = panel.items[uid]
        parent = item["parent"]
        for arm in (a, b):
            if arm["resource"]["resource_competed"] or len(arm["requests"]) != 6:
                raise ValueError("Only uncontended six-answer measurement enters")
        groups["all_sessions"][parent].append((a["pair_elapsed_seconds"], b["pair_elapsed_seconds"]))
        group = item["chronology"] if item["stratum"] == "mixed" else item["stratum"]
        groups[f"sessions_{group}"][parent].append((a["pair_elapsed_seconds"], b["pair_elapsed_seconds"]))
        for position, (left, right) in enumerate(zip(a["requests"], b["requests"], strict=True)):
            if left["question_id"] != right["question_id"] or any(x["request"]["generated_tokens"] != 16 for x in (left, right)):
                raise ValueError("The timing arms differ in author question or generated length")
            if position == 0:
                category = "first_answer"
            elif left["action"] != right["action"]:
                if not right["cache"]["cache_hit"]:
                    raise ValueError("An opportunistically substituted view must already be resident")
                category = "changed_warm_to_warm" if left["cache"]["cache_hit"] else "changed_cold_to_warm"
            elif not left["cache"]["cache_hit"] and right["cache"]["cache_hit"]:
                category = "same_grid_cold_to_warm"
            else:
                category = "same_grid_no_new_hit"
            transitions[category] += 1
            groups[category][parent].append((left["arrival_to_answer_seconds"], right["arrival_to_answer_seconds"]))
    return {group: ratio_ci(parents) for group, parents in groups.items()}, transitions


def run(source):
    digest = verify_freeze(source)
    if read(source / "status.json")["stage"] != "inference_complete":
        raise ValueError("The six-question GPU ledger is still incomplete")
    values, counts = timing(source, digest)
    out = source / "paired_cost_audit"
    out.mkdir(exist_ok=False)
    report = out / "report.json"
    save(report, {"scope": "One-grid visible feature cache, fixed 16-token standalone output, controlled near-zero arrival gaps."
                           " The parent bootstrap preserves both orders and all repeats."
                           " Turn categories diagnose the mechanism within the pre-frozen timing roster.",
                  "source_run_freeze": digest, "summaries": values, "turn_categories": counts})
    code = Path(copy2(__file__, out / Path(__file__).name))
    deps = (report, code, source / "status.json", source / "requests.sqlite", source / "analysis/cost_report.json", source / "freeze.json")
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in deps]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=trial.RUN)
    run(parser.parse_args().run_dir.resolve())
