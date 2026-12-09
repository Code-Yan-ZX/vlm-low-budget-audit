"""Project fixed-16 timing on the untouched two-grid TAT-DQA arrival panel."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from shutil import copy2

from scripts.rres_budget_replay import residency_policy as policy
from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_budget_replay"
CALIBRATION = ROOT / "tatdqa_cache_cost_calibration16_20261203"
CONFIRMATION = ROOT / "cpu_tatdqa_six_question_confirmation_20261203"
OUTPUT = ROOT / "cpu_tatdqa_two_grid_calibrated_replay_20261203"
NATIVE, HIGH = policy.NATIVE, policy.HIGH


def replay(episodes, estimate, rule):
    counts = Counter()
    for episode in episodes:
        resident = set()
        chooser = policy.RebuildPolicy()
        for desired in episode:
            served = desired
            if rule == "calibrated":
                served = chooser.select(desired, resident, estimate, both_fit=True)
            elif rule == "opportunistic" and desired == NATIVE and NATIVE not in resident and HIGH in resident:
                served = HIGH
            grade = "native" if served == NATIVE else "high"
            state = "warm" if served in resident else "cold"
            counts[f"{state}_{grade}"] += 1
            counts["substitutions"] += served != desired
            resident.add(served)
    return dict(counts)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    out = cli.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    calibration_pin, confirmation_pin = verify_freeze(CALIBRATION), verify_freeze(CONFIRMATION)
    calibration = CALIBRATION / "analysis/report.json"
    report = read(calibration)
    if (read(CALIBRATION / "status.json")["stage"] != "inference_complete" or report["freeze_sha256"] != calibration_pin
            or sha(CALIBRATION / "requests.sqlite") != report["ledger_sha256"] or report["fixed_tokens"] != 16):
        raise ValueError("Expected a complete, ledger-bound timing calibration")
    items = read(CONFIRMATION / "manifest.json")["items"]
    episodes = []
    for item in items.values():
        actions = []
        for event in item["events"]:
            path = CONFIRMATION / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError(f"A registered event changed at {path}")
            actions.append(read(path)["stock_action"])
        episodes.append(actions)
    if len(episodes) != 38 or any(len(episode) != 6 for episode in episodes):
        raise ValueError("Expected all 38 six-question arrival orders")

    phases = report["mean_phase_ms_by_arm"]
    costs = {arm: values["arrival_to_answer_ms"] for arm, values in phases.items()}
    estimate = policy.Latency(costs["cold_native"], costs["warm_native"], costs["cold_high"], costs["warm_high"])
    outcomes = {}
    for name in ("exact", "opportunistic", "calibrated"):
        counts = replay(episodes, estimate, name)
        times = sum(counts.get(arm, 0) * value for arm, value in costs.items())
        outcomes[name] = {"counts": counts, "fixed_16_ms_total": times}
    for outcome in outcomes.values():
        baseline = outcomes["exact"]["fixed_16_ms_total"]
        outcome["change_ms_per_turn"] = (outcome["fixed_16_ms_total"] - baseline) / 228
        outcome["ratio_to_exact"] = outcome["fixed_16_ms_total"] / baseline

    out.mkdir(parents=True)
    summary = out / "report.json"
    save(summary, {"scope": ("Projection only. Uses averaged same-query timing of eight development pages and the "
                             "untouched panel of controlled author-question orders with room for both grids. It assumes equal 16-token "
                             "generation and ignores inter-session contention, quality and reception gaps."),
                   "training": False, "gpu_requests": 0, "confirmation_answer_reads": 0,
                   "calibration_freeze": calibration_pin, "confirmation_freeze": confirmation_pin,
                   "calibration_ms_by_arm": costs, "arms": outcomes})
    files = (calibration, CALIBRATION / "status.json", CALIBRATION / "freeze.json", CONFIRMATION / "freeze.json",
             CONFIRMATION / "manifest.json", summary, *(Path(copy2(path, out)) for path in (__file__, policy.__file__)))
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in files]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    main()
