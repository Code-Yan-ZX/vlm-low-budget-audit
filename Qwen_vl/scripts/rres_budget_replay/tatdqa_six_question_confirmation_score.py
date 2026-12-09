"""Score only the terminal report-disjoint six-question TAT-DQA confirmation."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
from random import Random
from shutil import copy2
import sqlite3
from statistics import mean

from scripts.rres_budget_replay import tatdqa_six_question_score as official
from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = official.ROOT
INPUT = ROOT / "cpu_tatdqa_six_question_confirmation_20261203"
INPUT_PIN = "477d6a28875da69d6762b50259c8f0f9d8514919b26e2c75d3222ef1ef8fd770"
OFFICIAL_PIN = "3b79b4a2106eed7addfffc45cd709cbae78d1865f6416c890af6a5c0750d1d92"
OUT = ROOT / "cpu_tatdqa_six_question_confirmation_score_20261203"
RUN = ROOT / "tatdqa_six_question_confirmation_two_grid_20261203"
COUNTS = {"gate": 8, "gate_reference": 4, "warmup": 2, "timing": 40, "qa": 76}
ARMS = official.ARMS
QA_CAP, FIXED_CAP = 128, 16
NATIVE, HIGH = "rres20", "uniform118"
BYTE_BUDGET = 4 * 1024**2


def registered_inputs():
    if verify_freeze(INPUT) != INPUT_PIN or verify_freeze(official.OUT) != OFFICIAL_PIN:
        raise ValueError("A frozen confirmation workload or publisher scoring dependency changed")
    if sha(Path(official.__file__)) != sha(official.OUT / Path(official.__file__).name):
        raise ValueError("The original scorer changed after it was frozen")
    source = read(INPUT / "manifest.json")
    plans, targets = source["items"], read(INPUT / "targets_private.json")
    parents = {row["parent"] for row in plans.values()}
    if len(plans) != 38 or len(parents) != 22 or len(targets) != 132 or any(len(row["events"]) != 6 for row in plans.values()):
        raise ValueError("The physical-page, chronology or original-question census changed")
    return plans, targets


def freeze(out):
    if out.exists():
        raise FileExistsError(out)
    if (RUN / "status.json").exists():
        raise ValueError("This endpoint must be frozen before confirmation inference")
    registered_inputs()
    fixtures = official.audit_fixture(official.metric_constructor(official.OUT / "publisher_tatqa"))
    out.mkdir(parents=True)
    save(out / "protocol.json", {"workload_freeze_sha256": INPUT_PIN, "publisher_metric_freeze_sha256": OFFICIAL_PIN,
         "preregistered_before_inference": True, "model_results_read": False,
         "arms": list(ARMS), "counts": COUNTS, "qa_cap": QA_CAP, "fixed_nonquality_cap": FIXED_CAP,
         "resident_visual_only_byte_budget_per_arm": BYTE_BUDGET, "max_resident_grids_per_arm": 2,
         "physical_pages": 22, "chronologies": 38, "distinct_author_questions": 132, "responses_per_arm": 228,
         "conditioning": "Known independent physical pages with six questions. Pilot and confirmation reports are disjoint. Published TRAIN source report overlap remains.",
         "prompt": "The original question plus the unchanged six-question JSON suffix from the publisher metric freeze.",
         "primary": "Official normalized answer and scale exact match on all frozen QA cells, weighted equally by physical page.",
         "secondary": "Publisher F1 and literal scale-label accuracy. Report all groups, both frozen mixed orders, and exact native requests answered using high resolution by the upgrade arm.",
         "denominator": "No missingness adjustment. Capped, empty, malformed, and out-of-range responses contribute zero. Non-QA phases receive no answer scoring.",
         "confidence_intervals": {"unit": "paired physical page after averaging registered within-page cells",
                                  "resamples": official.N_REPLICATES, "seed": official.SEED, "metrics": ["EM", "F1"]}})
    save(out / "cpu_fixture_replay.json", {"fixtures": fixtures, "model_outcomes_read": False})
    code = Path(copy2(__file__, out / Path(__file__).name))
    paths = (code, out / "protocol.json", out / "cpu_fixture_replay.json", INPUT / "freeze.json", INPUT / "manifest.json",
             INPUT / "targets_private.json", official.OUT / "freeze.json")
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p), "size": p.stat().st_size} for p in paths]})
    print(verify_freeze(out), flush=True)


def phase_keys(runtime, plans):
    if set(runtime["qa"]) != set(plans) or len(runtime["qa"]) != 38 or len(set(runtime["gates"])) != 4 or len(set(runtime["timing"])) != 10:
        raise ValueError("The confirmation runtime schedule differs from its 38-session source")
    if set(runtime["items"]) != set(plans) or not set(runtime["gates"] + runtime["timing"]) <= set(plans):
        raise ValueError("The confirmation runtime references unregistered sessions")
    for uid, row in plans.items():
        actual = runtime["items"][uid]
        for key in ("id", "parent", "chronology", "stratum", "events", "geometry", "image_sha256"):
            if actual[key] != row[key]:
                raise ValueError(f"Runtime parent or author identity differs at {uid}/{key}")
    keys = set()
    for phase, source, arms, repeats, cap in (
        ("gate", runtime["gates"], ARMS, 1, FIXED_CAP),
        ("gate_reference", runtime["gates"], ("isolated_stock",), 1, FIXED_CAP),
        ("warmup", runtime["timing"][:1], ARMS, 1, FIXED_CAP),
        ("timing", runtime["timing"], ARMS, 2, FIXED_CAP),
        ("qa", runtime["qa"], ARMS, 1, QA_CAP),
    ):
        keys.update((phase, uid, plans[uid]["parent"], "TATDQA_DEV", arm, repeat, cap)
                    for uid in source for arm in arms for repeat in range(repeats))
    return keys


def terminal_qa(out, run, plans):
    # Validate metadata and non-answer phase rows before loading any answer payload.
    status = read(run / "status.json")
    digest = verify_freeze(run)
    stage, manifest = read(run / "stage.json"), read(run / "manifest.json")
    if (status["stage"] != "inference_complete" or status["counts"] != COUNTS or status["freeze_sha256"] != digest
            or stage["expected_counts"] != COUNTS or stage["training"] or stage["source_freeze_sha256"] != INPUT_PIN
            or stage["evaluator_freeze_sha256"] != sha(out / "freeze.json") or stage["cache_mode"] != "vision"
            or stage["residency_policy"] != "two_grid_equal_bytes" or stage["byte_budget"] != BYTE_BUDGET or stage["max_grids"] != 2
            or stage["natural_cap"] != QA_CAP or stage["fixed_decode_tokens"] != FIXED_CAP):
        raise ValueError("Only the complete unchanged GPU confirmation may be scored")
    pins = {Path(row["path"]).resolve(): row.get("sha256") for row in read(run / "freeze.json")["files"]}
    if pins.get((out / "freeze.json").resolve()) != sha(out / "freeze.json") or pins.get((INPUT / "freeze.json").resolve()) != INPUT_PIN:
        raise ValueError("The inference freeze does not bind this workload and scoring contract")
    gate = read(run / "gpu_gates.json")
    if gate["passed"] is not True or set(gate["items"]) != set(manifest["gates"]):
        raise ValueError("Authorization requires the four archived GPU gate identities to pass")
    ledger = run / "requests.sqlite"
    wal = ledger.with_name(ledger.name + "-wal")
    if wal.is_file() and wal.stat().st_size:
        raise ValueError("Confirmation SQLite must be finally checkpointed before CPU scoring")
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        expected = phase_keys(manifest, plans)
        rows = list(db.execute("SELECT kind,id,parent,dataset,arm,repeat,cap FROM records"))
        if (len(rows) != len(expected) or set(rows) != expected or Counter(r[0] for r in rows) != COUNTS
                or db.execute("PRAGMA quick_check").fetchone() != ("ok",)):
            raise ValueError("Phase identities, caps, arms, replicates or terminal SQLite integrity changed")
        return list(db.execute("SELECT id,arm,payload_json FROM records WHERE kind='qa'")), ledger, digest


def paired_rows(raw, plans, targets):
    constructor = official.metric_constructor(official.OUT / "publisher_tatqa")
    rows, pairs = [], defaultdict(dict)
    for uid, arm, payload in raw:
        item, run = plans[uid], json.loads(payload)
        if run["chronology"] != item["chronology"] or len(run["requests"]) != 6:
            raise ValueError(f"The frozen six-event chronology was not produced at {uid}/{arm}")
        end = 0
        resident = set()
        for position, (event, entry) in enumerate(zip(item["events"], run["requests"], strict=True), 1):
            path = INPUT / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError(f"Authored event bytes changed: {path}")
            question, result = read(path), entry["request"]
            qid, action, desired = question["id"], entry["action"], question["stock_action"]
            arrival, finish = entry["arrival_seconds"], entry["answer_ready_seconds"]
            expected_action = HIGH if arm == ARMS[1] and desired == NATIVE and NATIVE not in resident and HIGH in resident else desired
            if ((entry["position"], entry["question_id"], entry["requested_action"]) != (position, qid, desired)
                    or not end <= arrival < finish <= run["pair_elapsed_seconds"]
                    or result["status"] != "complete" or result["deadline_exceeded_on_return"]
                    or action != expected_action or entry["native_hit_before"] != (NATIVE in resident)
                    or entry["high_hit_before"] != (HIGH in resident) or entry["cache"]["cache_hit"] != (action in resident)
                    or not entry["admit"] or not 0 <= entry["retained_bytes"] <= BYTE_BUDGET
                    or position == 6 and entry["retained_bytes"] != 0 or result["generated_tokens"] > QA_CAP
                    or official.prompt_for(question["question"]) not in result["rendered_prompt"]
                    or result["actual_keep_tokens"] != item["geometry"][action]["tokens"]):
                raise ValueError(f"Matched original, causal arrival, route, prompt or cap changed at {uid}/{position}/{arm}")
            end = finish
            resident.add(action)
            parsed = official.score_reply(constructor, targets[qid], result["text"], result["truncated"])
            row = {"parent": item["parent"], "session": uid, "chronology": item["chronology"], "stratum": item["stratum"],
                   "arm": arm, "order_position": position, "question_id": qid, "requested_action": desired,
                   "actual_action": action, "answer_type": targets[qid]["answer_type"], "gold_scale": targets[qid]["scale"] or "none"} | parsed
            rows.append(row)
            pairs[uid, qid, position][arm] = row
    if len(rows) != 456 or len(pairs) != 228 or any(set(pair) != set(ARMS) for pair in pairs.values()):
        raise ValueError("All 456 individual QA responses and 228 paired cells are required")
    return rows, list(pairs.values())


def summary(pairs):
    report = official.balanced_summary(pairs)
    if not pairs:
        return report
    effects = defaultdict(list)
    for pair in pairs:
        effects[pair[ARMS[0]]["parent"]].append(pair[ARMS[1]]["official_f1"] - pair[ARMS[0]]["official_f1"])
    differences = [mean(effects[parent]) for parent in sorted(effects)]
    rng = Random(official.SEED)
    boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(official.N_REPLICATES))
    return report | {"reuse_minus_baseline_f1": mean(differences), "parent_bootstrap_f1_95_percent": [
        boot[int(.025 * official.N_REPLICATES)], boot[int(.975 * official.N_REPLICATES) - 1]]}


def score(out, run):
    checksum = verify_freeze(out)
    if sha(Path(__file__)) != sha(out / Path(__file__).name):
        raise ValueError("The confirmation scorer differs from its frozen version")
    plans, targets = registered_inputs()
    file = out / "analysis/report.json"
    if file.exists():
        raise FileExistsError(file)
    raw, ledger, digest = terminal_qa(out, run, plans)
    rows, pairs = paired_rows(raw, plans, targets)
    subsets = {"all_registered": pairs}
    for key in ("mixed", "all_native", "all_high", "native_first", "high_first"):
        field = "chronology" if key.endswith("_first") else "stratum"
        subsets[key] = [pair for pair in pairs if pair[ARMS[0]][field] == key]
    subsets["changed_to_high"] = [pair for pair in pairs if pair[ARMS[0]]["actual_action"] == NATIVE and pair[ARMS[1]]["actual_action"] == HIGH]
    for order in ("native_first", "high_first"):
        subsets[f"changed_to_high/{order}"] = [pair for pair in subsets["changed_to_high"] if pair[ARMS[0]]["chronology"] == order]
    save(file, {"protocol_freeze_sha256": checksum, "run_freeze_sha256": digest, "ledger_sha256": sha(ledger),
                "scored_physical_pages": 22, "responses_per_arm": 228,
                "summary": {key: summary(value) for key, value in subsets.items()}, "rows": rows})
    paths = (out / "freeze.json", INPUT / "freeze.json", official.OUT / "freeze.json", run / "freeze.json", run / "status.json", ledger, file)
    save(out / "analysis/scored_freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in paths]})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.out.resolve())
    else:
        score(args.out.resolve(), args.run_dir.resolve())


if __name__ == "__main__":
    main()
