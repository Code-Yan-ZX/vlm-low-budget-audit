"""Freeze and apply the publisher's exact-match evaluator to six-question sessions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from random import Random
from shutil import copy2
import sqlite3
from statistics import mean
import sys
from urllib.request import urlopen

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_budget_replay"
WORKLOAD = ROOT / "cpu_tatdqa_six_question_sessions_20261203"
WORKLOAD_SHA = "8aaa089513865aea6d93f603c90f4d870f7c6c1093ec4163ff8281d3ba106dbf"
RUN = ROOT / "tatdqa_six_question_vision_20261203"
OUT = ROOT / "cpu_tatdqa_six_question_score_20261203"
COMMIT = "870accc41953dcde885aabeb963d94aabdc0fbc3"
REPO = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{COMMIT}/"
VENDOR_PINS = {
    "tatqa_eval.py": "a4110626c477e7ed88f42b5edeb8449eaa9a4370740a627631b4a462bcf43762",
    "tatqa_metric.py": "2aeeac479f89f8c76300af1cc0e8d098eb86af84bc386b38b6ab4af484a6dea8",
    "tatqa_utils.py": "a84bb2f960737cf0a53733637a674cc4b20ef030a2be6a4b21dc2c4356f415ec",
    "LICENSE": "46e27ffbc49c3fd44a9595c2213f8a5f4319a81b53238e49ce1eec39e7e25662",
}
ARMS = ("per_question_same_grid_cache", "reuse_existing_high")
SCALES = {"none": "", "thousand": "thousand", "million": "million", "billion": "billion", "percent": "percent"}
PROMPT_SUFFIX = (
    '\nAnswer the question with only a JSON object containing "answer" and "scale". '
    'Use a string for a single answer or an array of separate strings for multiple answers. '
    'Use exactly one scale: "none", "thousand", "million", "billion", or "percent". '
    'For scaled numbers, give the coefficient without a scale word or percent sign. Use "none" when unscaled.'
)
EXPECTED = {"gate": 8, "gate_reference": 4, "warmup": 2, "timing": 48, "qa": 80}
SEED = 20261203
N_REPLICATES = 10000


def prompt_for(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("An authored question is required")
    return question + PROMPT_SUFFIX


def unique_object(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate key")
    return dict(pairs)


def parse_reply(text, truncated=False):
    if not isinstance(text, str) or not isinstance(truncated, bool):
        raise ValueError("The worker output schema changed")
    if truncated:
        return "cap", None, None
    if not text.strip():
        return "empty", None, None
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except ValueError:
        return "invalid_json", None, None
    if not isinstance(value, dict) or set(value) != {"answer", "scale"}:
        return "invalid_keys", None, None
    answer = value["answer"]
    spans = [answer] if isinstance(answer, str) else answer
    if not isinstance(spans, list) or not spans or not all(isinstance(x, str) and x.strip() for x in spans):
        return "invalid_answer", None, None
    scale = value["scale"]
    if not isinstance(scale, str) or scale not in SCALES:
        return "invalid_scale", None, None
    return "parsed", answer, SCALES[scale]


def vendor_module(directory, filename, module_name):
    path = directory / filename
    if sha(path) != VENDOR_PINS[filename]:
        raise ValueError(f"Publisher evaluator bytes changed: {filename}")
    spec = spec_from_file_location(module_name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric_constructor(directory):
    utility = vendor_module(directory, "tatqa_utils.py", "rres_tatqa_utils_pinned")
    prior = sys.modules.get("tatqa_utils")
    sys.modules["tatqa_utils"] = utility
    try:
        metric = vendor_module(directory, "tatqa_metric.py", "rres_tatqa_metric_pinned")
    finally:
        if prior is None:
            sys.modules.pop("tatqa_utils", None)
        else:
            sys.modules["tatqa_utils"] = prior
    return metric.TaTQAEmAndF1


def score_reply(constructor, gold, text, truncated):
    state, answer, scale = parse_reply(text, truncated)
    if state != "parsed":
        return {"parse_state": state, "official_em": 0.0, "official_f1": 0.0, "reported_scale_exact": False}
    metric = constructor()
    try:
        metric(ground_truth=gold, prediction=answer, pred_scale=scale)
    except (OverflowError, ValueError):
        # A syntactically valid string can still exceed the evaluator's numeric range.
        return {"parse_state": "official_numeric_range", "official_em": 0.0,
                "official_f1": 0.0, "reported_scale_exact": False}
    em, f1, _, _ = metric.get_overall_metric()
    return {"parse_state": state, "official_em": float(em), "official_f1": float(f1),
            "reported_scale_exact": scale == gold["scale"], "answer": answer,
            "reported_scale": scale or "none"}


def target_fixture():
    scaled = {"answer_type": "span", "answer": ["4"], "scale": "thousand"}
    percent = {"answer_type": "arithmetic", "answer": 24.5, "scale": "percent"}
    multi = {"answer_type": "multi-span", "answer": ["Cash flow", "Net income"], "scale": ""}
    count = {"answer_type": "count", "answer": 2, "scale": ""}
    return [
        ("same_coefficient_and_multiplier", scaled, '{"answer":"4","scale":"thousand"}', False, "parsed", 1.0, 1.0),
        ("exact_expanded_quantity_and_different_reported_scale", scaled, '{"answer":"4000","scale":"none"}', False, "parsed", 1.0, 1.0),
        ("wrong_physical_magnitude", scaled, '{"answer":"4","scale":"million"}', False, "parsed", 0.0, 0.0),
        ("percent_coefficient", percent, '{"answer":"24.5","scale":"percent"}', False, "parsed", 1.0, 1.0),
        ("percent_fractional_equivalent", percent, '{"answer":"0.245","scale":"none"}', False, "parsed", 1.0, 1.0),
        ("multi_span_reordered", multi, '{"answer":["Net income","Cash flow"],"scale":"none"}', False, "parsed", 1.0, 1.0),
        ("multi_span_one_match", multi, '{"answer":["Cash flow"],"scale":"none"}', False, "parsed", 0.0, 0.67),
        ("count", count, '{"answer":"2","scale":"none"}', False, "parsed", 1.0, 1.0),
        ("inline_scales_not_repaired", scaled, '{"answer":"4 thousand","scale":"thousand"}', False, "parsed", 0.0, 0.0),
        ("wrong_schema", count, '{"answer":2,"scale":"none"}', False, "invalid_answer", 0.0, 0.0),
        ("unknown_scale", count, '{"answer":"2","scale":"units"}', False, "invalid_scale", 0.0, 0.0),
        ("duplicate_json_key", count, '{"answer":"3","answer":"2","scale":"none"}', False, "invalid_json", 0.0, 0.0),
        ("wrapped_json", count, '```json\n{"answer":"2","scale":"none"}\n```', False, "invalid_json", 0.0, 0.0),
        ("empty", count, " ", False, "empty", 0.0, 0.0),
        ("cap_is_zero_even_for_a_complete_looking_prefix", count, '{"answer":"2","scale":"none"}', True, "cap", 0.0, 0.0),
    ]


def audit_fixture(constructor):
    tested = []
    for name, gold, text, cap, expected_state, expected_em, expected_f1 in target_fixture():
        observed = score_reply(constructor, gold, text, cap)
        if (observed["parse_state"], observed["official_em"], observed["official_f1"]) != (expected_state, expected_em, expected_f1):
            raise ValueError(f"Publisher metric fixture disagrees at {name}: {observed}")
        tested.append({"fixture": name, "mock_gold": gold, "mock_output": text, "mock_cap": cap,
                       "expected": [expected_state, expected_em, expected_f1], "result": observed})
    return tested


def freeze_protocol(out):
    if out.exists():
        raise FileExistsError(out)
    if (RUN / "status.json").exists():
        raise ValueError("The endpoint must be frozen before the six-question evaluation begins")
    if verify_freeze(WORKLOAD) != WORKLOAD_SHA:
        raise ValueError("The fixed workload source changed")
    vendor = out / "publisher_tatqa"
    assets = {}
    for name, expected in VENDOR_PINS.items():
        with urlopen(REPO + name, timeout=20) as response:
            assets[name] = response.read()
        if sha256(assets[name]).hexdigest() != expected:
            raise ValueError(f"Publisher bytes differ from the pinned Git source: {name}")
    vendor.mkdir(parents=True)
    for name, content in assets.items():
        (vendor / name).write_bytes(content)
    tested = audit_fixture(metric_constructor(vendor))
    save(out / "cpu_metric_fixtures.json", {"synthetic_cases": tested, "read_model_outcomes": False})
    save(out / "protocol.json", {"input_freeze": WORKLOAD_SHA, "read_model_outcomes_before_freeze": False,
          "publisher_task_and_format": "https://nextplusplus.github.io/TAT-DQA/#submission",
          "publisher_paper_metrics": "https://arxiv.org/html/2207.11871#S5.SS2",
          "publisher_code": {"commit": COMMIT, "files_sha256": VENDOR_PINS},
          "verbatim_question_suffix": PROMPT_SUFFIX, "gold_not_available_to_prompt": True,
          "primary": "Official normalized exact match on the publisher's prediction/scale pair, including official numeric equivalences.",
          "secondary": "Official F1, separate literal scale-label accuracy, format failures, and native requests switched to already-resident high geometry.",
          "missing": "Empty, capped, rejected JSON, or official numeric range failures earn zero and stay in the denominator. Timing probes are NEVER scored.",
          "sessions": 40, "physical_parents": 24, "questions_per_order": 6, "registered_counts_inference": EXPECTED,
          "arms": list(ARMS), "aggregation": "Equal weight by physical page, averaging six questions and frozen arrival orders within page.",
          "uncertainty": {"resamples": N_REPLICATES, "seed": SEED, "unit": "paired physical page"}})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    files = [snapshot, out / "cpu_metric_fixtures.json", out / "protocol.json", *(vendor / name for name in VENDOR_PINS),
             *(WORKLOAD / name for name in ("freeze.json", "manifest.json", "targets_private.json"))]
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in files]})
    print(verify_freeze(out), flush=True)


def terminal_rows(run, out):
    digest = verify_freeze(run)
    state = read(run / "status.json")
    ledger = run / "requests.sqlite"
    linked_protocols = {Path(row["path"]).resolve(): row.get("sha256") for row in read(run / "freeze.json")["files"]}
    if state["stage"] != "inference_complete" or state["freeze_sha256"] != digest or state["counts"] != EXPECTED:
        raise ValueError("Complete terminal inference metadata is required")
    if linked_protocols.get((out / "freeze.json").resolve()) != sha(out / "freeze.json"):
        raise ValueError("The inference freeze does not bind this preregistered scoring contract")
    wal = ledger.with_name(ledger.name + "-wal")
    if wal.is_file() and wal.stat().st_size:
        raise ValueError("Terminal SQLite WAL must be checkpointed before CPU scoring")
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
        if counts != EXPECTED:
            raise ValueError(f"Terminal record census not equal to the frozen schedule: {counts}")
        return list(db.execute("SELECT id, parent, arm, repeat, payload_json FROM records WHERE kind='qa'")), ledger, digest


def load_terminal(out, run):
    lines, ledger, digest = terminal_rows(run, out)
    manifest = read(WORKLOAD / "manifest.json")["items"]
    targets = read(WORKLOAD / "targets_private.json")
    expected = {(uid, arm) for uid in manifest for arm in ARMS}
    if len(lines) != len(expected) or {(line[0], line[2]) for line in lines} != expected:
        raise ValueError("Each preregistered session and arm must have exactly one terminal QA record")
    constructor = metric_constructor(out / "publisher_tatqa")
    rows, positions = [], {}
    for uid, parent, arm, _, line in lines:
        item = manifest[uid]
        if (parent, uid) != (item["parent"], item["id"]):
            raise ValueError(f"Inference parent/session linkage changed at {uid}")
        data = json.loads(line)
        if len(data["requests"]) != 6:
            raise ValueError(f"Inference answer count changed at {uid}/{arm}")
        for index, (event, answered) in enumerate(zip(item["events"], data["requests"], strict=True)):
            path = WORKLOAD / event["path"]
            if sha(path) != event["sha256"]:
                raise ValueError(f"Wrong frozen question event {path}")
            expected_question = read(path)
            qid = expected_question["id"]
            if (answered["question_id"], answered["requested_action"]) != (qid, expected_question["stock_action"]):
                raise ValueError(f"Inference event identity changed at {uid}/{arm}/{index}")
            result = answered["request"]
            if result["status"] != "complete":
                raise ValueError(f"Incomplete request remains at {uid}/{arm}/{index}")
            if prompt_for(expected_question["question"]) not in result["rendered_prompt"]:
                raise ValueError(f"Inference prompt deviates from the registered verbatim question and evaluator suffix at {uid}/{arm}/{index}")
            parsed = score_reply(constructor, targets[qid], result["text"], result["truncated"])
            rows.append({"parent": parent, "session": uid, "chronology": item["chronology"], "stratum": item["stratum"],
                         "arm": arm, "order_position": index + 1, "question_id": qid, "requested_action": answered["requested_action"],
                         "actual_action": answered["action"], "answer_type": targets[qid]["answer_type"], "gold_scale": targets[qid]["scale"] or "none"} | parsed)
            positions.setdefault((uid, qid, index + 1), {})[arm] = rows[-1]
    changed = sum(a[ARMS[0]]["actual_action"] != a[ARMS[1]]["actual_action"] for a in positions.values())
    if len(rows) != 480 or len(positions) != 240:
        raise ValueError("The registered QA response cells do not match the ledger")
    return rows, positions, changed, ledger, digest


def balanced_summary(pairs):
    scores = {arm: defaultdict(list) for arm in ARMS}
    coverage = {arm: Counter() for arm in ARMS}
    for pair in pairs:
        for arm in ARMS:
            r = pair[arm]
            scores[arm][r["parent"]].append(r)
            coverage[arm][r["parse_state"]] += 1
    parents = sorted(scores[ARMS[0]])
    if not parents:
        return {"parents": 0, "matched_responses": 0}
    if set(parents) != set(scores[ARMS[1]]):
        raise ValueError("The paired evaluator census differs by arm")
    metrics = ("official_em", "official_f1", "reported_scale_exact")
    by_arm = {arm: {tag: {parent: mean(r[tag] for r in scores[arm][parent]) for parent in parents}
                  for tag in metrics} for arm in ARMS}
    differences = [by_arm[ARMS[1]]["official_em"][parent] - by_arm[ARMS[0]]["official_em"][parent] for parent in parents]
    rng = Random(SEED)
    dist = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(N_REPLICATES))
    return {"parents": len(parents), "matched_responses": len(pairs),
            "metrics": {arm: {tag: mean(by_arm[arm][tag].values()) for tag in metrics} for arm in ARMS},
            "parse_counts": {arm: dict(coverage[arm]) for arm in ARMS},
            "reuse_minus_baseline_em": mean(differences),
            "parent_bootstrap_95_percent": [dist[int(0.025 * N_REPLICATES)], dist[int(0.975 * N_REPLICATES) - 1]]}


def score(out, run):
    protocol_sha = verify_freeze(out)
    if verify_freeze(WORKLOAD) != WORKLOAD_SHA or sha(Path(__file__)) != sha(out / Path(__file__).name):
        raise ValueError("The scoring program or workload differs from its snapshot")
    destination = out / "analysis/report.json"
    if destination.exists():
        raise FileExistsError(destination)
    rows, joined, changed, ledger, run_sha = load_terminal(out, run)
    all_pairs = list(joined.values())
    subsets = {"all_registered": all_pairs}
    for name in ("mixed", "high_first", "native_first"):
        key = "stratum" if name == "mixed" else "chronology"
        subsets[name] = [pair for pair in all_pairs if pair[ARMS[0]][key] == name]
    subsets["changed_to_high"] = [pair for pair in all_pairs if pair[ARMS[0]]["actual_action"] != pair[ARMS[1]]["actual_action"]]
    save(destination, {"metric_protocol_sha256": protocol_sha, "runtime_freeze_sha256": run_sha,
                       "ledger_sha256": sha(ledger), "route_changed_cells": changed,
                       "summaries": {key: balanced_summary(value) for key, value in subsets.items()}, "rows": rows})
    paths = [out / "freeze.json", run / "freeze.json", run / "status.json", ledger, destination]
    save(out / "analysis/scored_freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "score"))
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--run-dir", type=Path, default=RUN)
    args = cli.parse_args()
    out, run = args.out.resolve(), args.run_dir.resolve()
    if args.action == "freeze":
        freeze_protocol(out)
    else:
        score(out, run)


if __name__ == "__main__":
    main()
