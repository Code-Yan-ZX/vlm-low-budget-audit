"""Audit real-prefix identity and replay byte-budgeted cache choices over frozen TAT-DQA arrivals."""

from collections import OrderedDict, defaultdict
from pathlib import Path
from shutil import copy2
import json

from scripts.rres_repair.common import MODEL, read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_budget_replay"
OUT = ROOT / "cpu_prefix_capacity_replay_20261203"
GATE = ROOT / "image_prefix_gate_20261203"
WORKLOAD = ROOT / "cpu_tatdqa_six_question_sessions_20261203"
NATIVE, HIGH = "rres20", "uniform118"
LIMITS = (0, 16, 24, 32, 40, 48, 64)
MIB = 1024 * 1024


def gate_diagnostics():
    report = read(GATE / "gate_report.json")
    ledger = GATE / "requests.jsonl"
    if report["freeze_sha256"] != verify_freeze(GATE) or report["ledger_sha256"] != sha(ledger):
        raise ValueError("The prefix gate report does not bind the actual Qwen ledger")
    data = [json.loads(line) for line in ledger.read_text().splitlines()]
    cols = {(r["parent"], r["action"]): r for r in data if r["kind"] == "isolated"}
    warm = [r for r in data if r["kind"] == "warm_question"]
    eo = frozenset(read(GATE / "runtime.json")["base_generation_config"]["eos_token_id"])
    if len(warm) != report["counts"]["warm_question"] or report["passed"] != all(r["passed"] for r in warm):
        raise ValueError("The qualified prefix gate census changed")

    def through_eos(tokens):
        end = next((i + 1 for i, token in enumerate(tokens) if token in eo), None)
        return tokens[:end], end

    by_row = []
    overhead = set()
    per_token = set()
    for r in warm:
        ref = cols[r["parent"], r["action"]]
        q, end = through_eos(r["output_token_ids"])
        ref_q, ref_end = through_eos(ref["output_token_ids"])
        trace = r["trace"]
        overhead.add(trace["prefix_tokens"] - r["actual_keep_tokens"])
        per_token.add(trace["resident_prefix_bytes"] // trace["prefix_tokens"])
        by_row.append({"parent": r["parent"], "action": r["action"], "fixed_length_tokens_exact": r["passed"],
                       "same_through_first_eos": bool(end and ref_end and q == ref_q), "warm_first_eos_steps": end,
                       "cold_first_eos_steps": ref_end, "first_logits_max_abs_diff": r["step_max_abs_logit_diff"][0]})
    extra, = overhead
    measured_kv_bytes, = per_token
    config = read(MODEL / "config.json")
    cfg = config.get("text_config", config)
    kv_bytes = 4 * cfg["num_hidden_layers"] * cfg["num_key_value_heads"] * cfg["hidden_size"] // cfg["num_attention_heads"]
    if measured_kv_bytes != kv_bytes:
        raise ValueError("Architectural BF16 footprint does not match actual captured storage")
    return extra, kv_bytes, by_row


def simulate(events, costs, tokens, budget, reuse_high):
    cache = OrderedDict()
    misses, code, readout, swaps, peak = 0, 0, 0, 0, 0
    for desired in events:
        actual = HIGH if reuse_high and desired == NATIVE and NATIVE not in cache and HIGH in cache else desired
        swaps += actual != desired
        readout += tokens[actual]
        if actual in cache:
            cache.move_to_end(actual)
            continue
        misses += 1
        code += tokens[actual]
        cost = costs[actual]
        if cost <= budget:
            while cache and sum(cache.values()) + cost > budget:
                cache.popitem(last=False)
            cache[actual] = cost
            peak = max(peak, sum(cache.values()))
    return {"encoder_builds": misses, "encoded_k": code, "decoder_visual_k": readout,
            "reuse_high_for_native_turns": swaps, "peak_bf16_image_prefix_bytes": peak}


def run():
    extra, kv_bytes, by_row = gate_diagnostics()
    verify_freeze(WORKLOAD)
    source = read(WORKLOAD / "manifest.json")["items"]
    if len(source) != 40:
        raise ValueError("Only the registered causal pilot sessions, not the reserve")
    table = defaultdict(lambda: defaultdict(list))
    for item in source.values():
        tokens = {arm: item["geometry"][arm]["tokens"] for arm in (NATIVE, HIGH)}
        costs = {arm: (count + extra) * kv_bytes for arm, count in tokens.items()}
        actions = []
        for event in item["events"]:
            p = WORKLOAD / event["path"]
            if sha(p) != event["sha256"]:
                raise ValueError("Archived original event bytes changed")
            actions.append(read(p)["stock_action"])
        for limit in LIMITS:
            for rule, substitute in (("exact_grid", False), ("exact_or_existing_high", True)):
                table[limit][rule].append(simulate(actions, costs, tokens, limit * MIB, substitute))
    def summarize(rows):
        return {key: (max if key.startswith("peak_") else sum)(r[key] for r in rows) for key in rows[0]}
    OUT.mkdir(exist_ok=False)
    report = OUT / "report.json"
    save(report, {"scope": "Retrospective EOS audit of the fixed-length gate and logical BF16 cache replay on the "
                           "40 frozen six-question sessions. No answer read for capacity replay. No wall-clock or allocator claim.",
                  "gate": {"warm_count": len(by_row), "forced_16_all_exact": sum(r["fixed_length_tokens_exact"] for r in by_row),
                           "forced_trace_equal_through_first_natural_eos": sum(r["same_through_first_eos"] for r in by_row),
                           "rows": by_row}, "capacity_replay": {str(limit): {rule: summarize(rows) for rule, rows in policies.items()}
                                                               for limit, policies in table.items()},
                  "kv_bytes_per_token": kv_bytes, "common_non_image_prefix_tokens": extra, "training": False})
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    paths = (code, report, WORKLOAD / "freeze.json", GATE / "freeze.json", GATE / "requests.jsonl",
             GATE / "gate_report.json", GATE / "runtime.json", MODEL / "config.json")
    save(OUT / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in paths]})
    print(verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    run()
