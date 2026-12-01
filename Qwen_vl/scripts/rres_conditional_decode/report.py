"""Audit the exposed single-token diagnostic and its decomposed decoder cost."""

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.rres_repair.common import MODEL, read, save, sha, verify_freeze

from .diagnostic import RUN, calibrated_margin, summarize_history
from .worker import Panel, gate_receipt, qualified_rows


def raw_branch(row, frozen_config, gate):
    native = row["native"]
    observations = row["native_steps"]
    if (row["config"] != frozen_config or not native["vision_calls"] == row["vision_calls_total"] == 1
            or row["question_policy_action"] != "uniform118" or not native["runtime_integrity"]
            or not all(native["runtime_integrity"].values())
            or len(observations) != min(frozen_config["positions"], len(native["output_token_ids"]))
            or any(step["position"] != index or len(step["top2_ids"]) != 2 or len(step["logits"]) != 2
                   for index,step in enumerate(observations))):
        raise ValueError(f"Invalid native witness for a token diagnostic: {row['id']}")
    branch = row["one_token"]
    if branch is None:
        return
    position = branch["position"]
    if not 0 <= position < len(observations):
        raise ValueError(f"The proposed step was absent from actual stock decoding: {row['id']}")
    original = observations[position]
    expected = original["logits"][0]-original["logits"][1]
    stock_replay = branch["stock_decoder_replay_top2_logits"]
    stock_margin = stock_replay[0]-stock_replay[1]
    error = max(abs(value-replay) for value,replay in zip(original["logits"],stock_replay,strict=True))
    null = branch["mean_embedding_top2_logits"]
    null_margin = null[0]-null[1]
    result = calibrated_margin(expected, null_margin, frozen_config["alpha"])
    true_replay = branch["qualified_stock_decoder_replay"]
    predicted = original["top2_ids"][int(result < 0)] if true_replay and branch["mean_embedding_changes_visual_rows"] else original["top2_ids"][0]
    if (branch["visited_prefix_ids"] != native["output_token_ids"][:position]
            or branch["history_next_token_id"] != native["output_token_ids"][position]
            or branch["top2_ids"] != original["top2_ids"] or branch["native_top2_logits"] != original["logits"]
            or branch["same_context_zero_alpha_next_token_id"] != native["output_token_ids"][position]
            or (not gate and not branch["position_eligible_for_frozen_policy"])
            or (branch["position_eligible_for_frozen_policy"] and not 0 < expected <= frozen_config["margin_max"])
            or not math.isclose(branch["native_logit_margin"],expected,abs_tol=1e-9)
            or not math.isclose(branch["stock_replay_logit_margin"],stock_margin,abs_tol=1e-9)
            or not math.isclose(branch["stock_replay_top2_absolute_error_max"],error,abs_tol=1e-9)
            or true_replay != (branch["stock_replay_global_top1_id"] == original["top2_ids"][0]
                               and error <= frozen_config["replay_tolerance"])
            or not math.isclose(branch["mean_embedding_logit_margin"],null_margin,abs_tol=1e-9)
            or not math.isclose(branch["calibrated_logit_margin"],result,abs_tol=1e-9)
            or branch["calibrated_next_token_id"] != predicted
            or branch["changed_token"] != (predicted != native["output_token_ids"][position])
            or not math.isclose(branch["deployment_proxy_added_ms"],
                                branch["neutral_embedding_construction_ms"]+branch["mean_decoder_replay_ms"],abs_tol=1e-9)
            or not 0 <= branch["deployment_proxy_added_ms"] <= row["diagnostic_request_wall_ms_including_replay_and_audits"]
            or branch["further_visual_encodes"] != 0):
        raise ValueError(f"Next-token contrast is not the same actually visited context: {row['id']}")


def analyze(run):
    frozen = verify_freeze(run)
    state = read(run / "status.json")
    panel = Panel(run)
    if state["stage"] != "inference_complete" or state["freeze_sha256"] != frozen or state["counts"] != panel.stage["expected_counts"]:
        raise ValueError("Offline token probe did not reach its full frozen roster")
    ledger = qualified_rows(run, panel, frozen)
    if len(ledger) != sum(state["counts"].values()) or not 0 < state["elapsed_post_load_s"] <= panel.stage["seconds"]:
        raise ValueError("Diagnostic rows or bounded execution duration do not qualify")
    gates = gate_receipt(ledger)
    if not gates["passed"] or gates != read(run / "gpu_gates.json"):
        raise ValueError("Native stock and cache-only prefix identity gate differs")
    probes = [ledger["probe", uid] for uid in panel.schedule["probe"]]
    for (kind,_), row in ledger.items():
        raw_branch(row, panel.stage["diagnostic"], kind == "gate")

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))

    def encode(value, add_special_tokens=False):
        return SimpleNamespace(input_ids=tokenizer.encode(value, add_special_tokens=add_special_tokens).ids)

    target = read(run / "data/targets_private.json")["targets"]
    result = summarize_history(encode, probes, panel.references, target)
    gate_scores = result.pop("per_question_exact_token_support")
    observed = np.array([row["native"]["elapsed_ms"] for row in probes],dtype=np.float64)
    added = np.array([row["one_token"]["deployment_proxy_added_ms"] if row["one_token"] is not None else 0.
                      for row in probes],dtype=np.float64)
    deltas = np.array(
        [int(gate_scores[row["id"]].get("calibrated_next_token_matches_gold",False)) -
         int(gate_scores[row["id"]].get("native_next_token_matches_gold",False))
         if gate_scores[row["id"]]["eligible"] else 0 for row in probes], dtype=np.float64
    )
    if not np.all(np.isfinite(observed)) or not np.all(observed > 0) or not np.all(np.isfinite(added)):
        raise ValueError("Native or decoder-only clock is missing")
    selections = np.random.default_rng(20261127).integers(len(probes),size=(20000,len(probes)))
    screened_pp = 100*float(deltas.mean())
    latency_proxy = float(np.sum(added+observed)/np.sum(observed))
    equivalent = result["counts"].get("literal_token_wins",0)-result["counts"].get("literal_token_losses",0)
    if equivalent != int(deltas.sum()):
        raise ValueError("Pooled matched source token difference does not reproduce the audited raw outcomes")
    cost = {"e2e_native_measured_ms_mean":float(observed.mean()),"decoder_only_added_ms_mean":float(added.mean()),
            "e2e_plus_measured_single_neutral_branch_ratio_proxy":latency_proxy,
            "ratio_proxy_ci95":np.quantile((observed+added)[selections].sum(1)/observed[selections].sum(1),[.025,.975]).tolist()}
    numeric = [row["one_token"] for row in probes if row["one_token"] is not None]
    numeric_summary = {"n":len(numeric),"bitwise_identical_top_two":sum(
        branch["native_top2_bf16_sha256"]==branch["stock_replay_top2_bf16_sha256"] for branch in numeric),
        "max_top_two_replay_error":max((branch["stock_replay_top2_absolute_error_max"] for branch in numeric),default=None),
        "decision_sign_changes_if_stock_replay_used":sum(
            (branch["calibrated_logit_margin"]<0) != (calibrated_margin(
                branch["stock_replay_logit_margin"],branch["mean_embedding_logit_margin"],panel.config.alpha)<0)
            for branch in numeric if branch["qualified_stock_decoder_replay"])}
    result |= {"freeze_sha256":frozen,"qualified_raw_rows":len(ledger),"qualified_real_vision_calls":len(ledger),
               "raw_ledger_sha256":sha(run / "requests.jsonl"),"gpu_gate_receipt_sha256":sha(run / "gpu_gates.json"),
               "matches_pooled_literal_token_pp":screened_pp,
               "pooled_literal_token_ci95_pp":np.quantile(100*deltas[selections].mean(1),[.025,.975]).tolist(),
               "precision_checks":numeric_summary,"timing_proxy":cost,
               "qualifies_for_new_natural_qa_design":bool(screened_pp>0 and latency_proxy<=1.03)}
    dest = run / "analysis"
    save(dest / "token_support.json", gate_scores)
    save(dest / "report.json", result)
    counts = result["counts"]
    low, high = result["pooled_literal_token_ci95_pp"]
    report = ["# 同一视觉缓存下的单 token 诊断", "",
              f"{len(probes)} 张已接触历史父图，题面升清的实际原始答复逐题重放。",
              f"候选触发 {counts.get('activated',0)} 次；按严格十票的共同答案前缀，可比较 {counts.get('unique_literal_consensus_on_visited_prefix',0)} 次。",
              f"匹配 token 的净变化按全部父图计为 {screened_pp:+.2f} 个百分点，95% 区间 [{low:+.2f}, {high:+.2f}]，"
              f"增／损 {counts.get('literal_token_wins',0)}／{counts.get('literal_token_losses',0)}。","",
              f"一次额外语言解码的计划成本比估计为 {latency_proxy:.4f}。已测的是原生请求和单次中性特征分支，完整候选请求未运行。",
              "没有生成修改 token 后的完整答案。该步骤不估计自然文本问答得分、部署时延或新图上的收益。","",
              "[结构化结果](report.json) · [逐题精确 token 票数](token_support.json) · [原始记录](../requests.jsonl)"]
    (dest/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve())
    print(json.dumps({"qualifies_for_new_natural_qa_design":result["qualifies_for_new_natural_qa_design"],
                      "matches_pooled_literal_token_pp":result["matches_pooled_literal_token_pp"]}),flush=True)
