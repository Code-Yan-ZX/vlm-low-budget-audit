"""Independently audit the completed paired v2 ledger and report quality and costs."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.locator import question_hints
from scripts.rres_counterfactual_train.report import time_comparison
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha, verify_freeze


RUN = ROOT / "Qwen_vl/outputs/rres_budget_replay/shared_pair_20261127_v2"
FROZEN_V2_SHA = "08edef5228456c7d5b9fac277009d57061a90785a1799d728f4bfd4542e6dfb6"
BASELINE, SHARED = ARMS = ("question_uniform118_cached", "shared_uniform118")
NATIVE, HIGH, REFERENCE = "rres20", "uniform118", "isolated_stock"
EXPECTED = {"gate": 8, "gate_reference": 4, "warmup": 2, "qa": 128, "timing": 64}
STRATA = {"mixed": 48, "both_readout": 8, "both_native": 8}
TIMING_STRATA = {"mixed": 12, "both_readout": 2, "both_native": 2}
FIXED, NATURAL = 16, 2048
SAME_QUESTION = ("text", "output_token_ids", "input_ids_sha256", "image_grid_thw", "actual_keep_tokens", "rendered_prompt")
EXACT = (*SAME_QUESTION, "min_pixels", "max_pixels", "runtime", "first_logits_sha256", "packed_sha256",
         "embedding_sha256", "rgb_sha256", "logits_steps_sha256", "final_kv_sha256")


def actions(item, arm):
    stock = tuple(HIGH if question_hints(q["question"])["text_readout"] else NATIVE for q in item["questions"])
    if stock != tuple(q["stock_action"] for q in item["questions"]):
        raise ValueError(f"Frozen readout strata differ from actual question rule: {item['id']}")
    return stock if arm == BASELINE else (HIGH if HIGH in stock else NATIVE,) * 2


def schedule_rows(schedule):
    for uid in schedule["gates"]:
        for arm in ARMS:
            yield "gate", uid, arm, 0, FIXED
        yield "gate_reference", uid, REFERENCE, 0, FIXED
    for arm in ARMS:
        yield "warmup", schedule["timing"][0], arm, 0, FIXED
    for repeat, order in enumerate(schedule["timing_arms"]):
        for uid in schedule["timing"]:
            for arm in order[uid]:
                yield "timing", uid, arm, repeat, FIXED
    for uid in schedule["qa"]:
        for arm in schedule["qa_arms"][uid]:
            yield "qa", uid, arm, 0, NATURAL


def stock_request(item, question, entry, action, cap, receipt):
    raw = entry["request"]
    grid = item["geometry"][action]
    slots = sum(prompt.count("<|vision_start|><|image_pad|><|vision_end|>") for prompt in raw["rendered_prompt"])
    shifts = raw["runtime_integrity"]
    prefill = raw["runtime"]["prefill"]
    if (entry["question_id"] != question["id"] or entry["action"] != action or raw["prompt"] != question["prompt"]
            or raw["source_image_size"] != item["source_wh"] or raw["status"] != "complete"
            or raw["deadline_exceeded_on_return"] or not shifts or not all(shifts.values()) or slots != 1
            or not prefill or prefill["cache_length_before"] != 0
            or raw["image_grid_thw"] != [grid["grid"]] or raw["actual_keep_tokens"] != grid["tokens"]
            or raw["initial_visual_tokens"] != grid["tokens"] or raw["pixel_values_shape"][0] != 4*grid["tokens"]
            or raw["min_pixels"] != grid["pixels"] or raw["max_pixels"] != grid["pixels"]
            or len(raw["output_token_ids"]) != raw["generated_tokens"] or not 0 < raw["generated_tokens"] <= cap
            or raw["force_length"] != (cap == FIXED) or (cap == FIXED and raw["generated_tokens"] != FIXED)):
        raise ValueError(f"Invalid stock language/visual interface: {item['id']}/{question['id']}/{action}")
    if "gate" in entry:
        gate = entry["gate"]
        if (gate["rgb_sha256"] != receipt["rgb_sha256"] or gate["packed_sha256"] != receipt["packed_sha256"]
                or not gate["embedding_finite"] or gate["embedding_dtype"] != "torch.bfloat16"
                or gate["language_forwards"] != FIXED or len(gate["logits_steps_sha256"]) != FIXED
                or gate["logits_steps_sha256"][0] != gate["first_logits_sha256"]
                or not all(isinstance(gate[key], str) and len(gate[key]) == 64
                           for key in ("first_logits_sha256", "final_kv_sha256", "embedding_sha256"))):
            raise ValueError(f"Invalid isolated BF16, packed-RGB or decoder proof: {question['id']}/{action}")


def pair_record(payload, item, arm, kind, cap, receipts):
    menu = actions(item, arm)
    expected_calls = len({tuple(item["geometry"][act]["grid"]) for act in menu})
    same_grid = expected_calls == 1
    ready = []
    entries = payload["requests"]
    for index, (entry, question, action) in enumerate(zip(entries, item["questions"], menu, strict=True)):
        raw, cache = entry["request"], entry["cache"]
        receipt, geo = receipts[action], item["geometry"][action]
        stock_request(item, question, entry, action, cap, receipt)
        hit = index == 1 and same_grid
        if (("gate" in entry) != (kind == "gate") or cache["actual_grid"] != geo["grid"]
                or cache["rgb_sha256"] != receipt["rgb_sha256"] or cache["image_feature_calls"] != 1
                or cache["cache_hit"] != hit or cache["vision_encoder_calls"] != int(not hit)
                or cache["vision_encoder_calls"] != int("vision_encoder" in raw["stage_milliseconds"])
                or (kind == "gate" and entry["gate"]["vision_body_calls"] != cache["vision_encoder_calls"])
                or cache["embedding_shape"][0] != geo["tokens"] or cache["embedding_dtype"] != "torch.bfloat16"
                or cache["embedding_bytes"] != 2 * np.prod(cache["embedding_shape"])
                or not raw["elapsed_seconds"] > 0 or not raw["peak_allocated_bytes"] > 0):
            raise ValueError(f"Cache hit, actual encode or retained bytes inconsistent: {item['id']}/{kind}/{arm}")
        ready.append(entry["answer_ready_seconds"])
    if (payload["vision_encoder_calls"] != expected_calls
            or payload["peak_cached_bytes"] != (entries[0]["cache"]["embedding_bytes"] if same_grid else 0)
            or payload["peak_allocated_bytes"] != max(entry["request"]["peak_allocated_bytes"] for entry in entries)
            or not 0 < ready[0] < ready[1] <= payload["pair_elapsed_seconds"]
            or payload["pair_elapsed_seconds"] < sum(entry["request"]["elapsed_seconds"] for entry in entries)):
        raise ValueError(f"Pair wall clock, allocated peak or total encodes inconsistent: {item['id']}/{kind}/{arm}")


def references(payload, item, receipts):
    stock, shared = (actions(item, arm) for arm in ARMS)
    expected = [(q, act) for q, left, right in zip(item["questions"], stock, shared, strict=True)
                for act in sorted({left, right})]
    result = {}
    for entry, (question, action) in zip(payload["references"], expected, strict=True):
        stock_request(item, question, entry, action, FIXED, receipts[action])
        if entry["gate"]["vision_body_calls"] != 1 or "vision_encoder" not in entry["request"]["stage_milliseconds"]:
            raise ValueError(f"An isolated reference did not execute vision exactly once: {question['id']}/{action}")
        result[question["id"], action] = entry["request"] | entry["gate"]
    return result


def validate_panel(run):
    schedule = read(run / "data/schedule.json")
    manifest = read(run / "data/manifest.json")
    receipt = read(run / "cpu_preflight.json")
    items = {row["id"]: row for row in manifest["items"]}
    qa, timing, gate = (schedule[name] for name in ("qa", "timing", "gates"))
    if (not receipt["verified"] or receipt["photos"] != 68 or receipt["gate_isolated_generations"] != 10
            or receipt["expected_counts"] != EXPECTED or receipt["inputs"].keys() != items.keys()
            or schedule["expected_counts"] != EXPECTED or manifest["counts"] != STRATA or manifest["timing"] != timing
            or len(qa) != 64 or len(gate) != 4 or len(timing) != 16 or len(items) != 68
            or not set(timing) <= set(qa) or set(qa).intersection(gate) or set(qa + gate) != items.keys()
            or Counter(items[uid]["stratum"] for uid in qa) != STRATA
            or Counter(items[uid]["stratum"] for uid in timing) != TIMING_STRATA
            or len({item["image_sha256"] for item in items.values()}) != 68):
        raise ValueError("The frozen exposed strata, dimensions or roles changed")
    return schedule, items, receipt["inputs"]


def ledger(run, digest, schedule, items, receipts):
    known = list(schedule_rows(schedule))
    if Counter(key[0] for key in known) != EXPECTED:
        raise ValueError("The pair schedule does not entail the registered request counts")
    payloads = {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Corrupted v2 request ledger")
        meta = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        if meta.get("freeze_sha256") != digest:
            raise ValueError("The ledger belongs to a different frozen execution")
        outcomes = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        selected = db.execute("SELECT record_id,kind,id,parent,dataset,arm,repeat,cap,payload_json FROM records ORDER BY record_id")
        for archived, expected in zip(selected, known, strict=True):
            rid, kind, uid, parent, dataset, arm, rep, cap, body = archived
            raw, item = json.loads(body), items[uid]
            if ((kind, uid, arm, rep, cap) != expected or parent != item["parent"] or dataset != item["dataset"]
                    or any(raw[field] != item[field] for field in ("id", "parent", "dataset", "stratum"))
                    or (kind, arm, rep) != (raw["kind"], raw["arm"], raw["repeat"]) or raw["resource"]["resource_competed"]):
                raise ValueError(f"Paired request order, identity or resource qualification differs: {expected}")
            if kind != "gate_reference":
                pair_record(raw, item, arm, kind, cap, receipts[uid])
            payloads[expected] = raw | {"record_id": rid}
    return payloads, outcomes


def gate_and_same_route_checks(run, rows, schedule, items, receipts):
    receipt = read(run / "gpu_gates.json")
    if not receipt["passed"] or set(receipt["items"]) != set(schedule["gates"]):
        raise ValueError("Missing actual isolated-reference gate evidence")
    n_references = 0
    for uid in schedule["gates"]:
        proof = receipt["items"][uid]
        if proof["checks"] != {"stock_methods_restored": True, BASELINE: True, SHARED: True}:
            raise ValueError(f"Incomplete GPU hook-restoration and isolated comparisons: {uid}")
        standalone = references(rows["gate_reference", uid, REFERENCE, 0, FIXED], items[uid], receipts[uid])
        if len(standalone) != proof["isolated_generations"]:
            raise ValueError(f"Incomplete isolated actual generations: {uid}")
        n_references += len(standalone)
        for arm in ARMS:
            row = rows["gate", uid, arm, 0, FIXED]
            for entry in row["requests"]:
                merged = entry["request"] | entry["gate"]
                isolated = standalone[entry["question_id"], entry["action"]]
                if any(merged[key] != isolated[key] for key in EXACT):
                    raise ValueError(f"Real BF16 gate differs from isolated reference: {uid}/{arm}")
            if row["vision_encoder_calls"] != proof["real_visual_calls"][arm]:
                raise ValueError(f"GPU gate has the wrong cache/encoder count: {uid}/{arm}")
    if n_references != 10:
        raise ValueError("Expected ten direct isolated single-question reference generations")
    for kind, ids, reps, cap in (("timing", schedule["timing"], 2, FIXED), ("qa", schedule["qa"], 1, NATURAL)):
        for uid in ids:
            for rep in range(reps):
                base, candidate = (rows[kind, uid, arm, rep, cap]["requests"] for arm in ARMS)
                for left, right in zip(base, candidate, strict=True):
                    if left["action"] == right["action"] and any(
                            left["request"][key] != right["request"][key] for key in SAME_QUESTION):
                        raise ValueError(f"A same-resolution question changed when run inside a pair: {uid}/{kind}/{rep}")


def analyze_quality(run, rows, schedule, items):
    targets = read(run / "data/targets_private.json")["targets"]
    qa = schedule["qa"]
    promised = {q["id"] for uid in qa for q in items[uid]["questions"]}
    if targets.keys() != promised or len(targets) != 128 or any(len(row["answers"]) != 10 for row in targets.values()):
        raise ValueError("The official ten-vote archive differs from the exposed questions")
    metric = official_metrics()
    scores, output = {}, []
    for uid in qa:
        for arm in ARMS:
            pair = rows["qa", uid, arm, 0, NATURAL]
            for entry in pair["requests"]:
                question = entry["question_id"]
                raw = entry["request"]
                score = metric.score("TextVQA_VAL", raw["text"], targets[question])["raw_score"]
                scores[uid, question, arm] = score
                output.append({"id": question, "parent": uid, "stratum": items[uid]["stratum"], "arm": arm,
                               "action": entry["action"], "score": score, "text": raw["text"], "truncated": raw["truncated"],
                               "actual_keep_tokens": raw["actual_keep_tokens"], "record_id": pair["record_id"]})
    summary = {}
    groups = {"all": qa, **{group: [uid for uid in qa if items[uid]["stratum"] == group] for group in STRATA}}
    for group, ids in groups.items():
        by_arm = {arm: [[scores[uid, q["id"], arm] for q in items[uid]["questions"]] for uid in ids] for arm in ARMS}
        question_delta = np.array(by_arm[SHARED]) - np.array(by_arm[BASELINE])
        summary[group] = paired(np.mean(by_arm[SHARED], axis=1), np.mean(by_arm[BASELINE], axis=1)) | {
            "question_count": 2*len(ids), "question_gains": int((question_delta > 1e-9).sum()),
            "question_losses": int((question_delta < -1e-9).sum())}
    lifted = [(uid, q["id"]) for uid in groups["mixed"] for q in items[uid]["questions"] if q["stock_action"] == NATIVE]
    summary["lifted_question_in_mixed"] = paired([scores[uid, question, SHARED] for uid, question in lifted],
                                                 [scores[uid, question, BASELINE] for uid, question in lifted])
    return summary, output


def analyze_timing(rows, schedule, items):
    timing = schedule["timing"]
    groups = {"all": timing, **{group: [uid for uid in timing if items[uid]["stratum"] == group] for group in STRATA}}
    result = {}
    for group, ids in groups.items():
        entries = {arm: [[rows["timing", uid, arm, rep, FIXED] for rep in range(2)] for uid in ids] for arm in ARMS}
        wall = {arm: [[row["pair_elapsed_seconds"] * 1000 for row in pair] for pair in examples]
                for arm, examples in entries.items()}
        first = {arm: [[row["requests"][0]["answer_ready_seconds"] * 1000 for row in pair] for pair in examples]
                 for arm, examples in entries.items()}
        stats = {}
        for arm, examples in entries.items():
            flat = [row for pair in examples for row in pair]
            stats[arm] = {"mean_ms": float(np.mean(wall[arm])), "p95_ms": float(np.quantile(wall[arm], .95)),
                          "mean_first_answer_ms": float(np.mean(first[arm])), "p95_first_answer_ms": float(np.quantile(first[arm], .95)),
                          "actual_vision_encoder_calls": sum(row["vision_encoder_calls"] for row in flat),
                          "mean_vision_encoder_calls_per_pair": float(np.mean([row["vision_encoder_calls"] for row in flat])),
                          "max_retained_visual_bytes": max(row["peak_cached_bytes"] for row in flat),
                          "max_model_allocated_bytes": max(row["peak_allocated_bytes"] for row in flat),
                          "mean_total_k_two_questions": float(np.mean([sum(req["request"]["actual_keep_tokens"]
                                                                            for req in row["requests"]) for row in flat]))}
        result[group] = {"parents": len(ids), "records_per_arm": 2*len(ids), "by_arm": stats,
                         "paired_total_wall_ratio": time_comparison(wall[SHARED], wall[BASELINE]),
                         "paired_first_answer_wall_ratio": time_comparison(first[SHARED], first[BASELINE])}
    return result


def analyze(run, output):
    digest = verify_freeze(run)
    status = read(run / "status.json")
    if ((run == RUN and digest != FROZEN_V2_SHA) or status["stage"] != "inference_complete"
            or status["counts"] != EXPECTED or not 0 < status["elapsed_post_load_s"] <= read(run / "stage.json")["seconds"]):
        raise ValueError("Expected the completed unchanged v2 protocol")
    schedule, items, receipts = validate_panel(run)
    rows, attempts = ledger(run, digest, schedule, items, receipts)
    gate_and_same_route_checks(run, rows, schedule, items, receipts)
    quality, scores = analyze_quality(run, rows, schedule, items)
    timing = analyze_timing(rows, schedule, items)
    actual = {arm: sum(row["vision_encoder_calls"] for (kind, _, found, _, _), row in rows.items()
                       if found == arm and kind == "qa") for arm in ARMS}
    result = {"scope": "historically exposed, stratified same-static-photo pairs known in advance",
              "analyzer_source_sha256": sha(__file__), "freeze_sha256": digest,
              "request_ledger_sha256": sha(run / "requests.sqlite"), "counts": EXPECTED, "attempts": attempts,
              "question_count_per_arm": 128, "quality": quality, "timing": timing,
              "natural_actual_vision_calls": actual, "empty": sum(not row["text"].strip() for row in scores),
              "natural_truncated": sum(row["truncated"] for row in scores)}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "report.json", result)
    save(output / "scores.json", scores)
    lines = ["# 同图双题共享网格资格结果", "", "64 个已接触静态父图，两道原题在开始时均可用。"
             "基线对相同网格也共享视觉结果。每题有独立的原生语言生成。", "",
             "| 父图组 | 图数 | 共享得分 | 题面基线得分 | 差 pp 与 95% 配对区间 |",
             "|---|---:|---:|---:|---:|"]
    for group, row in quality.items():
        low, high = row["ci95_pp"]
        lines.append(f"| {group} | {row['n']} | {row['left_pct']:.2f}% | {row['right_pct']:.2f}% | "
                     f"{row['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] |")
    lines.extend(["", "固定 16 token 两题计时，每图每臂两轮。", "",
                  "| 父图组 | 图数 | 共享／基线两题墙钟 ms | 共享／基线首答 ms | 两题墙钟比与 95% 区间 |",
                  "|---|---:|---:|---:|---:|"])
    for group, row in timing.items():
        base, cand = (row["by_arm"][arm] for arm in ARMS)
        ratio = row["paired_total_wall_ratio"]
        low, high = ratio["ci95"]
        lines.append(f"| {group} | {row['parents']} | {cand['mean_ms']:.2f}／{base['mean_ms']:.2f} | "
                     f"{cand['mean_first_answer_ms']:.2f}／{base['mean_first_answer_ms']:.2f} | "
                     f"{ratio['ratio']:.4f} [{low:.4f}, {high:.4f}] |")
    lines.extend(["", f"自然问答的实际视觉塔调用为共享 {actual[SHARED]} 次，基线 {actual[BASELINE]} 次。"
                  "分组缓存驻留字节与框架分配峰值见结构化结果。首答计时指 API 返回一整条答复。", "",
                  "混合父图经过分层抽取，总体比例不代表在线流量。此结果限于历史静态双题面板与实测成本。", "",
                  "[结构化结果](report.json) · [逐题原答和分数](scores.json)"])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.output.resolve() if args.output else run / "independent_analysis")
    print(json.dumps({"quality": result["quality"]["all"], "timing": result["timing"]["all"]["paired_total_wall_ratio"]}), flush=True)
