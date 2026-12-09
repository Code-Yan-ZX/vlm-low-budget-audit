"""Audit and score the matched-budget TextVQA known-crop pilot."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import isfinite, prod
from pathlib import Path
from statistics import median

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_auto_roi.analyze import exact
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha, verify_freeze


NATIVE, UNIFORM, LOW, SOURCE = ARMS = ("native", "question_uniform118", "context_lowcrop", "context_sourcecrop")
CONTRASTS = ((SOURCE, LOW), (SOURCE, NATIVE), (SOURCE, UNIFORM), (LOW, NATIVE), (UNIFORM, NATIVE))
PARENTS, TIMING_PARENTS, TIMING_TOKENS = 56, 8, 16
REPEATS = (0, 1)
COUNTS = {"gate": 8, "qa": PARENTS * len(ARMS), "timing": TIMING_PARENTS * len(ARMS) * len(REPEATS)}
FIXED_CROP_FIELDS = (
    "source_sha256", "prompt_sha256", "rendered_prompt_sha256", "input_ids_sha256", "image_grid_thw",
    "image_slots", "visual_k", "packed_vision_rows", "requested_pixels",
)
FULL_CROP_FIELDS = (
    "context_rgb_sha256", "context_patch_sha256", "prefill_position_ids_sha256", "prefill_cache_position_sha256",
    "prefill_attention_mask_shape", "attention_mask_sha256", "rope_deltas_sha256",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_rows(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["kind"], row["id"], row["arm"], row["repeat"])
            require(key not in records and row["status"] == "complete", f"Duplicate or incomplete request {key}")
            records[key] = row
    return records


def check_ingress(row, item, arm):
    planned = item["arms"][arm]
    grids = row["image_grid_thw"]
    key = (row["kind"], row["id"], arm, row["repeat"])
    require(row["parent"] == item["parent"] and row["vision_calls"] == 1
            and row["source_sha256"] == item["raw"]["sha256"]
            and row["prompt_sha256"] == sha256(item["prompt"].encode()).hexdigest()
            and row["requested_pixels"] == planned["views"][0]["requested_pixels"]
            and len(grids) == row["image_slots"] == planned["image_slots"]
            and grids == planned["grid_thw"]
            and all(prod(grid) % 4 == 0 for grid in grids)
            and row["visual_k"] == planned["actual_visual_k"] == sum(prod(grid) // 4 for grid in grids)
            and row["packed_vision_rows"] == planned["packed_vision_rows"] == 4 * row["visual_k"],
            f"Visual ingress differs from the frozen geometry {key}")
    if row["kind"] != "timing":
        require(row["view_rgb_sha256"] == [view["rgb_sha256"] for view in planned["views"]],
                f"Live RGB differs from the frozen imagery {key}")
    length = row["generated_tokens"]
    require(isinstance(row["answer"], str) and 0 < length == len(row["token_ids"]) <= row["max_new_tokens"],
            f"Missing recorded generation {key}")
    checks = row["runtime_integrity"]
    require(checks and all(value is True for value in checks.values()), f"Failed runtime integrity {key}")


def check_crop_pair(low, source, *, full):
    uid = low["id"]
    fields = (*FIXED_CROP_FIELDS, *FULL_CROP_FIELDS) if full else FIXED_CROP_FIELDS
    differences = [field for field in fields if low[field] is None or low[field] != source[field]]
    require(not differences, f"The two crop routes differ in common ingress or receiving geometry at {uid}: {differences}")
    if full:
        for row in (low, source):
            require([row["context_rgb_sha256"], row["crop_rgb_sha256"]] == row["view_rgb_sha256"],
                    f"Inconsistent live context or crop hashes at {uid}/{row['arm']}")
        require(low["crop_rgb_sha256"] != source["crop_rgb_sha256"] and low["crop_patch_sha256"] != source["crop_patch_sha256"],
                f"Crop intervention had no actual input difference at {uid}")


def has_ten_reference_votes(item):
    return len(item["answers"]) == 10 and all(isinstance(answer, str) for answer in item["answers"])


def audit(run, manifest, panel, *, roster_check=None, expected_counts=COUNTS, reference_check=has_ten_reference_votes):
    data, roster, state = read(manifest), read(panel), read(run / "status.json")
    gates = read(run / "gpu_gates.json")
    items = {item["id"]: item for item in data["items"]}
    timing_ids, gate_ids = roster["timing_ids"], roster["gate_ids"]
    bands = Counter(item["height_band"] for item in items.values())
    require(len(data["items"]) == len(items) == len({item["parent"] for item in items.values()})
            and len(timing_ids) == len(set(timing_ids)) and set(timing_ids) <= items.keys()
            and len(gate_ids) == len(set(gate_ids)) == 2 and set(gate_ids) <= items.keys(),
            "Expected a unique parent roster and two valid gate parents")
    if roster_check is None:
        require(len(items) == PARENTS and sorted(bands.values()) == [8, 16, 16, 16]
                and len(timing_ids) == TIMING_PARENTS
                and Counter(items[uid]["height_band"] for uid in timing_ids) == {band: 2 for band in bands},
                "Pilot roster needs 56 QA and eight timing parents, two per band")
    else:
        roster_check(data, roster, items)
        require(state.get("independent") is True, "The independent worker did not produce this ledger")
    manifest_sha, panel_sha = sha(manifest), sha(panel)
    require(state["stage"] == "complete" and state["counts"] == state["expected_counts"] == expected_counts
            and state["manifest_sha256"] == manifest_sha and state["panel_sha256"] == panel_sha and gates["passed"]
            and set(gates["comparisons"]) == set(gate_ids)
            and all(values and all(value is True for value in values.values()) for values in gates["comparisons"].values()),
            "Missing terminal counts, manifest binding or the actual GPU gate")
    ledger_path = run / "requests.jsonl"
    records = load_rows(ledger_path)
    require(Counter(kind for kind, *_ in records) == expected_counts, "Ledger counts differ from the planned counts")
    qa = {(uid, arm): row for (kind, uid, arm, repeat), row in records.items() if kind == "qa" and repeat is None}
    timing = {(uid, arm, repeat): row for (kind, uid, arm, repeat), row in records.items() if kind == "timing"}
    require(qa.keys() == {(uid, arm) for uid in items for arm in ARMS}
            and timing.keys() == {(uid, arm, rep) for uid in timing_ids for arm in ARMS for rep in REPEATS},
            "QA and timing require identical parent admissions over all arms")
    require({(uid, arm, repeat) for kind, uid, arm, repeat in records if kind == "gate"}
            == {(uid, arm, None) for uid in gate_ids for arm in ARMS}, "The actual gate requests differ from the declared fixtures")
    for uid in gate_ids:
        item = items[uid]
        for arm in ARMS:
            check_ingress(records["gate", uid, arm, None], item, arm)
        low, source = (records["gate", uid, arm, None] for arm in (LOW, SOURCE))
        check_crop_pair(low, source, full=True)
    for (uid, arm), row in qa.items():
        check_ingress(row, items[uid], arm)
        require(not row["force_length"], f"Natural generation was forced at {uid}/{arm}")
    for (uid, arm, repeat), row in timing.items():
        check_ingress(row, items[uid], arm)
        elapsed_ms, first_seconds = row["elapsed_ms"], row["first_token_seconds"]
        require(row["force_length"] and row["generated_tokens"] == TIMING_TOKENS
                and isfinite(elapsed_ms) and isfinite(first_seconds) and 0 < 1000 * first_seconds <= elapsed_ms,
                f"Invalid fixed-16 timing at {uid}/{arm}/{repeat}")
        if arm == LOW:
            check_crop_pair(row, timing[uid, SOURCE, repeat], full=False)

    for uid, item in items.items():
        require(set(item["arms"]) == set(ARMS) and reference_check(item)
                and isinstance(item["gold"], str) and exact(item["gold"]) and item["topic_upsampled"] is True,
                f"Invalid frozen admissions or labels at {uid}")
        low, source = (qa[uid, arm] for arm in (LOW, SOURCE))
        require(low["visual_k"] <= qa[uid, NATIVE]["visual_k"], f"Dual input exceeds native budget at {uid}")
        check_crop_pair(low, source, full=True)

    proof = {"counts": expected_counts, "same_parent_admissions_all_arms": True, "matched_crop_layout_parents": len(items),
             "different_crop_rgb_and_bf16_parents": len(items), "full_context_and_mrope_gate_parents": len(gate_ids),
             "height_bands": dict(bands), "manifest_sha256": manifest_sha, "panel_sha256": panel_sha,
             "ledger_sha256": sha(ledger_path), "freeze_sha256": verify_freeze(run), "actual_gate_passed": True}
    return items, qa, timing, proof


def measure_quality(items, qa):
    metrics = official_metrics()
    rows = []
    for uid, item in items.items():
        outputs = {arm: qa[uid, arm] for arm in ARMS}
        answers = {arm: row["answer"] for arm, row in outputs.items()}
        rows.append({"id": uid, "parent": item["parent"], "question": item["question"], "gold": item["gold"],
                     "answers": answers,
                     "consensus": {arm: metrics.score("TextVQA_VAL", answer, {"answers": item["answers"]})["raw_score"]
                                   for arm, answer in answers.items()},
                     "literal": {arm: exact(answer) == exact(item["gold"]) for arm, answer in answers.items()},
                     "visual_k": {arm: row["visual_k"] for arm, row in outputs.items()},
                     "truncated": {arm: row["truncated"] for arm, row in outputs.items()}})
    contrast = {metric: {f"{left}_minus_{right}": paired([row[metric][left] for row in rows],
                                                         [row[metric][right] for row in rows])
                         for left, right in CONTRASTS} for metric in ("consensus", "literal")}
    primary = contrast["consensus"][f"{SOURCE}_minus_{LOW}"]
    by_arm = {arm: {"consensus_pct": 100 * sum(row["consensus"][arm] for row in rows) / len(rows),
                    "literal_correct": sum(row["literal"][arm] for row in rows),
                    "visual_k_median": median(row["visual_k"][arm] for row in rows),
                    "visual_k_range": [min(row["visual_k"][arm] for row in rows), max(row["visual_k"][arm] for row in rows)],
                    "empty": sum(not row["answers"][arm].strip() for row in rows),
                    "truncated": sum(row["truncated"][arm] is True for row in rows)} for arm in ARMS}
    return {"parents": len(rows), "metric_sources": metrics.metadata, "by_arm": by_arm, "comparisons": contrast,
            "source_over_low_gate_passed": primary["delta_pp"] >= 5 - 1e-9 and primary["ci95_pp"][0] > 1e-9,
            "rows": rows}


def measure_timing(records):
    ids = list(dict.fromkeys(uid for uid, *_ in records))
    rows = {uid: {arm: {"e2e_ms": median(records[uid, arm, rep]["elapsed_ms"] for rep in REPEATS),
                        "first_token_ms": 1000 * median(records[uid, arm, rep]["first_token_seconds"] for rep in REPEATS)}
                  for arm in ARMS} for uid in ids}
    measures = ("e2e_ms", "first_token_ms")
    arm_medians = {arm: {measure: median(rows[uid][arm][measure] for uid in ids) for measure in measures} for arm in ARMS}
    contrasts = {}
    for left, right in CONTRASTS:
        contrasts[f"{left}_minus_{right}"] = {
            measure: {"paired_median_delta_ms": median(row[left][measure] - row[right][measure] for row in rows.values()),
                      "paired_median_ratio": median(row[left][measure] / row[right][measure] for row in rows.values())}
            for measure in measures}
    flags = [row.get("resource_competed") for row in records.values()]
    return {"parents": len(ids), "repeats": len(REPEATS), "fixed_output_tokens": TIMING_TOKENS,
            "e2e_scope": "Source open/decode, resize and crop, preprocessing, transfer, synchronized generation and text decode.",
            "resource_observed_requests": sum(flag is True or flag is False for flag in flags),
            "resource_competed_requests": sum(flag is True for flag in flags),
            "by_arm": arm_medians, "comparisons": contrasts, "parent_medians": rows}


def markdown(results):
    quality, timing = results["quality"], results["timing"]
    lines = ["# 同预算真实问答的已知框探索", "",
             f"{quality['parents']} 张项目已接触的 TextVQA 父图，每图一道原始问题。已知框来自标注，全部父图进入四臂评分。", "",
             "| 条件 | 十票共识分 | 字面正确数 | 实际视觉 token 范围 |", "| --- | ---: | ---: | ---: |"]
    for arm, row in quality["by_arm"].items():
        lo, hi = row["visual_k_range"]
        lines.append(f"| `{arm}` | {row['consensus_pct']:.2f}% | {row['literal_correct']}/{quality['parents']} | {lo}–{hi} |")
    lines.extend(["", "| 配对共识分对照 | 差值 pp | 95% 父图区间 pp | 提分／损分 |", "| --- | ---: | ---: | ---: |"])
    for name, row in quality["comparisons"]["consensus"].items():
        lo, hi = row["ci95_pp"]
        lines.append(f"| `{name}` | {row['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {row['gain']}／{row['loss']} |")
    verdict = "通过" if quality["source_over_low_gate_passed"] else "未通过"
    lines.extend(["", f"原图裁框减低清裁框{verdict}预定探索门槛（至少 +5 pp 且 95% 父图区间下界大于零）。",
                  "", f"定长计时使用 {timing['parents']} 张父图，每臂两次、每次生成 16 token。先取题内重复中位数，再取父图中位数。", "",
                  "| 条件 | 端到端中位数 ms | 首 token 中位数 ms |", "| --- | ---: | ---: |"])
    for arm, row in timing["by_arm"].items():
        lines.append(f"| `{arm}` | {row['e2e_ms']:.2f} | {row['first_token_ms']:.2f} |")
    lines.extend(["", "计时含开图、裁剪、缩放、处理和生成。已知框由标注提供，自动定位开销须另测。",
                  f"{timing['resource_observed_requests']}/{COUNTS['timing']} 条计时有逐请求竞争观测，其中 {timing['resource_competed_requests']} 条记录到竞争。",
                  "配对时延为小样本诊断。", "", "[逐图评分与配对时延](report.json) · [实际请求](../requests.jsonl)"])
    return "\n".join(lines) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("manifest", "panel", "run-dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run, manifest = args.run_dir.resolve(strict=True), args.manifest.resolve(strict=True)
    items, qa, fixed, proof = audit(run, manifest, args.panel.resolve(strict=True))
    result = {"scope": "Exploratory known-ROI upper bound on outcome-exposed TextVQA parents", "training": False,
              "audit": proof, "quality": measure_quality(items, qa), "timing": measure_timing(fixed)}
    path = run / "analysis/report.json"
    save(path, result)
    path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(result["quality"]["source_over_low_gate_passed"], path, flush=True)


if __name__ == "__main__":
    main()
