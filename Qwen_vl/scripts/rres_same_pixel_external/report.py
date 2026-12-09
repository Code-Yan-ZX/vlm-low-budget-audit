"""Audit and score the independent English ZoomGainBench OCR crossover."""

import argparse
import ast
from hashlib import sha256
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from scripts.rres_auto_roi.analyze import exact
from scripts.rres_merger_crossover.report import expected_map, ledger, map_sha
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import read, save, sha


ARMS = ("AA", "AB", "BB")
GATES = ("AA_stock", "BB_stock", *ARMS)
SCALES = {"A": "native", "B": "same_pixels"}
SOURCE_REVISION = "cf77d2f028920a3cac51a7931e88688b1df52bf6"
SCORER_REVISION = "925ad1295c3ac0e25463339dcf89e20ff5125f64"
SCORER_SOURCE_SHA256 = "dec5132e2ca506cc0e6fd1c1de163e44d4246165d357d6d5bd86c64819af93df"
SCORER_SOURCE_URL = f"https://github.com/inclusionAI/ZoomGain/blob/{SCORER_REVISION}/eval_ZoomGainBench/benchmark_core.py"
SCORER_FUNCTIONS = {"extract_last_answer_tag", "levenshtein_distance", "thresholded_anls", "score_answer"}
SCORING_SPEC = {"metric": "thresholded_anls", "similarity_threshold": 0.7, "threshold_inclusive": True,
                "case_sensitive": True, "space_sensitive": False}
METRICS = ("lexical_exact", "official_anls")
EPS = 1e-9
PROMPT_SUFFIX = "\nPut only the transcription in <answer>...</answer>. Preserve capitalization, spacing, punctuation, and symbols."
DESTINATION_FIELDS = ("receiver_grid_thw", "grid_thw", "visual_k", "receiver_source_sha256", "receiver_rgb_sha256",
                      "receiver_packed_sha256", "receiver_pixel_values_shape", "prompt_sha256", "rendered_prompt_sha256",
                      "input_ids_sha256", "prompt_tokens", "text_prompt_tokens", "image_slots", "prefill_position_ids_sha256",
                      "prefill_cache_position_sha256", "rope_deltas_sha256", "next_decode_position_ids_sha256",
                      "prefill_cache_length_before", "prefill_cache_length")
DONOR_FIELDS = ("donor_grid_thw", "vision_grid_thw", "donor_k", "donor_rgb_sha256", "donor_packed_sha256",
                "donor_pixel_values_shape", "donor_source_sha256", "donor_features_sha256", "vision_calls", "image_feature_calls")
STOCK_FIELDS = (*DESTINATION_FIELDS, *DONOR_FIELDS, "answer", "token_ids", "generated_tokens", "truncated",
                "first_logits_sha256", "step_logits_sha256", "prefill_cache_length", "final_cache_length",
                "decode_position_ids_sha256", "mapped_features_sha256", "consumed_features_sha256", "map_sha256")


def load_scorer(path):
    if sha(path) != SCORER_SOURCE_SHA256:
        raise ValueError("Official evaluator differs from the pinned ZoomGainBench source")
    root = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    selected = [node for node in root.body if isinstance(node, ast.FunctionDef) and node.name in SCORER_FUNCTIONS]
    if {node.name for node in selected} != SCORER_FUNCTIONS:
        raise ValueError("The pinned evaluator does not contain the expected OCR scoring path")
    namespace = {"ANSWER_TAG_PATTERN": re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE),
                 "Any": Any, "math": math}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["extract_last_answer_tag"], namespace["score_answer"]


def score_answer(prediction, annotation, scorer):
    extract, evaluate = scorer
    tagged, tags = extract(prediction)
    official = evaluate(tagged, annotation)
    # Use the project's literal comparison, including bare text for a response with no tags.
    lexical = prediction if tags == 0 else tagged
    return {"lexical_exact": int(lexical is not None and exact(lexical) == exact(annotation["answer"])),
            "official_anls": official["score"], "official_full_credit": official["full_credit"],
            "official_details": official["score_details"], "answer_tag_count": tags, "official_extracted": tagged}


def roster_from(manifest):
    data = read(manifest)
    items = data["items"]
    roster = {item["id"]: item for item in items}
    n = len(items)
    if (data["dataset"] != "ZoomGainBench" or data["dataset_revision"] != SOURCE_REVISION or not 2 <= n <= 128
            or len(roster) != n or len({item["parent"] for item in items}) != n):
        raise ValueError("Expected a pinned, independent ZoomGainBench cohort with 2–128 distinct parents")
    for item in items:
        if (item["language"] != "en" or item["question_type"] != "ocr" or item["answer_format"] != "open_ended"
                or item["scoring"] != SCORING_SPEC or not isinstance(item["question"], str) or not item["question"].strip()
                or not isinstance(item["answer"], str) or not exact(item["answer"]) or item["gold"] != item["answer"]
                or item["prompt"] != item["question"] + PROMPT_SUFFIX):
            raise ValueError(f"Unexpected official OCR reference or task annotation: {item['id']}")
        a, b = (item["views"][name] for name in SCALES.values())
        for view in (a, b):
            t, h, w = view["grid"]
            if t != 1 or h % 2 or w % 2 or min(h, w) < 2 or view["wh"] != [14 * w, 14 * h]:
                raise ValueError(f"Invalid Qwen2.5 visual geometry for {item['id']}")
        if min(y - x for x, y in zip(a["grid"][1:], b["grid"][1:])) < 0 or a["grid"] == b["grid"]:
            raise ValueError(f"Expected a genuine enlargement for {item['id']}")
    return roster


def request_aligned(row, item, arm, gate, cpu):
    mode = arm.removesuffix("_stock")
    donor, receiver = (item["views"][SCALES[side]] for side in mode)
    a, b = ([int(n) for n in view["grid"]] for view in (donor, receiver))
    indices = expected_map(a, b)
    metadata = {
        "parent": item["parent"], "status": "complete", "vision_calls": 1, "image_feature_calls": 1, "image_slots": 1,
        "donor_grid_thw": [a], "vision_grid_thw": [a], "receiver_grid_thw": [b], "grid_thw": [b],
        "donor_k": a[1] * a[2] // 4, "visual_k": b[1] * b[2] // 4,
        "donor_source_sha256": donor["sha256"], "receiver_source_sha256": receiver["sha256"],
        "donor_rgb_sha256": donor["rgb_sha256"], "receiver_rgb_sha256": receiver["rgb_sha256"],
        "prompt_sha256": sha256(item["prompt"].encode()).hexdigest(), "map_sha256": map_sha(indices),
        "prefill_cache_length_before": 0,
    }
    mismatch = [key for key, value in metadata.items() if row[key] != value]
    if mismatch or (gate and row["map_indices"] != indices):
        raise ValueError(f"Input, geometry or map differs for {item['id']}/{arm}: {mismatch}")
    if row["donor_pixel_values_shape"][0] != a[1] * a[2] or row["receiver_pixel_values_shape"][0] != b[1] * b[2]:
        raise ValueError(f"Packed patch count differs for {item['id']}/{arm}")
    visual_checks = {"rgb_sha256": "pixel_sha256", "packed_sha256": "packed_pixels_sha256", "grid_thw": "grid_thw",
                     "pixel_values_shape": "pixel_values_shape"}
    for prefix, side in zip(("donor", "receiver"), mode):
        if any(row[f"{prefix}_{key}"] != cpu[side][witness] for key, witness in visual_checks.items()):
            raise ValueError(f"Actual {prefix} raster pack differs from CPU preflight for {item['id']}/{arm}")
    input_fields = ("input_ids_sha256", "prompt_sha256", "rendered_prompt_sha256", "prompt_tokens", "text_prompt_tokens",
                    "prefill_cache_length_before", "prefill_cache_length")
    if any(row[key] != cpu[mode[1]][key] for key in input_fields):
        raise ValueError(f"Actual receiver tokenization differs from CPU preflight for {item['id']}/{arm}")
    n = len(row["token_ids"])
    if (not isinstance(row["answer"], str) or not 0 < n == row["generated_tokens"] <= 2048
            or len(row["step_logits_sha256"]) != n or row["first_logits_sha256"] != row["step_logits_sha256"][0]
            or row["prefill_cache_length"] != row["prompt_tokens"]
            or row["final_cache_length"] != row["prefill_cache_length"] + n - 1
            or row["decode_position_ids_sha256"] != (row["next_decode_position_ids_sha256"] if n > 1 else None)
            or any(not row[key] or not all(row[key].values())
                   for key in ("runtime_integrity", "interface_checks", "reference_checks", "external_checks"))
            or row["mapped_features_sha256"] != row["consumed_features_sha256"]
            or (mode[0] == mode[1] and row["mapped_features_sha256"] != row["donor_features_sha256"])):
        raise ValueError(f"Incomplete generation or feature witness for {item['id']}/{arm}")


def compare_rows(uid, records, gate=False):
    comparisons = [("AB", "BB", DESTINATION_FIELDS), ("AA", "AB", DONOR_FIELDS)]
    if gate:
        comparisons.extend((arm, f"{arm}_stock", STOCK_FIELDS) for arm in ("AA", "BB"))
        if records["AB"]["consumed_features_sha256"] == records["BB"]["consumed_features_sha256"]:
            raise ValueError(f"Active donor swap did not change the consumed B-layout features on gate fixture {uid}")
    for test, baseline, keys in comparisons:
        got, expected = records[test], records[baseline]
        different = [key for key in keys if got[key] != expected[key]]
        if different:
            raise ValueError(f"Matched donor or receiver layout, or stock replay, failed for {uid}/{test},{baseline}: {different}")


def audit_run(run, state, manifest, roster):
    n = len(roster)
    totals = {"gate": len(GATES) * 2, "qa": n * len(ARMS)}
    if state["counts"] != totals or state["completed_parents"] != n:
        raise ValueError("Expected every measured arm for every frozen parent and ten live gate requests")
    preflight = run / "worker_preflight.json"
    pre = read(preflight)
    bindings = {"manifest_sha256": sha(manifest), "dataset": "ZoomGainBench", "dataset_revision": SOURCE_REVISION,
                "expected_counts": totals, "parents": n, "max_new_tokens": 2048}
    for where, record in (("CPU preflight", pre), ("GPU terminal", state)):
        if any(record[key] != value for key, value in bindings.items()) or set(record["arms"]) != set(ARMS) or set(record["gate_arms"]) != set(GATES):
            raise ValueError(f"{where} does not bind the independent three-arm experiment")
    if state["worker_preflight_sha256"] != sha(preflight) or pre["inputs"].keys() != roster.keys():
        raise ValueError("Actual run does not bind the CPU raster packs for all parents")
    receipt = read(run / "gpu_gates.json")
    fixtures = set(state["gates"])
    candidates = list(roster)
    first = candidates[0]
    shape = lambda uid: [roster[uid]["views"][name]["grid"] for name in SCALES.values()]
    expected_fixtures = [first, next((uid for uid in candidates[1:] if shape(uid) != shape(first)), candidates[1])]
    if (len(fixtures) != 2 or fixtures != set(pre["gates"]) or fixtures - roster.keys()
            or state["gates"] != expected_fixtures or pre["gates"] != expected_fixtures
            or receipt["passed"] is not True or receipt["expected_count"] != totals["gate"]
            or set(receipt["comparisons"]) != fixtures
            or not all(checks and all(checks.values()) for group in receipt["comparisons"].values() for checks in group.values())):
        raise ValueError("Expected two real five-arm stock and matched-layout fixtures")
    qa = ledger(run / "requests.jsonl", "qa", {(uid, arm) for uid in roster for arm in ARMS})
    gates = ledger(run / "requests.jsonl", "gate", {(uid, arm) for uid in fixtures for arm in GATES})
    for rows, kind, names, wanted in ((qa, "qa", ARMS, roster), (gates, "gate", GATES, fixtures)):
        for uid in wanted:
            records = {arm: rows[uid, arm] for arm in names}
            for arm, row in records.items():
                request_aligned(row, roster[uid], arm, gate=kind == "gate", cpu=pre["inputs"][uid])
            compare_rows(uid, records, gate=kind == "gate")
    return qa, {**bindings, "actual_counts": totals, "gate_fixture_ids": expected_fixtures, "stock_full_replays": 4,
                "requests_sha256": sha(run / "requests.jsonl")}


def score_rows(roster, qa, scorer):
    for uid, item in roster.items():
        requests = {a: qa[uid, a] for a in ARMS}
        answers = {a: row["answer"] for a, row in requests.items()}
        yield {"id": uid, "parent": item["parent"], "official_reference_answer": item["answer"], "answers": answers,
               "scores": {a: score_answer(text, item, scorer) for a, text in answers.items()},
               "truncated": {a: row["truncated"] for a, row in requests.items()},
               "visual_k": {a: row["visual_k"] for a, row in requests.items()},
               "donor_k": {a: row["donor_k"] for a, row in requests.items()}}


def summarize(rows):
    base = {"parents": len(rows), "metrics": {},
            "empty": {a: sum(not row["answers"][a].strip() for row in rows) for a in ARMS},
            "truncated": {a: sum(row["truncated"][a] for row in rows) for a in ARMS},
            "tag_valid": {a: sum(row["scores"][a]["official_extracted"] is not None for row in rows) for a in ARMS},
            "official_full_credit": {a: sum(row["scores"][a]["official_full_credit"] for row in rows) for a in ARMS}}
    for metric in METRICS:
        score = {a: np.array([row["scores"][a][metric] for row in rows], dtype=float) for a in ARMS}
        comparisons = {}
        for target, control in (("BB", "AA"), ("BB", "AB"), ("AB", "AA")):
            a, b = score[target], score[control]
            gain = int(np.sum((a >= 1 - EPS) & (b <= EPS)))
            harm = int(np.sum((b >= 1 - EPS) & (a <= EPS)))
            comparisons[f"{target}_minus_{control}"] = {**paired(a, b), "strict_repairs": gain,
                "strict_harms": harm, "strict_net": gain - harm}
        base["metrics"][metric] = {"sum": {a: float(v.sum()) for a, v in score.items()},
                                   "mean": {a: float(v.mean()) for a, v in score.items()}, "contrasts": comparisons}
    return base


def decide(summary):
    literal, official = (summary["metrics"][name]["contrasts"] for name in METRICS)
    donor, native = "BB_minus_AB", "BB_minus_AA"
    checks = {"literal_native_ci_positive": literal[native]["ci95_pp"][0] > 0,
              "literal_donor_ci_positive": literal[donor]["ci95_pp"][0] > 0,
              "literal_donor_at_least_2pp": literal[donor]["delta_pp"] >= 2,
              "official_native_point_positive": official[native]["delta_pp"] > 0,
              "official_donor_point_positive": official[donor]["delta_pp"] > 0}
    return {"outcome": "external_confirmation_gate_passed" if all(checks.values()) else "external_confirmation_gate_not_met",
            "checks": checks}


def analyze(run, manifest, official_scorer):
    terminal = read(run / "status.json")
    if terminal["stage"] != "complete":
        return {"decision": {"outcome": "hold_execution_incomplete"}, "terminal": terminal}
    try:
        scorer = load_scorer(official_scorer)
        roster = roster_from(manifest)
        qa, audit = audit_run(run, terminal, manifest, roster)
    except (KeyError, ValueError, OSError) as exc:
        return {"decision": {"outcome": "hold_interface_or_scoring_audit_failed", "reason": str(exc)}, "terminal": terminal}
    rows = list(score_rows(roster, qa, scorer))
    summary = summarize(rows)
    return {"decision": decide(summary), "summary": summary, "audit": audit,
            "dataset": {"name": "ZoomGainBench", "revision": SOURCE_REVISION, "scope": "Independent English open OCR subset"},
            "official_evaluator": {"revision": SCORER_REVISION, "source_sha256": SCORER_SOURCE_SHA256,
                                   "source_url": SCORER_SOURCE_URL, "spec": SCORING_SPEC},
            "literal_primary": "Project normalization applied to the last complete tagged answer or the entire response if no tagged span exists.",
            "rows": rows}


def render(result):
    outcome = result["decision"]["outcome"]
    lines = ["# ZoomGainBench 同像素放大外部复验", "", f"判定 `{outcome}`。"]
    if "summary" not in result:
        if "reason" in result["decision"]:
            lines.append(result["decision"]["reason"])
        return "\n".join(lines) + "\n"
    summary = result["summary"]
    n = summary["parents"]
    lines.extend(["", f"{n} 张独立父图，各一道英语开放 OCR 问题。AA 使用原生低清，BB 使用同一像素放大的视觉编码与语言布局，"
                  "AB 在同一 B 语言布局消费 A 的视觉向量。", "",
                  "| 指标 | AA | AB | BB |", "|---|---:|---:|---:|"])
    labels = {"lexical_exact": "项目字面精确（主指标）", "official_anls": "官方门槛 ANLS（次指标）"}
    for metric in METRICS:
        means = summary["metrics"][metric]["mean"]
        values = [f"{summary['metrics'][metric]['sum'][arm]:.0f}/{n}" if metric == "lexical_exact" else f"{means[arm]:.2%}"
                  for arm in ARMS]
        lines.append(f"| {labels[metric]} | " + " | ".join(values) + " |")
    lines.append("| 有效答案标签 | " + " | ".join(f"{summary['tag_valid'][arm]}/{n}" for arm in ARMS) + " |")
    lines.extend(["", "| 指标 | 比较 | 差值（pp） | 95% 父图区间（pp） |", "|---|---|---:|---:|"])
    for metric in METRICS:
        for key, rec in summary["metrics"][metric]["contrasts"].items():
            lo, hi = rec["ci95_pp"]
            lines.append(f"| {labels[metric]} | {key.replace('_minus_', ' − ')} | {rec['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines.extend(["", "字面精确按项目归一化评分。存在完整标签时取末次转写，零标签时使用原始答复。"
                  "官方评分沿用发布代码，有效标签缺失计零。",
                  "", "[固定版本官方评分源]({}) · [结构化结果](report.json) · [逐请求账本](../requests.jsonl)".format(SCORER_SOURCE_URL)])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "run-dir", "official-scorer"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = analyze(run, args.manifest.resolve(), args.official_scorer.resolve())
    output = run / "analysis"
    save(output / "report.json", result)
    (output / "report.md").write_text(render(result), encoding="utf-8")
    print(result["decision"]["outcome"], flush=True)
    return int("summary" not in result)


if __name__ == "__main__":
    raise SystemExit(main())
