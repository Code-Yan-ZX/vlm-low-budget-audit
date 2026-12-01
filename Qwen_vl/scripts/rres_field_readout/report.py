"""Score raw field-readout predictions after the inference worker finishes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import ROOT, read, save

from .experiment import FIELD_ARMS, QUALITY_ARMS, TIMING_REPEATS


OLD_SCORES = (ROOT / "Qwen_vl/outputs/hawk_full/run_20261118"
              / "analysis_20261120T013128_539811Z_2621759/scores.jsonl")
CONTRASTS = (("local_hr", "rres"), ("local_hr", "local_lr"),
             ("local_hr", "ordinary_ocr"), ("local_hr", "uniform"),
             ("local_lr", "rres"), ("ordinary_ocr", "rres"), ("uniform", "rres"))


def paired(a, b, rng):
    delta = np.array(a) - np.array(b)
    sample = rng.integers(len(delta), size=(5000, len(delta)))
    return {"pp": float(100 * delta.mean()),
            "ci_pp": (100 * np.quantile(delta[sample].mean(axis=1), (.025, .975))).tolist(),
            "gain": int((delta > 1e-9).sum()), "harm": int((delta < -1e-9).sum()),
            "zero_to_positive": int(((np.array(a) > 0) & (np.array(b) == 0)).sum()),
            "perfect_to_lower": int(((np.array(b) == 1) & (np.array(a) < 1)).sum())}


def score_rows(items, targets, records, chosen):
    scorer = official_metrics()
    scores = {}
    field_summary = defaultdict(Counter)
    output = []
    for identity, item in items.items():
        joint = records["qa", identity, "+".join(FIELD_ARMS), 0]
        uniform = records["qa", identity, chosen, 0]
        predictions = {**joint["predictions"], "uniform": uniform["predictions"][chosen]}
        if set(predictions) != set(QUALITY_ARMS):
            raise ValueError(f"Wrong quality arms for {identity}")
        dataset = "TextVQA_VAL" if item["dataset"] == "TextVQA_TRAIN" else item["dataset"]
        targets_row = targets[identity]
        native = {a: scorer.score(dataset, p, targets_row)["raw_score"] for a, p in predictions.items()}
        scores[identity] = native
        field_summary[item["role"]]["kind/" + (joint["field_kind"] or "ineligible")] += 1
        if joint["localization"]:
            field_summary[item["role"]]["locator/" + joint["localization"]["reason"]] += 1
        for arm, diagnostic in joint["reader"].items():
            field_summary[item["role"]][arm + "/" + diagnostic["reason"]] += 1
        output.append({"id": identity, "parent": item["parent"], "dataset": item["dataset"],
                       "role": item["role"], "scores": native, "predictions": predictions,
                       "field_kind": joint["field_kind"],
                       "field_reasons": {a: v["reason"] for a, v in joint["reader"].items()},
                       "box": (joint["localization"] or {}).get("box"),
                       "draft_truncated": joint["native"]["truncated"],
                       "uniform_truncated": uniform["native"]["truncated"],
                       "rres_visual_tokens": joint["native"]["actual_keep_tokens"],
                       "uniform_visual_tokens": uniform["native"]["actual_keep_tokens"]})
    return scores, dict(field_summary), output


def costs(ids, records, chosen, rng):
    if not ids:
        return {}
    values = {}
    arm_names = {a: a for a in FIELD_ARMS} | {"uniform": chosen}
    samples = {}
    for label, arm in arm_names.items():
        by_parent = [[records["timing", i, arm, repeat] for repeat in range(TIMING_REPEATS)] for i in ids]
        rows = [row for parent in by_parent for row in parent]
        latency = np.array([[row["elapsed_ms"] for row in p] for p in by_parent])
        samples[label] = latency.mean(axis=1)
        values[label] = {
            "mean_ms": float(latency.mean()), "median_ms": float(np.median(latency)),
            "p95_ms": float(np.quantile(latency, .95)), "requests": len(rows),
            "vlm_first_token_mean_ms": float(np.mean([r["native"]["first_token_seconds"] * 1000 for r in rows])),
            "reader_mean_ms": float(np.mean([sum(a["reader_ms"] for a in r["reader"].values()) for r in rows])),
            "open_and_crop_mean_ms": float(np.mean([r["open_and_crop_ms"] for r in rows])),
            "post_localization_mean_ms": float(np.mean([r["localization_post_ms"] for r in rows])),
            "mean_visual_tokens": float(np.mean([r["native"]["actual_keep_tokens"] for r in rows])),
            "peak_allocated_bytes": max(r["native"]["peak_allocated_bytes"] for r in rows),
            "ocr_invocations": sum(sum(a["reader_ms"] > 0 for a in r["reader"].values()) for r in rows),
        }
    sample = rng.integers(len(ids), size=(5000, len(ids)))
    for label, value in values.items():
        ratios = samples[label][sample].mean(axis=1) / samples["rres"][sample].mean(axis=1) - 1
        value["over_rres_pct"] = float(100 * (samples[label].mean() / samples["rres"].mean() - 1))
        value["over_rres_ci_pct"] = (100 * np.quantile(ratios, (.025, .975))).tolist()
    return values


def chart_reference(items, scores, rng):
    identities = {i for i, x in items.items() if x["role"] == "transfer"}
    reference = {}
    with OLD_SCORES.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] in identities and row["arm"] == "hawk20":
                if row["parent"] != items[row["id"]]["parent"]:
                    raise ValueError("Chart reference father image mismatch")
                reference[row["id"]] = row["score"]
    if set(reference) != identities:
        raise ValueError("Missing matching HAWK rows on Chart transfer panel")
    ids = sorted(identities)
    return {"hawk_pct": 100 * sum(reference.values()) / len(ids),
            "local_hr_minus_hawk": paired([scores[i]["local_hr"] for i in ids],
                                          [reference[i] for i in ids], rng),
            "rres_minus_hawk": paired([scores[i]["rres"] for i in ids],
                                      [reference[i] for i in ids], rng)}


def challenge_binding(rows, targets, words):
    """Score confusions with another annotated year when the gold year is present."""
    year = re.compile(r"(?:1[5-9]|20|21)\d{2}")
    result = Counter()
    for row in rows:
        if row["role"] != "challenge":
            continue
        i = row["id"]
        candidates = {word.strip(".,;:()[]' ") for word in words[i]}
        candidates = {candidate for candidate in candidates if year.fullmatch(candidate)}
        votes = Counter(answer.strip() for answer in targets[i]["answers"])
        gold = {answer for answer, count in votes.items() if count >= 3 and year.fullmatch(answer)}
        if len(gold) != 1 or not (gold & candidates) or not (candidates - gold):
            continue
        rivals = candidates - gold
        result["qualified_silver_rows"] += 1
        for arm, prediction in row["predictions"].items():
            result[arm + "/rival_year"] += prediction.strip() in rivals
        result["local_hr/replaced_gold_with_rival"] += (
            row["predictions"]["rres"].strip() in gold and row["predictions"]["local_hr"].strip() in rivals)
    return dict(result)


def render(report):
    lines = ["# R-res 局部字段读取首轮", "",
             "自然问答每题共享一个 R-res 草稿。R-res、原图局部、同框低清和整图 OCR 共用草稿。"
             "均匀升清单独运行。以下时延来自新的固定 16-token 独立请求。", "",
             "|面板|父图|R-res|原图局部|同框低清|整图 OCR|均匀升清|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in report["quality"].items():
        points = " | ".join(f'{row["scores_pct"][a]:.2f}%' for a in QUALITY_ARMS)
        lines.append(f"|{name}|{row['n']}|{points}|")
    for label, row in report["quality"].items():
        lines += ["", f"## {label} 配对差值", "",
                  "|比较|差值 pp|父图 bootstrap 95% CI|提分|降分|", "|---|---:|---:|---:|---:|"]
        for comparison, result in row["contrasts"].items():
            low, high = result["ci_pp"]
            lines.append(f"|{comparison}|{result['pp']:+.2f}|[{low:+.2f}, {high:+.2f}]|{result['gain']}|{result['harm']}|")
        if label in report["timing"]:
            lines += ["", "|条件|固定 16 均值 ms|中位数 ms|P95 ms|相对 R-res|OCR 次数|",
                      "|---|---:|---:|---:|---:|---:|"]
            for arm, time in report["timing"][label].items():
                lines.append(f"|{arm}|{time['mean_ms']:.2f}|{time['median_ms']:.2f}|{time['p95_ms']:.2f}|"
                             f"{time['over_rres_pct']:+.2f}%|{time['ocr_invocations']}|")
    lines += ["", "## 晋级条件", ""]
    for label, value in report["gates"].items():
        lines.append(f"- {label} {'通过' if value else '未通过'}")
    ref = report["chart_reference"]
    binding = report["challenge_binding"]
    lines += ["", f"同一 64 道已暴露 Chart 题的历史 HAWK 为 {ref['hawk_pct']:.2f}%。"
              f"本轮 R-res 相对 HAWK {ref['rres_minus_hawk']['pp']:+.2f}pp，"
              f"原图局部相对 HAWK {ref['local_hr_minus_hawk']['pp']:+.2f}pp。", "",
              "Text 主面板来自发布的 TRAIN 数据，按本项目可核历史排重。"
              "挑战题根据数据 OCR 中多个不同年份富集。它衡量含干扰值时的行为，不能替代主面板。"
              f"其中 {binding.get('qualified_silver_rows', 0)} 题的 OCR 同时包含高共识答案和另一个年份，"
              f"R-res／原图局部答成其他年份的次数为 {binding.get('rres/rival_year', 0)}／"
              f"{binding.get('local_hr/rival_year', 0)}。这个银标来自数据 OCR。"
              "Chart 为固定迁移保护面板，无法证实完整 ChartQA 的非劣。"
              "父图区间为探索性，另存逐题得失和读字器弃答原因。"]
    return "\n".join(lines) + "\n"


def analyze(run, output_name="analysis"):
    run = run.resolve()
    panel = read(run / "panel.json")
    targets = read(run / "data/targets_private.json")
    ocr_words = read(run / "data/ocr_tokens.json")
    transfer_groups = read(run / "data/preparation_audit.json")["transfer"]
    items = {x["id"]: x for x in panel["items"] if x["id"] in panel["main"]}
    chosen = read(run / "calibration.json")["uniform_arm"]
    uri = (run / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",) or counts != panel["expected"]:
            raise ValueError("Main raw request coverage or DB integrity failed")
        records = {(kind, i, arm, repeat): json.loads(payload) for kind, i, arm, repeat, payload in db.execute(
            "SELECT kind,id,arm,repeat,payload_json FROM records WHERE kind IN ('qa','timing')")}
    if any(k[0] == "timing" and r["resource"]["resource_competed"]
           for k, r in records.items()):
        raise ValueError("Timing contains nonqualified resource observations")
    rng = np.random.default_rng(20261120)
    scores, field_summary, detailed = score_rows(items, targets, records, chosen)
    groups = defaultdict(list)
    for identity, item in items.items():
        groups[item["role"]].append(identity)
        if item["role"] == "transfer":
            target = targets[identity]
            split = target.get("split") or (target.get("source_annotation_fields") or {}).get("split")
            groups[split].append(identity)
            if split == "test_human":
                chart_group = transfer_groups[identity]["chart_group"]
                groups["test_" + chart_group].append(identity)
    quality, timing = {}, {}
    for role in ("confirm", "challenge", "transfer", "test_human", "test_augmented",
                 "test_human_color", "test_human_other"):
        ids = groups.get(role)
        if not ids:
            continue
        values = {a: [scores[i][a] for i in ids] for a in QUALITY_ARMS}
        quality[role] = {"n": len(ids),
                         "scores_pct": {a: float(100 * np.mean(rows)) for a, rows in values.items()},
                         "contrasts": {a + " − " + b: paired(values[a], values[b], rng) for a, b in CONTRASTS}}
        time_summary = costs([i for i in ids if i in panel["timing"]], records, chosen, rng)
        if time_summary:
            timing[role] = time_summary
    chart = chart_reference(items, scores, rng)
    q = quality["confirm"]["contrasts"]
    t = timing["confirm"]
    equal_time = abs(t["uniform"]["mean_ms"] / t["local_hr"]["mean_ms"] - 1) <= .02
    chart_delta = quality["transfer"]["contrasts"]["local_hr − rres"]["pp"]
    report = {"counts": counts, "attempts": attempts, "uniform_arm": chosen,
              "quality": quality, "timing": timing, "field_summary": field_summary, "chart_reference": chart,
              "challenge_binding": challenge_binding(detailed, targets, ocr_words),
              "gates": {"独立 TextVQA 相对 R-res 净增 ≥2pp": q["local_hr − rres"]["pp"] >= 2,
                        "TextVQA 固定 16 均值开销 ≤5%": t["local_hr"]["over_rres_pct"] <= 5,
                        "均匀升清与原图局部实测时延相差 ≤2%": equal_time,
                        "原图局部胜过等时均匀升清": equal_time and q["local_hr − uniform"]["pp"] > 0,
                        "Chart 保护面板相对 R-res 降幅 ≤1pp": chart_delta >= -1,
                        "Chart 保护面板保留既有 HAWK 正优势": chart["local_hr_minus_hawk"]["pp"] > 0}}
    out = run / output_name
    out.mkdir(exist_ok=False)
    save(out / "report.json", report)
    (out / "report.md").write_text(render(report), encoding="utf-8")
    with (out / "scores.jsonl").open("x", encoding="utf-8") as handle:
        for row in detailed:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-name", default="analysis")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name:
        parser.error("--output-name must be a single directory name")
    analyze(args.run, args.output_name)
