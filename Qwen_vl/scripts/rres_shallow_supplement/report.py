"""CPU analysis for the bounded first-block update experiment."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_night_uniform.report import DRAWS, EPS, bootstrap
from scripts.rres_repair.common import read, save, sha
from scripts.rres_shallow_dense.report import summarize_timing, unique
from .protocol import NATURAL_CAP, QA_ARMS, TIMING_ARMS, TIMING_CAP, TIMING_REPEATS


STOCK, A = "rres20", "shallow_dense"
NEW = QA_ARMS
SCALE = "uniform118"
TEXT = "TextVQA_VAL"
CHART = "ChartQA_TEST"
DOMAINS = (TEXT, CHART, "RealWorldQA")
SEED = 20261124
RANDOM = ("text_random", "chart_random", "real_random")
STRICT = ("text_native_win", "text_a_win", "chart_native_win", "chart_a_win")
FIELDS = ("native_rms", "dense_rms", "scaled_injection_rms", "cosine", "native_gain_scale")
GROUP_NAMES = {"text_random": "TextVQA 抽样", "chart_random": "ChartQA 抽样", "real_random": "RealWorldQA 抽样",
               "chart_color": "ChartQA 人写颜色", "text_native_win": "TextVQA 原生满分、A 零分",
               "text_a_win": "TextVQA A 满分、原生零分", "chart_native_win": "ChartQA 原生满分、A 零分",
               "chart_a_win": "ChartQA A 满分、原生零分"}


def inputs(run, panel):
    items = unique(read(run / panel["items_manifest"])["items"], "manifest")
    targets = read(run / panel["targets"])["targets"]
    with (run / panel["references"]).open(encoding="utf-8") as handle:
        refs = unique([json.loads(line) for line in handle], "frozen A references")
    main_ids = set(panel["main"])
    if (set(items) != set(targets) or set(items) != set(refs) or set(panel["groups"]) != set(GROUP_NAMES)
            or len(main_ids) != len(panel["main"]) or main_ids != set().union(*panel["groups"].values())):
        raise ValueError("Mismatch in frozen main, group, input, reference or target membership")
    sizes = {k: len(panel["groups"][k]) for k in (*RANDOM, "chart_color")}
    if sizes != dict(zip((*RANDOM, "chart_color"), (256, 128, 96, 232))):
        raise ValueError(f"Unexpected outcome-independent panel sizes {sizes}")
    for name, ids in panel["groups"].items():
        if len(ids) != len(set(ids)) or not ids:
            raise ValueError(f"Empty panel or duplicate question in {name}")
        domain = {"text": TEXT, "chart": CHART, "real": "RealWorldQA"}[name.split("_")[0]]
        for uid in ids:
            ref = refs[uid]
            if (items[uid]["dataset"] != domain or targets[uid]["dataset"] != domain or ref["dataset"] != domain
                    or items[uid]["parent"] != ref["parent"] or (name == "chart_color" and not ref["chart_human_color"])):
                raise ValueError(f"Reference or subset membership mismatch at {uid}/{name}")
            if name in STRICT:
                winner, loser = (STOCK, A) if name.endswith("native_win") else (A, STOCK)
                if abs(ref["scores"][winner] - 1) > EPS or abs(ref["scores"][loser]) > EPS:
                    raise ValueError(f"Invalid strict comparison at {uid}/{name}")
    return items, targets, refs


def read_generations(run, panel, plan, items, refs):
    qa_ids = {(uid, arm) for uid in panel["main"] for arm in NEW}
    formal_ids = panel["timing"]
    formal_arms, repeats = plan["timing_arms"], plan["timing_repeats"]
    if (tuple(formal_arms) != TIMING_ARMS or repeats != TIMING_REPEATS
            or len(formal_ids) != len({items[uid]["parent"] for uid in formal_ids})):
        raise ValueError("Formal timing contract differs")
    time_keys = {(uid, arm, rep) for uid in formal_ids for arm in formal_arms for rep in range(repeats)}
    qa, times, diagnostic = {}, {}, {}
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",) or counts != plan["expected"]:
            raise ValueError(f"Ledger corrupt or incomplete {counts}, expected {plan['expected']}")
        for kind, uid, domain, parent, arm, rep, cap, raw in db.execute(
            "SELECT kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records "
            "WHERE kind IN ('qa','timing','diagnostic')"
        ):
            row = json.loads(raw)
            if (uid not in items or domain != items[uid]["dataset"] or parent != items[uid]["parent"]
                    or row["status"] != "complete" or not row["runtime_integrity"] or not all(row["runtime_integrity"].values())
                    or not 0 < row["generated_tokens"] <= cap or len(row["output_token_ids"]) != row["generated_tokens"]):
                raise ValueError(f"Unqualified row {kind}/{uid}/{arm}/{rep}")
            if arm != SCALE and (row["image_grid_thw"] != refs[uid]["grids"][STOCK]
                                 or row["actual_keep_tokens"] != refs[uid]["visual_tokens"][STOCK]):
                raise ValueError(f"Changed low-grid interface {uid}/{arm}")
            if kind == "qa":
                key = (uid, arm)
                if key not in qa_ids or key in qa or rep or row["force_length"] or cap != NATURAL_CAP:
                    raise ValueError(f"Unexpected natural answer {key}")
                qa[key] = {k: row[k] for k in ("text", "output_token_ids", "truncated", "actual_keep_tokens")}
            elif kind == "timing":
                key = (uid, arm, rep)
                if (key not in time_keys or key in times or not row["force_length"] or cap != TIMING_CAP
                        or row["generated_tokens"] != TIMING_CAP or row["resource"]["resource_competed"]):
                    raise ValueError(f"Unexpected formal timing {key}")
                wall, first = row["elapsed_ms"], 1000 * row["first_token_seconds"]
                stages = row["stage_milliseconds"]
                if not (math.isfinite(wall) and 0 < first <= wall and "vision_encoder" in stages
                        and all(math.isfinite(v) and v >= 0 for v in stages.values())):
                    raise ValueError(f"Invalid request clock or stage event {key}")
                times[key] = (wall, first, stages)
            else:
                if (arm != "supplement" or uid in diagnostic or rep or cap != 1 or not row["force_length"]
                        or row["generated_tokens"] != 1):
                    raise ValueError(f"Unexpected diagnostic request {uid}/{arm}")
                op = row["view"]["operator"]
                if not op["reference_passed"]:
                    raise ValueError(f"Diagnostic reference check failed at {uid}")
                diagnostic[uid] = op["delta_stats"]
    if set(qa) != qa_ids or set(times) != time_keys or set(diagnostic) != set(formal_ids):
        raise ValueError("Missing natural answers, formal timing pairs or diagnostic images")
    return qa, times, diagnostic, counts, attempts


def score_rows(panel, items, refs, targets, qa):
    metrics = official_metrics()
    rows = {}
    memberships = defaultdict(list)
    for group, uids in panel["groups"].items():
        for uid in uids:
            memberships[uid].append(group)
    for uid in panel["main"]:
        item, ref, target = items[uid], refs[uid], targets[uid]
        historical = {STOCK: STOCK, A: A}
        if item["dataset"] == TEXT:
            historical[SCALE] = "uniform_matched"
        row = {"id": uid, "dataset": item["dataset"], "parent": item["parent"], "groups": memberships[uid],
               "predictions": {}, "scores": {}, "output_ids": {}, "truncated": {}}
        for arm, old in historical.items():
            pred = ref["predictions"][old]
            score = metrics.score(item["dataset"], pred, target)["raw_score"]
            if not math.isclose(score, ref["scores"][old], abs_tol=EPS, rel_tol=0):
                raise ValueError(f"Historical native rescore differs {uid}/{arm}")
            row["predictions"][arm], row["scores"][arm] = pred, score
            row["output_ids"][arm], row["truncated"][arm] = ref["output_ids"][old], ref["truncated"][old]
        for arm in NEW:
            out = qa[uid, arm]
            row["scores"][arm] = metrics.score(item["dataset"], out["text"], target)["raw_score"]
            row["predictions"][arm], row["output_ids"][arm] = out["text"], out["output_token_ids"]
            row["truncated"][arm] = out["truncated"]
        rows[uid] = row
    return rows


def group_quality(group, rows, rng):
    arms = tuple(rows[0]["scores"])
    scores = {arm: np.array([r["scores"][arm] for r in rows]) for arm in arms}
    pairs = [(a, b) for a in NEW for b in (STOCK, A)]
    pairs += [("supplement", "weak_replace"), ("supplement", "native_gain")]
    if SCALE in arms:
        pairs += [(a, SCALE) for a in NEW]
    parents = [r["parent"] for r in rows]
    deltas = np.column_stack([scores[a] - scores[b] for a, b in pairs])
    intervals = np.quantile(bootstrap(deltas, parents, rng), [.025, .975], axis=0) * 100
    contrasts = {}
    for col, (arm, baseline) in enumerate(pairs):
        d = deltas[:, col]
        contrasts[f"{arm} - {baseline}"] = {"pp": float(100 * d.mean()), "ci_pp": intervals[:, col].tolist(),
                                           "gains": int((d > EPS).sum()), "harms": int((d < -EPS).sum())}
    result = {"questions": len(rows), "parents": len(set(parents)), "outcome_selected": group in STRICT,
              "scores_pct": {a: float(v.mean() * 100) for a, v in scores.items()}, "contrasts": contrasts,
              "blank": {a: sum(not r["predictions"][a].strip() for r in rows) for a in arms},
              "truncated": {a: sum(r["truncated"][a] for r in rows) for a in arms}}
    if group in STRICT:
        result["new_scores_on_strict_pairs"] = {
            a: {"full": int((scores[a] >= 1 - EPS).sum()), "partial": int(((scores[a] > EPS) & (scores[a] < 1 - EPS)).sum()),
                "zero": int((scores[a] <= EPS).sum())} for a in NEW}
    return result


def summarize_diagnostics(rows, items):
    by_domain = {}
    for domain in DOMAINS:
        observations = [stats for uid, stats in rows.items() if items[uid]["dataset"] == domain]
        fields = {}
        for key in FIELDS:
            values = [float(r[key]) for r in observations if r[key] is not None]
            if not all(math.isfinite(v) for v in values):
                raise ValueError(f"Nonfinite activation diagnostic {domain}/{key}")
            fields[key] = {"observed": len(values), "missing": len(observations) - len(values),
                           "mean": float(np.mean(values)) if values else None,
                           "median": float(np.median(values)) if values else None}
        by_domain[domain] = {"images": len(observations), "native_zero_rms": sum(r["native_zero_rms"] for r in observations),
                             "per_image_statistics": fields}
    return by_domain


def render(report):
    lines = ["# 第一层原生更新与密网格补充的配对结果", "",
             "每题在三种新条件下各生成一次。R-res、A 和 TextVQA 的 +18% 整图缩放使用此前同题回答，"
             "按相同官方指标重新核分。ChartQA 抽样集与人写颜色集分别汇总，共有题目只生成一次。", "",
             "|抽样范围|题数|父图|R-res|A|弱替换|补充|原生增幅对照|+18%|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in (*RANDOM, "chart_color"):
        q = report["quality"][name]
        cells = [f'{q["scores_pct"][a]:.2f}%' if a in q["scores_pct"] else "—"
                 for a in (STOCK, A, "weak_replace", "supplement", "native_gain", SCALE)]
        lines.append(f'|{GROUP_NAMES[name]}|{q["questions"]}|{q["parents"]}|' + "|".join(cells) + "|")
    lines += ["", "|抽样范围|配对比较|差值 pp|95% 区间|提分 / 掉分|", "|---|---|---:|---:|---:|"]
    for name in (*RANDOM, "chart_color"):
        for pair, comp in report["quality"][name]["contrasts"].items():
            lo, hi = comp["ci_pp"]
            lines.append(f'|{GROUP_NAMES[name]}|{pair}|{comp["pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|'
                         f'{comp["gains"]} / {comp["harms"]}|')
    lines += ["", "## 按此前 R-res 与 A 对错筛选的诊断题", "",
              "原生满分组中，新条件获满分记作完全修复 A 的损失。A 满分组中，新条件转为零分或部分分表示损坏。"
              "这些计数只描述已暴露的条件样本，两组分别保留分母。", "",
              "|组别|题数|新条件|满分|部分分|零分|", "|---|---:|---|---:|---:|---:|"]
    for name in STRICT:
        group = report["quality"][name]
        for arm, v in group["new_scores_on_strict_pairs"].items():
            lines.append(f'|{GROUP_NAMES[name]}|{group["questions"]}|{arm}|{v["full"]}|{v["partial"]}|{v["zero"]}|')
    lines += ["", "## 单独固定生成 16 token 的实测时延", "",
              "|范围|条件|均值 ms|P95 ms|首 token 均值 ms|视觉编码均值 ms|总时延相对 R-res|总时延相对 A|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for domain, arms in report["timing"].items():
        for arm, v in arms.items():
            wall = v["total"]
            lines.append(f'|{domain}|{arm}|{wall["mean_ms"]:.2f}|{wall["p95_ms"]:.2f}|'
                         f'{v["first_token"]["mean_ms"]:.2f}|{v["stage_ms"]["vision_encoder"]["mean_ms"]:.2f}|'
                         f'{wall["over_rres20"]["pct"]:+.2f}%|'
                         f'{wall["over_shallow_dense"]["pct"]:+.2f}%|')
    lines += [""]
    for domain, arms in report["timing"].items():
        lines.append(f'{domain} 补充条件相对本轮 +18% 整图缩放的端到端均值时延差为 '
                     f'{arms["supplement"]["over_uniform118_total_pct"]:+.2f}%。')
    lines += ["", "## 补充条件的第一层真实激活", "",
              "固定 1 token 的独立诊断在每张图内计算原生更新和密网格更新的 RMS、方向余弦。"
              "下表列这些逐图值的中位数，额外采集耗时单列于原始请求。", "",
              "|范围|图数|原生 RMS|密网格 RMS|实际补充 RMS|方向余弦|原生增幅系数|", "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, group in report["diagnostic"]["by_domain"].items():
        values = [group["per_image_statistics"][field]["median"] for field in FIELDS]
        cells = [f"{v:.5f}" if v is not None else "—" for v in values]
        lines.append(f'|{domain}|{group["images"]}|' + "|".join(cells) + "|")
    lines += ["", "所有区间均为按父图配对重采样的描述性 95% 区间。三个公开基准已有项目曝光。", ""]
    return "\n".join(lines)


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    if not output or Path(output).name != output or (run / output).exists():
        raise ValueError("A new local analysis directory is required")
    panel, plan = read(run / "panel.json"), read(run / "execution_plan.json")
    items, targets, refs = inputs(run, panel)
    qa, times, diagnostic, counts, attempts = read_generations(run, panel, plan, items, refs)
    rows = score_rows(panel, items, refs, targets, qa)
    rng = np.random.default_rng(SEED)
    quality = {k: group_quality(k, [rows[uid] for uid in panel["groups"][k]], rng)
               for k in (*RANDOM, "chart_color", *STRICT)}
    timing = {}
    for domain in DOMAINS:
        ids = [uid for uid in panel["timing"] if items[uid]["dataset"] == domain]
        if len(ids) != 12:
            raise ValueError(f"Expected 12 independent timing parents for {domain}")
        timing[domain] = summarize_timing(ids, plan["timing_arms"], times, plan["timing_repeats"], items, rng)
        scale_cost = timing[domain][SCALE]["total"]["mean_ms"]
        sup_cost = timing[domain]["supplement"]["total"]["mean_ms"]
        timing[domain]["supplement"]["over_uniform118_total_pct"] = 100 * (sup_cost / scale_cost - 1)
    report = {"counts": counts, "attempts": attempts, "freeze_sha256": sha(run / "freeze.json"),
              "bootstrap_draws": DRAWS, "bootstrap_seed": SEED, "quality": quality, "timing": timing,
              "diagnostic": {"by_domain": summarize_diagnostics(diagnostic, items), "by_question": diagnostic}}
    with TemporaryDirectory(prefix=".analysis-", dir=run) as scratch:
        stage = Path(scratch) / output
        stage.mkdir()
        save(stage / "report.json", report)
        (stage / "report.md").write_text(render(report), encoding="utf-8")
        with (stage / "scores.jsonl").open("x", encoding="utf-8") as handle:
            for uid in panel["main"]:
                handle.write(json.dumps(rows[uid], ensure_ascii=False, allow_nan=False) + "\n")
        stage.rename(run / output)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", default="analysis")
    args = parser.parse_args()
    analyze(args.run, args.output)
