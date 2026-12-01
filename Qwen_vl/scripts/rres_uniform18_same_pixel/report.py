"""Partition the observed +18% TextVQA change with measured low-RGB regrids."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_night_uniform.report import DRAWS, EPS, bootstrap
from scripts.rres_repair.common import read, save, sha
from .protocol import GATE_ARMS, NATURAL_CAP, TIMING_ARMS, TIMING_CAP, TIMING_REPEATS


TEXT = "TextVQA_VAL"
SEED = 20261124
HISTORY = ("A", "U106", "U112", "C")
EXAMPLE_IDS = ("TextVQA_VAL_34805", "TextVQA_VAL_34929")


def side(d):
    return "gain" if d > EPS else "loss" if d < -EPS else "flat"


def bucket(v):
    return "zero" if v <= EPS else "full" if v >= 1 - EPS else "partial"


def strict(row):
    a, c = (bucket(row["scores"][arm]) for arm in ("A", "C"))
    return (a, c) in (("zero", "full"), ("full", "zero"))


def read_history(run, panel):
    manifest = read(run / panel["items_manifest"])["items"]
    items = {r["id"]: r for r in manifest}
    labels = read(run / panel["targets"])["targets"]
    refs = read(run / panel["references"])
    if len(manifest) != 5000 or len(items) != 5000 or set(items) != set(refs) or set(items) != set(labels):
        raise ValueError("Expected the matching 5,000 official TextVQA rows")
    metrics = official_metrics()
    rows = {}
    groups = defaultdict(set)
    for uid, item in items.items():
        if item["dataset"] != TEXT or labels[uid]["dataset"] != TEXT:
            raise ValueError(f"Wrong task for {uid}")
        row = {"id": uid, "parent": item["parent"], "question": item["question"], "scores": {},
               "predictions": {}, "grids": {}, "visual_tokens": {}, "rgb": {}}
        for arm in HISTORY:
            ref = refs[uid][arm]
            pred = ref["text"]
            score = metrics.score(TEXT, pred, labels[uid])["raw_score"]
            if not math.isclose(score, ref["score"], rel_tol=0, abs_tol=EPS):
                raise ValueError(f"Historical score mismatch {uid}/{arm}")
            row["scores"][arm], row["predictions"][arm] = score, pred
        for arm in ("A", "C"):
            ref = refs[uid][arm]
            grid = item[arm + "_grid"]
            if ref["image_grid_thw"] != [grid] or ref["actual_keep_tokens"] != grid[1] * grid[2] // 4:
                raise ValueError(f"Historical geometry mismatch {uid}/{arm}")
            row["grids"][arm], row["visual_tokens"][arm] = grid, ref["actual_keep_tokens"]
            if ref.get("rgb_sha256"):
                row["rgb"][arm] = {"delivered_sha256": ref["rgb_sha256"]}
        row["stratum"] = side(row["scores"]["C"] - row["scores"]["A"])
        groups[row["stratum"]].add(uid)
        rows[uid] = row
    frozen = panel["groups"]
    flat = set(frozen["flat"])
    if (set(frozen["gain"]) != groups["gain"] or set(frozen["loss"]) != groups["loss"]
            or not flat <= groups["flat"] or len(flat) != 192 or len({items[i]["parent"] for i in flat}) != 192
            or set(panel["main"]) != groups["gain"] | groups["loss"] | flat
            or len(panel["main"]) != len(set(panel["main"]))
            or set(panel["nearest_ids"]) != {uid for uid in rows if strict(rows[uid])}):
        raise ValueError("The paired populations differ from the historical full roster")
    return items, labels, refs, rows, metrics


def read_requests(run, panel, items, refs, rows, metrics, labels):
    plan = read(run / "execution_plan.json")
    if tuple(plan["timing_arms"]) != TIMING_ARMS or plan["timing_repeats"] != TIMING_REPEATS:
        raise ValueError("Unexpected formal timing contract")
    expected = {
        "qa": {(u, "B", 0) for u in panel["main"]} | {(u, "N", 0) for u in panel["nearest_ids"]},
        "timing": {(u, a, rep) for u in panel["timing"] for a in TIMING_ARMS for rep in range(TIMING_REPEATS)},
        "gate": {(u, a, 0) for u in panel["gates"] for a in GATE_ARMS},
    }
    seen = defaultdict(set)
    times, gates, low_hashes = {}, defaultdict(dict), {}
    qa_flags = Counter()
    with closing(sqlite3.connect((run / "requests.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        counts = dict(db.execute("SELECT kind, COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status, COUNT(*) FROM attempts GROUP BY status"))
        if counts != plan["expected"] or db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Ledger incomplete or corrupt {counts}")
        sql = ("SELECT kind,id,arm,repeat,cap,parent,dataset,payload_json FROM records "
               "WHERE kind IN ('qa','gate','timing')")
        for kind, uid, arm, rep, cap, parent, dataset, payload in db.execute(sql):
            key = (uid, arm, rep)
            if key in seen[kind] or key not in expected[kind]:
                raise ValueError(f"Unexpected pair {kind}/{key}")
            seen[kind].add(key)
            rec = json.loads(payload)
            item, row = items[uid], rows[uid]
            ref_arm = "A" if arm == "A" else "C"
            ref, grid, view = refs[uid][ref_arm], row["grids"][ref_arm], rec["view"]
            expected_rgb = refs[uid]["expected_rgb_sha256"]
            if (dataset != TEXT or parent != item["parent"] or rec["status"] != "complete"
                    or not rec["runtime_integrity"] or not all(rec["runtime_integrity"].values())
                    or rec["input_ids_sha256"] != ref["input_ids_sha256"] or rec["rendered_prompt"] != ref["rendered_prompt"]
                    or rec["image_grid_thw"] != [grid] or rec["actual_keep_tokens"] != ref["actual_keep_tokens"]
                    or view["delivered_size"] != [grid[2] * 14, grid[1] * 14]
                    or not re.fullmatch("[0-9a-f]{64}", view["delivered_rgb_sha256"])
                    or view["delivered_rgb_sha256"] != expected_rgb[arm]
                    or not 0 < rec["generated_tokens"] <= cap or rec["generated_tokens"] != len(rec["output_token_ids"])):
                raise ValueError(f"Native interface or grid mismatch {kind}/{key}")
            if arm in ("A", "B", "N"):
                low = view["low_rgb_sha256"]
                if (low != expected_rgb["A"] or low_hashes.setdefault(uid, low) != low
                        or (arm == "A" and view["delivered_rgb_sha256"] != low)):
                    raise ValueError(f"Low-RGB lineage mismatch {uid}/{arm}")
            if kind == "timing":
                wall, first = rec["elapsed_ms"], 1000 * rec["first_token_seconds"]
                vision = rec["stage_milliseconds"]["vision_encoder"]
                if (not rec["force_length"] or rec["generated_tokens"] != TIMING_CAP or cap != TIMING_CAP
                        or rec["resource"]["resource_competed"] or not math.isfinite(wall)
                        or not 0 < first <= wall or not math.isfinite(vision) or vision <= 0):
                    raise ValueError(f"Unqualified formal timing {key}")
                times[key] = (wall, first, vision)
            elif kind == "gate":
                gates[uid][arm] = rec
            else:
                if rec["force_length"] or cap != NATURAL_CAP:
                    raise ValueError(f"Unexpected natural generation {key}")
                row["predictions"][arm] = rec["text"]
                row["scores"][arm] = metrics.score(TEXT, rec["text"], labels[uid])["raw_score"]
                row["rgb"][arm] = {"low_sha256": low_hashes[uid], "delivered_sha256": view["delivered_rgb_sha256"]}
                qa_flags["blank"] += not rec["text"].strip()
                qa_flags["truncated"] += rec["truncated"]
                qa_flags["observed_competition"] += rec["resource"]["resource_competed"]
    if seen != expected:
        raise ValueError("Missing expected answers, gates or timing pairs")
    saved = read(run / "gpu_gates.json")
    if {r["id"] for r in saved} != set(gates) or any(not all(r["checks"].values()) for r in saved):
        raise ValueError("Saved GPU gate failed or missing")
    for uid, gate in gates.items():
        for arm in ("A", "C"):
            if any(gate[arm][k] != refs[uid][arm][k] for k in ("text", "output_token_ids")):
                raise ValueError(f"Historical replay mismatch {uid}/{arm}")
        b = gate["B"]["runtime"]
        if (b["prefill"]["position_ids"] is None or not all(gate[a]["first_logits_finite"] for a in GATE_ARMS)
                or any(gate[a]["runtime"][k] != b[k] for k in ("prefill", "rope_deltas") for a in ("C", "N"))):
            raise ValueError(f"Position or logits gate mismatch {uid}")
    return counts, attempts, times, dict(qa_flags), saved


def paired(rows, pairs, rng):
    parents = [r["parent"] for r in rows]
    deltas = np.array([[r["scores"][x] - r["scores"][y] for x, y in pairs] for r in rows])
    bounds = 100 * np.quantile(bootstrap(deltas, parents, rng), [.025, .975], axis=0)
    return {f"{a}-{b}": {"pp": float(100 * deltas[:, j].mean()), "ci_pp": bounds[:, j].tolist(),
                         "gains": int((deltas[:, j] > EPS).sum()), "harms": int((deltas[:, j] < -EPS).sum())}
            for j, (a, b) in enumerate(pairs)}


def lexical(rows):
    counts = Counter()
    for row in rows:
        scores = [row["scores"][a] for a in HISTORY]
        raw = [row["predictions"][a] for a in HISTORY]
        texts = [" ".join(t.casefold().split()) for t in raw]
        delta = np.diff(scores)
        counts["questions"] += 1
        counts["answer_changed_verbatim"] += raw[0] != raw[-1]
        counts["answer_changed_casefold_whitespace"] += texts[0] != texts[-1]
        counts["C_answer_already_at_U106_or_U112"] += texts[-1] in texts[1:3]
        counts["intermediate_scores_both_at_A"] += all(abs(v - scores[0]) <= EPS for v in scores[1:3])
        counts["score_ladder_changes_both_directions"] += bool((delta > EPS).any() and (delta < -EPS).any())
        counts["numeric_to_numeric_changed_answer"] += bool(
            texts[0] != texts[-1] and all(re.fullmatch(r"[0-9]+(?:[.,][0-9]+)?", texts[i]) for i in (0, 3)))
    return dict(counts)


def grid_summary(rows):
    patterns = defaultdict(list)
    for row in rows:
        ag, cg = row["grids"]["A"], row["grids"]["C"]
        dirs = tuple("+" if c > a else "-" if c < a else "=" for a, c in zip(ag[1:], cg[1:]))
        patterns[f"h{dirs[0]} w{dirs[1]}"].append(row)
    result = {}
    for key, values in patterns.items():
        outputs = [r["scores"]["C"] - r["scores"]["A"] for r in values]
        result[key] = {"questions": len(values), "mean_actual_k_A": float(np.mean([r["visual_tokens"]["A"] for r in values])),
                       "mean_actual_k_C": float(np.mean([r["visual_tokens"]["C"] for r in values])),
                       "C_minus_A_pp": float(100 * np.mean(outputs)), **Counter(map(side, outputs))}
    return result


def partition(rows, n, rng):
    """Each term is signed, on the same questions, divided by the specified denominator."""
    pairs = (("B", "A"), ("C", "B"), ("C", "A"))
    p = paired(rows, pairs, rng)
    terms = {}
    for a, b in pairs:
        delta = sum(r["scores"][a] - r["scores"][b] for r in rows)
        terms[f"{a}-{b}"] = {"sum_score_units": delta, "observed_contribution_pp_to_5000": 100 * delta / n}
    if not math.isclose(terms["C-A"]["sum_score_units"],
                        terms["B-A"]["sum_score_units"] + terms["C-B"]["sum_score_units"], abs_tol=1e-7):
        raise ArithmeticError("Signed decomposition does not close")
    return {"questions": len(rows), "parents": len({r["parent"] for r in rows}), "paired": p, "signed": terms}


def strict_counts(rows, rng):
    cells = {b: {n: 0 for n in ("zero", "partial", "full")} for b in ("zero", "partial", "full")}
    for row in rows:
        cells[bucket(row["scores"]["B"])][bucket(row["scores"]["N"])] += 1
    buckets = {arm: {k: sum(bucket(r["scores"][arm]) == k for r in rows) for k in cells} for arm in ("B", "N")}
    both = cells["full"]["full"]
    b_only, n_only = buckets["B"]["full"] - both, buckets["N"]["full"] - both
    joint = {"both": both, "B_only": b_only, "N_only": n_only, "neither": len(rows) - both - b_only - n_only}
    return {"questions": len(rows), "parents": len({r["parent"] for r in rows}), "counts": buckets,
            "joint_full": joint, "at_least_one_full": both + b_only + n_only,
            "bicubic_by_nearest": cells, "paired": paired(rows, (("N", "B"),), rng)}


def timing_summary(panel, times, items, rng):
    ids = panel["timing"]
    parents = [items[uid]["parent"] for uid in ids]
    if len(set(parents)) != 12 or len(ids) != 12:
        raise ValueError("Expected twelve independent timing parents")
    values = np.array([[[times[u, a, rep] for a in TIMING_ARMS] for rep in range(TIMING_REPEATS)] for u in ids])
    draws = bootstrap(values.mean(axis=1).reshape(len(ids), -1), parents, rng).reshape(-1, 3, 3)
    costs = {}
    for j, arm in enumerate(TIMING_ARMS):
        stats = {}
        for k, stage in enumerate(("total", "first_token", "vision_cuda")):
            x = values[:, :, j, k]
            stats[stage] = {"mean_ms": float(x.mean()), "p95_ms": float(np.quantile(x, .95)),
                            "over_A_pct": float(100 * (x.mean() / values[:, :, 0, k].mean() - 1)),
                            "over_A_ci_pct": (100 * np.quantile(draws[:, j, k] / draws[:, 0, k] - 1, [.025, .975])).tolist()}
        costs[arm] = stats
    return costs


def render(report):
    f = report["full"]
    h = f["paired"]["C-A"]
    lines = ["# +18% 输入面积的 TextVQA 同像素回放", "",
             f'完整 5,000 题原生 R-res（A）与直接 +18%（C）为 {f["scores_pct"]["A"]:.3f}% 和 '
             f'{f["scores_pct"]["C"]:.3f}%。C−A {h["pp"]:+.3f}pp，{h["gains"]} 题提分、{h["harms"]} 题掉分。'
             f'正向总分折合 +{f["gross_positive_pp"]:.3f}pp，负向总分折合 −{f["gross_negative_pp"]:.3f}pp。', "",
             "B 把 A 的实际低清 RGB 双三次放大到 C 的实际网格。C−B 同时包含原像素来源及其重采样路径的差别。"
             "下表每一行的两项相加等于该组 C−A，分母均为全量 5,000 题。", "",
             "|实测组|题数|B−A 对全量分数贡献 pp|C−B 对全量分数贡献 pp|C−A pp|",
             "|---|---:|---:|---:|---:|"]
    for k in ("gain", "loss", "all_changed", "flat_sample"):
        v = report["partition"][k]
        cells = [f'{v["signed"][term]["observed_contribution_pp_to_5000"]:+.3f}' for term in ("B-A", "C-B", "C-A")]
        lines.append(f'|{k}|{v["questions"]}|' + "|".join(cells) + "|")
    lines += ["", "所有 C−A 变分题均测量了 B。分数持平组的两项贡献相互抵消，表中只列已抽取的 192 个父图。"
              "未测持平题仍可能出现 B 的提分或掉分，整套 5,000 题的 B 平均分尚未知。", "",
              "|严格旧分层|题数|插值|零分|部分分|满分|", "|---|---:|---|---:|---:|---:|"]
    for group, label in (("gain", "A 零分、C 满分"), ("loss", "A 满分、C 零分")):
        result = report["strict"][group]
        for arm, counts in result["counts"].items():
            lines.append(f'|{label}|{result["questions"]}|{arm}|{counts["zero"]}|{counts["partial"]}|{counts["full"]}|')
    lines += ["", "|严格旧分层|两种都满分|仅 B 满分|仅 N 满分|两者都低于满分|",
              "|---|---:|---:|---:|---:|---:|"]
    for group, label in (("gain", "A 零分、C 满分"), ("loss", "A 满分、C 零分")):
        j = report["strict"][group]["joint_full"]
        lines.append(f'|{label}|{j["both"]}|{j["B_only"]}|{j["N_only"]}|{j["neither"]}|')
    flat = report["partition"]["flat_sample"]["paired"]["B-A"]
    lines += ["", f'192 道 A/C 持平对照上，B 相对 A 有 {flat["gains"]} 道提分、{flat["harms"]} 道掉分，'
              f'样本内净差 {flat["pp"]:+.2f}pp。']
    lines += ["", "严格分层按旧结果挑选。B 或 N 恢复满分说明该路径可从低清输入得到满分答案。"
              "B 与 C 的答案差异还需要查验目标字段与采样过程。", "",
              "|旧分层|题数|大小写/空白归一后答案改变|C 答案先前在 +6% 或 +12% 出现|+6% 与 +12% 分数均等于 A|",
              "|---|---:|---:|---:|---:|"]
    for group, v in f["lexical_by_stratum"].items():
        lines.append(f'|{group}|{v["questions"]}|{v["answer_changed_casefold_whitespace"]}|'
                     f'{v["C_answer_already_at_U106_or_U112"]}|{v["intermediate_scores_both_at_A"]}|')
    lines += ["", "|实测网格转移（高、宽）|题数|A 平均视觉 K|C 平均视觉 K|C−A pp|",
              "|---|---:|---:|---:|---:|"]
    for key, v in f["grid_groups"].items():
        lines.append(f'|{key}|{v["questions"]}|{v["mean_actual_k_A"]:.1f}|{v["mean_actual_k_C"]:.1f}|{v["C_minus_A_pp"]:+.3f}|')
    lines += ["", "## 两个预先选定的字段实例", ""]
    for ex in report["examples"]:
        p = ex["predictions"]
        lines += [f'- {ex["id"]}。{ex["visual_note"]} 按 A、+6%、+12%、C 的回答依次为 '
                  f'“{p["A"]}”“{p["U106"]}”“{p["U112"]}”“{p["C"]}”。同像素双三次 B 为“{p["B"]}”，'
                  f'最近邻 N 为“{p["N"]}”。']
    lines += ["", "## 每图固定生成 16 token 的单独计时", "",
              "|条件|均值 ms|P95 ms|首 token 均值 ms|视觉编码均值 ms|", "|---|---:|---:|---:|---:|"]
    for arm, v in report["timing"].items():
        lines.append(f'|{arm}|{v["total"]["mean_ms"]:.2f}|{v["total"]["p95_ms"]:.2f}|'
                     f'{v["first_token"]["mean_ms"]:.2f}|{v["vision_cuda"]["mean_ms"]:.2f}|')
    lines += ["", f'{len(report["gpu_gates"])} 个真实门禁父图通过低清 RGB 来源、输入位置以及 A/C 历史生成身份检查。'
              "逐题分数、答案、网格和实测 RGB 哈希保存在 scores.jsonl。置信区间按父图配对重采样，公开题已有项目曝光。", ""]
    return "\n".join(lines)


def analyze(run, output="analysis"):
    run = Path(run).resolve()
    if not output or Path(output).name != output or (run / output).exists():
        raise ValueError("A new local analysis directory is required")
    panel = read(run / "panel.json")
    items, labels, refs, rows, metrics = read_history(run, panel)
    counts, attempts, times, flags, gates = read_requests(run, panel, items, refs, rows, metrics, labels)
    rng = np.random.default_rng(SEED)
    pop = list(rows.values())
    n = len(pop)
    delta = np.array([r["scores"]["C"] - r["scores"]["A"] for r in pop])
    by = {group: [r for r in pop if r["stratum"] == group] for group in ("gain", "loss", "flat")}
    full = {"questions": n, "parents": len({r["parent"] for r in pop}),
            "scores_pct": {arm: float(100 * np.mean([r["scores"][arm] for r in pop])) for arm in HISTORY},
            "paired": paired(pop, (("C", "A"), ("C", "U106"), ("C", "U112")), rng),
            "gross_positive_pp": float(100 * np.maximum(delta, 0).mean()),
            "gross_negative_pp": float(100 * np.maximum(-delta, 0).mean()),
            "lexical": lexical(pop), "lexical_by_stratum": {k: lexical(v) for k, v in by.items()},
            "grid_groups": grid_summary(pop)}
    groups = {k: [rows[u] for u in panel["groups"][k]] for k in ("gain", "loss")}
    groups["all_changed"] = groups["gain"] + groups["loss"]
    groups["flat_sample"] = [rows[u] for u in panel["groups"]["flat"]]
    notes = ("原图右下方黑书封底部有“9,350 UPDATED PRICES”，四周另有多只钟表。",
             "原图书封侧转，按人脸与封面朝向读三枚大号白色数字为 999，反向字形与 666 相似。")
    examples = [rows[uid] | {"visual_note": note, "source_image": items[uid]["image_path"],
                             "answer_votes": labels[uid]["answers"]} for uid, note in zip(EXAMPLE_IDS, notes)]
    report = {"counts": counts, "attempts": attempts, "new_qa_flags": flags, "gpu_gates": gates,
              "freeze_sha256": sha(run / "freeze.json"), "bootstrap_seed": SEED, "bootstrap_draws": DRAWS,
              "full": full, "partition": {k: partition(v, n, rng) for k, v in groups.items()},
              "strict": {k: strict_counts([r for r in groups[k] if strict(r)], rng) for k in ("gain", "loss")},
              "timing": timing_summary(panel, times, items, rng), "examples": examples}
    with TemporaryDirectory(prefix=".analysis-", dir=run) as scratch:
        stage = Path(scratch) / output
        stage.mkdir()
        save(stage / "report.json", report)
        (stage / "report.md").write_text(render(report), encoding="utf-8")
        with (stage / "scores.jsonl").open("x", encoding="utf-8") as handle:
            for row in pop:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stage.rename(run / output)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", default="analysis")
    args = parser.parse_args()
    analyze(args.run, args.output)
