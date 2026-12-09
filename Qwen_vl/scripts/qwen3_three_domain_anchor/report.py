"""Score, bootstrap and summarise the Qwen3 anchor journal (CPU-only).

Run with the pinned metric interpreter (kit sources live in its site-packages):

    /media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python -m \
        scripts.qwen3_three_domain_anchor.report
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]
REPO = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scripts.qwen3_three_domain_anchor import common as C  # noqa: E402

KIT_PYTHON_HINT = "run with /media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python"


def parent_bootstrap(parent_pairs, draws, seed):
    """parent_pairs: [(parent, [(score_left, score_right), ...])]; delta of means."""
    parents = list(parent_pairs)
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        picks = [parents[rng.randrange(len(parents))] for _ in parents]
        left = right = count = 0.0
        for _, rows in picks:
            for a, b in rows:
                left += a
                right += b
                count += 1
        out.append(100.0 * (left - right) / count)
    out.sort()
    return out[int(0.025 * draws)], out[min(int(0.975 * draws), draws - 1)]


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(C.RUN))
    args = parser.parse_args(argv)
    run = Path(args.run)

    if sys.version_info[:2] != (3, 10):  # informational; kit env is 3.10
        print("note:", KIT_PYTHON_HINT, file=sys.stderr)
    sys.path.insert(0, str(HERE / "scripts"))
    from scripts.hawk_full.analyze_full import score_prediction

    panel = C.read_json(run / "panel.json")
    plan = C.read_json(run / "plan.json")
    targets = C.read_json(C.LEGACY_DATA / "targets_private.json")["targets"]
    journal = C.Journal(run / "requests.jsonl")
    rows = journal.rows()
    qa = [r for r in rows if r["kind"] == "qa"]
    timing = [r for r in rows if r["kind"] == "timing"]

    parent_of = {r["id"]: r["parent"] for r in qa}
    scores = defaultdict(dict)          # id -> arm -> raw score
    problems = {"empty": 0, "truncated": 0, "scored": 0, "unscored": 0}
    for r in qa:
        result = score_prediction(r["dataset"], r["text"], targets[r["id"]])
        scores[r["id"]][r["arm"]] = result["raw_score"]
        problems["scored"] += 1
        if r["truncated"]:
            problems["truncated"] += 1
        if not r["text"].strip():
            problems["empty"] += 1

    quality = {}
    for dataset in C.DATASETS:
        ids = [r["id"] for r in qa if r["dataset"] == dataset and r["arm"] == "rres20"]
        arms = {}
        for arm in panel["arms"]:
            vals = [scores[i][arm] for i in ids if arm in scores.get(i, {})]
            if not vals:
                continue
            entry = {"n": len(vals), "percent": 100.0 * sum(vals) / len(vals)}
            by_parent = defaultdict(list)
            for i in ids:
                if arm in scores.get(i, {}):
                    by_parent[parent_of[i]].append(scores[i][arm])
            entry["parents"] = len(by_parent)
            arms[arm] = entry
        contrasts = {}
        for left, right in (("question_uniform118", "rres20"), ("uniform118", "rres20"),
                            ("question_uniform118", "uniform118"), ("eadp20", "rres20"),
                            ("eadp20", "question_uniform118")):
            pairs = defaultdict(list)
            for i in ids:
                if left in scores.get(i, {}) and right in scores.get(i, {}):
                    pairs[parent_of[i]].append((scores[i][left], scores[i][right]))
            if not pairs:
                continue
            lo, hi = parent_bootstrap(sorted(pairs.items()), panel["bootstrap"]["draws"],
                                      panel["bootstrap"]["seed"])
            gains = sum(1 for i in ids if scores.get(i, {}).get(left, 0) > scores.get(i, {}).get(right, 0))
            harms = sum(1 for i in ids if scores.get(i, {}).get(left, 0) < scores.get(i, {}).get(right, 0))
            d = sum(scores[i][left] - scores[i][right] for i in ids) / len(ids) * 100.0
            contrasts[f"{left}_minus_{right}"] = {"pp": d, "ci95_pp": [lo, hi],
                                                  "gains": gains, "harms": harms, "n": len(ids)}
        quality[dataset] = {"arms": arms, "contrasts": contrasts}

    # Timing: median of repeats per item, then parent median, then mean over parents.
    timing_summary = {}
    for dataset in C.DATASETS:
        per_arm = defaultdict(list)
        grouped = defaultdict(list)
        for r in timing:
            if r["dataset"] != dataset or r.get("resource_competed"):
                continue
            grouped[(r["arm"], r["id"], r["cap"])].append(r)
        for (arm, uid, cap), group in grouped.items():
            med = statistics.median(x["total_wall_ms"] for x in group)
            ttft = statistics.median(x["timings_ms"].get("ttft_ms", float("nan")) for x in group)
            per_arm[(arm, cap)].append((med, ttft, uid))
        block = {}
        for (arm, cap), entries in per_arm.items():
            medians = sorted(m for m, _, _ in entries)
            ttfts = sorted(t for _, t, _ in entries if t == t)
            block.setdefault(arm, {})[str(cap)] = {
                "items": len(entries),
                "across_parent_medians_mean_ms": round(statistics.mean(medians), 2),
                "across_parent_medians_median_ms": round(statistics.median(medians), 2),
                "ttft_mean_ms": round(statistics.mean(ttfts), 2) if ttfts else None,
            }
        if "rres20" in block:
            for arm in block:
                for cap in block[arm]:
                    base = block["rres20"].get(cap, {}).get("across_parent_medians_mean_ms")
                    value = block[arm][cap]["across_parent_medians_mean_ms"]
                    block[arm][cap]["ratio_to_rres20"] = round(value / base, 4) if base else None
        timing_summary[dataset] = block

    # Actual-K statistics + trigger census.
    actual_k = {}
    for arm in panel["arms"]:
        ks = [r["n_vis_kept"] if arm == "eadp20" else r["n_vis_full"]
              for r in rows if r["arm"] == arm and r["kind"] in ("qa", "gate")]
        full = [r["n_vis_full"] for r in rows if r["arm"] == arm and r["kind"] in ("qa", "gate")]
        if ks:
            actual_k[arm] = {"mean_kept": round(statistics.mean(ks), 2),
                             "mean_encoded": round(statistics.mean(full), 2), "requests": len(ks)}
    actions = defaultdict(int)
    for r in rows:
        if r["arm"] == "question_uniform118" and r["kind"] == "qa":
            actions[r["action"]] += 1

    report = {
        "protocol": {"panel_sha": C.sha256_file(run / "panel.json"),
                     "amendment": str(C.REPO / "docs/qwen3_three_domain_anchor_amendment_20261209.md")},
        "progress": {"qa_rows": len(qa), "expected_qa": 8265 * len(panel["arms"]),
                     **problems},
        "quality": quality, "timing": timing_summary, "actual_k": actual_k,
        "question_arm_actions": dict(actions),
        "completeness": {dataset: {arm: quality[dataset]["arms"].get(arm, {}).get("n", 0)
                                   for arm in panel["arms"]} for dataset in C.DATASETS},
    }
    C.save_json(run / "analysis" / "report.json", report)

    lines = ["# Qwen3-VL-8B 三域锚点补测汇总(自动)", "",
             f"QA 进度 {len(qa)}/{report['progress']['expected_qa']};空答 {problems['empty']},"
             f"截断 {problems['truncated']}。", "",
             "| 臂 | " + " | ".join(C.DATASETS) + " |", "| --- | ---: | ---: | ---: |"]
    for arm in panel["arms"]:
        cells = []
        for dataset in C.DATASETS:
            a = quality.get(dataset, {}).get("arms", {}).get(arm)
            cells.append(f"{a['percent']:.3f} (n={a['n']})" if a else "—")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines.append("")
    for dataset in C.DATASETS:
        for name, c in quality.get(dataset, {}).get("contrasts", {}).items():
            lines.append(f"- {dataset} {name}: **{c['pp']:+.3f} pp** "
                         f"[{c['ci95_pp'][0]:+.3f}, {c['ci95_pp'][1]:+.3f}] "
                         f"(得 {c['gains']} / 失 {c['harms']}, n={c['n']})")
    (run / "analysis" / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("report written:", run / "analysis/report.md")


if __name__ == "__main__":
    main()
