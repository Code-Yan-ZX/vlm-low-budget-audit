#!/usr/bin/env python3
"""Aggregate the ScreenSpot-Pro phase sweep into a canonical table.

Reads the amendment-2 run (Qwen_vl/outputs/screenspot_phase/run_20261210/requests.jsonl, read-only)
and writes results/canonical_tables/screenspot_resolution_phase.{json,csv}
using the same record schema as the other canonical tables. Accuracy intervals:
percentile bootstrap resampling parent screenshots. Crossover: smallest budget
K where whole-image accuracy reaches the roi@K accuracy (within the paired CI)
and the smallest K where whole latency exceeds roi latency, both from measured
points only (no extrapolation).

Run from the repository root:  python3 tools/aggregate_screenspot_phase.py
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_canonical_tables import TABLES, record, write_table  # noqa: E402

RUN = ROOT / "Qwen_vl/outputs/screenspot_phase/run_20261210"   # amendment 2 run
SEED = 20261210
DRAWS = 10000


def bootstrap(values_by_parent, statistic, draws=DRAWS, seed=SEED):
    parents = list(values_by_parent)
    if len(parents) < 3:
        return None, None
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        picks = [parents[rng.randrange(len(parents))] for _ in parents]
        pooled = [v for p in picks for v in values_by_parent[p]]
        stats.append(statistic(pooled))
    stats.sort()
    return stats[int(0.025 * draws)], stats[min(int(0.975 * draws), draws - 1)]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=str(RUN))
    run = Path(parser.parse_args().run)
    if not (run / "requests.jsonl").exists():
        raise SystemExit(f"missing journal: {run}/requests.jsonl (worker not finished?)")
    src_rel = run.relative_to(ROOT).as_posix() + "/requests.jsonl"
    panel = json.loads((run / "panel.json").read_text())
    rows = [json.loads(l) for l in (run / "requests.jsonl").open(encoding="utf-8") if l.strip()]
    qa = [r for r in rows if r["kind"] == "qa" and not r.get("resource_competed")]
    table = "screenspot_resolution_phase"
    records = []

    by_arm = defaultdict(list)
    for r in qa:
        by_arm[r["arm"]].append(r)

    arms = [f"whole{k}" for k in panel["budgets_whole"]] + [f"roi{k}" for k in panel["budgets_roi"]]
    for arm in arms:
        arm_rows = by_arm.get(arm, [])
        if not arm_rows:
            continue
        hits = [1.0 if r["hit"] else 0.0 for r in arm_rows]
        by_parent = defaultdict(list)
        wall_by_parent = defaultdict(list)
        tokens_by_parent = defaultdict(list)
        for r in arm_rows:
            by_parent[r["parent"]].append(1.0 if r["hit"] else 0.0)
            wall_by_parent[r["parent"]].append(r["total_wall_ms"])
            tokens_by_parent[r["parent"]].append(r["total_actual_tokens"])
        acc_lo, acc_hi = bootstrap(by_parent, mean)
        lat_lo, lat_hi = bootstrap(wall_by_parent, mean)
        tok_lo, tok_hi = bootstrap(tokens_by_parent, mean)
        budget = arm[5:] if arm.startswith("whole") else arm[3:]
        records.append(record(
            table, f"{arm}.accuracy", "screenspot_phase", src_rel,
            f"ScreenSpot-Pro roster (n={len(arm_rows)}), budget {budget} tokens", "arm_quality",
            "bbox_hit_accuracy", "percent", arm, len(arm_rows), "tasks", 100.0 * mean(hits),
            ci=(acc_lo * 100, acc_hi * 100), ci_status="recomputed",
            ci_method=f"parent-screenshot percentile bootstrap, {DRAWS} draws, seed {SEED}",
            extra={"parse_failures": sum(r["parse_failed"] for r in arm_rows),
                   "truncated": sum(r["truncated"] for r in arm_rows)},
        ))
        records.append(record(
            table, f"{arm}.latency", "screenspot_phase", src_rel,
            f"ScreenSpot-Pro roster (n={len(arm_rows)}), budget {budget} tokens", "latency_arm",
            "end_to_end_mean", "milliseconds", arm, len(arm_rows), "tasks", mean(
                [r["total_wall_ms"] for r in arm_rows]),
            ci=(lat_lo, lat_hi), ci_status="recomputed",
            ci_method=f"parent-screenshot percentile bootstrap, {DRAWS} draws, seed {SEED}",
            extra={"p95_ms": statistics.quantiles([r["total_wall_ms"] for r in arm_rows], n=100)[94]
                   if len(arm_rows) >= 20 else None,
                   "mean_actual_tokens": mean([r["total_actual_tokens"] for r in arm_rows]),
                   "tokens_ci": [tok_lo, tok_hi]},
            notes="wall clock includes image open, resize, processor, visual encoding, prefill "
                  "and generation; stock model.generate path, greedy, cap 64 tokens",
        ))
        records.append(record(
            table, f"{arm}.tokens", "screenspot_phase", src_rel,
            f"ScreenSpot-Pro roster (n={len(arm_rows)}), budget {budget} tokens", "arm_quality",
            "actual_visual_tokens", "tokens", arm, len(arm_rows), "tasks",
            mean([r["total_actual_tokens"] for r in arm_rows]),
            ci=(tok_lo, tok_hi), ci_status="recomputed", ci_method="same parent bootstrap",
        ))

    # Paired roi-vs-whole contrasts + measured crossover census.
    crossover = {"accuracy_crossing": None, "latency_crossing": None}
    for k in panel["budgets_roi"]:
        w = {r["id"]: r for r in by_arm.get(f"whole{k}", [])}
        c = {r["id"]: r for r in by_arm.get(f"roi{k}", [])}
        shared = set(w) & set(c)
        if not shared:
            continue
        pairs = defaultdict(list)
        wall_pairs = defaultdict(list)
        for tid in shared:
            parent = w[tid]["parent"]
            pairs[parent].append((1.0 if c[tid]["hit"] else 0.0, 1.0 if w[tid]["hit"] else 0.0))
            wall_pairs[parent].append((c[tid]["total_wall_ms"], w[tid]["total_wall_ms"]))
        diff = statistics.mean(1.0 if r["hit"] else 0.0 for r in (c[t] for t in shared)) \
            - statistics.mean(1.0 if r["hit"] else 0.0 for r in (w[t] for t in shared))
        lo, hi = bootstrap({p: [a - b for a, b in v] for p, v in pairs.items()}, mean)
        wdiff = mean([r["total_wall_ms"] for r in (c[t] for t in shared)]) \
            - mean([r["total_wall_ms"] for r in (w[t] for t in shared)])
        wlo, whi = bootstrap({p: [a - b for a, b in v] for p, v in wall_pairs.items()}, mean)
        records.append(record(
            table, f"roi_minus_whole.{k}", "screenspot_phase",
            src_rel, f"paired at budget {k} tokens",
            "contrast", "accuracy_delta_roi_minus_whole", "percentage_points", f"roi{k}_minus_whole{k}",
            len(shared), "tasks", 100.0 * diff, ci=(100.0 * lo, 100.0 * hi), ci_status="recomputed",
            ci_method=f"paired parent-screenshot bootstrap, {DRAWS} draws, seed {SEED}",
            extra={"latency_delta_ms": round(wdiff, 2), "latency_delta_ci": [round(wlo, 2), round(whi, 2)]},
        ))
        if crossover["accuracy_crossing"] is None and lo >= 0:
            crossover["accuracy_crossing"] = k
        if crossover["latency_crossing"] is None and wlo > 0:
            crossover["latency_crossing"] = k
    records.append(record(
        table, "crossover", "screenspot_phase", src_rel,
        "measured Pareto crossing (no extrapolation)", "diagnostic_count", "crossover_budget",
        "tokens", "roi_minus_whole", len(panel["roster"]),
        "tasks", crossover["accuracy_crossing"],
        ci_status="not_published", ci_method="first budget K where paired 95% lower bound of "
                  "roi-whole accuracy reaches 0 (and where roi latency first exceeds whole latency)",
        extra=crossover, notes="accuracy_crossing null means ROI leads over the whole scanned range",
    ))

    write_table(table, records, {
        "title": "ScreenSpot-Pro 1K->4K resolution phase transition: whole-image vs known-ROI re-sharpening",
        "scope": "Qwen3-VL-8B-Instruct, single A40, stock multi-image path; 600-task frozen "
                 "roster; ROI boxes are author annotations (oracle localization, upper-bound tier).",
        "geometry_note": "Known-ROI crop = gold box expanded by 15% per side, symmetrically, so "
                         "the crop center coincides with the box center: a constant crop-center "
                         "click scores 100% by construction. ROI-arm accuracy is therefore the "
                         "readout-guided re-pointing rate within a pre-localized region "
                         "(oracle-tier ceiling), not an unbiased localization score; compare the "
                         "two arms only per-budget and as Pareto positions "
                         "(docs/screenspot_resolution_phase_amendment_20261210b.md).",
        "decision": "crossover census in the final record; curves are plotted by "
                    "scripts/plot_paper_figures.py figure 4.",
    })
    print(f"canonical table written: {TABLES / (table + '.json')}")


if __name__ == "__main__":
    main()
