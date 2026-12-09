#!/usr/bin/env python3
"""Write results/canonical_tables/qwen3_three_domain_anchor.{json,csv}.

Reads Qwen_vl/outputs/qwen3_three_domain_anchor/run_20261209/analysis/report.json
(read-only, produced by scripts/qwen3_three_domain_anchor/report.py) and freezes
it into the canonical record schema (N, point estimate, 95% interval, provenance).
Intervals come from the parent-bootstrap already present in report.json.

Run from the repository root:  python3 tools/aggregate_qwen3_anchor.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from build_canonical_tables import TABLES, record, write_table  # noqa: E402

RUN = ROOT / "Qwen_vl/outputs/qwen3_three_domain_anchor/run_20261209"
SRC = "qwen3_three_domain_anchor/run_20261209/analysis/report.json"


def main():
    if not (RUN / "analysis/report.json").exists():
        raise SystemExit("run scripts.qwen3_three_domain_anchor.report first")
    rep = json.loads((RUN / "analysis/report.json").read_text())
    table = "qwen3_three_domain_anchor"
    records = []

    for dataset, block in rep["quality"].items():
        for arm, a in block["arms"].items():
            records.append(record(
                table, f"q3.{arm}.{dataset}", "qwen3_three_domain_anchor", SRC, dataset,
                "arm_quality", "official_score", "percent", arm, a["n"], "questions",
                a["percent"], ci_status="not_published",
                ci_method="cross-backbone run; paired intervals live in the contrast rows",
                extra={"parents": a["parents"]},
            ))
        for name, c in block["contrasts"].items():
            left = name.split("_minus_")[0]
            records.append(record(
                table, f"q3.{name}.{dataset}", "qwen3_three_domain_anchor", SRC, dataset,
                "contrast", "score_delta", "percentage_points", name, c["n"], "questions",
                c["pp"], ci=c["ci95_pp"], ci_status="published",
                ci_method=f"parent percentile bootstrap, {rep['protocol'].get('bootstrap_draws', 10000)} "
                          "draws, seed 20261209 (protocol amendment 2026-12-09)",
                gains=c.get("gains"), harms=c.get("harms"),
                reference=name.split("_minus_")[1],
                notes="arms per prereg qwen3_three_domain_anchor_prereg_20261209.md",
            ))

    for dataset, block in rep["timing"].items():
        for arm, caps in block.items():
            for cap, s in caps.items():
                records.append(record(
                    table, f"q3.lat.{arm}.cap{cap}.{dataset}", "qwen3_three_domain_anchor", SRC,
                    dataset, "latency_arm", f"fixed{cap}_across_parent_median_mean",
                    "milliseconds", arm, s["items"], f"timing parents",
                    s["across_parent_medians_mean_ms"], ci_status="not_published",
                    ci_method="descriptive panel (8 parents/domain x 3 repeats, medians)",
                    extra={"ttft_mean_ms": s.get("ttft_mean_ms"),
                           "ratio_to_rres20": s.get("ratio_to_rres20")},
                ))

    for arm, k in rep["actual_k"].items():
        records.append(record(
            table, f"q3.tokens.{arm}", "qwen3_three_domain_anchor", SRC, "three-domain",
            "arm_quality", "actual_visual_tokens_mean", "tokens", arm, k["requests"],
            "requests", k["mean_kept"], ci_status="not_published",
            ci_method="descriptive; processor quantizes requested area (amendment 2026-12-09)",
            extra={"mean_encoded": k["mean_encoded"]},
            notes="kept = post-selection tokens (eadp20) or full grid (whole arms)",
        ))

    progress = rep["progress"]
    complete = progress["qa_rows"] >= progress["expected_qa"]
    write_table(table, records, {
        "title": "Qwen3-VL-8B three-domain anchors: native R-res / question-triggered +18% / "
                 "uniform +18% / EADP-facility pruning",
        "scope": "Cross-backbone replication of the Qwen2.5 anchor protocol on the same A40, "
                 "same frozen 8,265-question manifest, same official metrics, same trigger regex "
                 "(Qwen_vl/baselines/question_triggered_rres.py). Pruning arm is EADP facility "
                 "(alpha 0.5, beta 2.0) standing in for HAWK20, which has no validated Qwen3 "
                 "port; see prereg for the substitution register.",
        "status": "complete" if complete else f"partial ({progress['qa_rows']}/{progress['expected_qa']} QA rows)",
        "budget_note": rep.get("budget_note",
                               "requested areas are 0.2x native and 1.18x that; actual per-question "
                               "K is quantized by the Qwen3 32-px merge grid and reported in the "
                               "q3.tokens.* rows (amendment 2026-12-09)"),
        "protocol": rep["protocol"],
    })
    print(f"canonical table written: {TABLES / (table + '.json')} ({'complete' if complete else 'partial'})")


if __name__ == "__main__":
    main()
