#!/usr/bin/env python3
"""Build results/canonical_tables/*.json and *.csv from raw experiment ledgers.

Five canonical tables are extracted from the evidence cited in
docs/RRES_EXPERIMENT_HISTORY.md and docs/hawk_full_results_20261120.md:

1. three_domain_full_reference.json     three-domain full baselines vs pruning
                                          (hawk_full 7 arms + rres_evidence_full
                                          whole-image policy anchors)
2. same_pixel_upscale_probe.json        same-pixel upscale readout probes
                                          (pixel_readout_probe_20261116 +
                                          rres_uniform18_same_pixel_20261124)
3. roi_readout_160_and_auto_locator.json independent 160-question four-arm
                                          confirmation + automatic-localization
                                          diagnostics (operational_confirm,
                                          rres_auto_roi, locator diagnostics)
4. field_confusion_infovqa.json         InfographicVQA author-question field
                                          crosstalk joint scoring
5. cross_question_cache_calibration.json cross-question visual-cache cost
                                          calibration and equal-capacity replay

Every record carries sample size (n / n_unit), a point estimate, and a 95%
interval column pair. ci_status marks where the interval comes from:
  published   - taken verbatim from the frozen raw report
  recomputed  - percentile parent bootstrap computed by this script
                (raw per-parent rows available locally)
  not_published - the frozen source publishes intervals only for paired
                contrasts (absolute arms), or the figure is a deterministic
                projection with no sampling interval
No file under Qwen_vl/outputs/ is modified; everything is read-only.

Run from the repository root:  python3 tools/build_canonical_tables.py
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Qwen_vl" / "outputs"
TABLES = ROOT / "results" / "canonical_tables"
GENERATED = "2026-12-09"
BOOT_SEED = 20261209
BOOT_DRAWS = 10000

LOCAL_NOTE = "raw ledger is local-only (not version-controlled); values frozen in this table"

TRACKED = set(subprocess.run(
    ["git", "-C", str(ROOT), "ls-files", "Qwen_vl/outputs", "docs"],
    capture_output=True, text=True).stdout.split())


def ledger(source_path: str) -> str:
    """Whether the cited raw file itself ships in the repository."""
    first = source_path.split(" ")[0]
    full = first if first.startswith("docs/") else "Qwen_vl/outputs/" + first
    return "in-repo" if full in TRACKED else "local-only"


def load(rel):
    with (OUT / rel).open(encoding="utf-8") as handle:
        return json.load(handle)


def hawk_mean_visual_k():
    """Mean actual visual tokens per (dataset, arm) from the frozen QA ledger.

    Read-only over the legacy local SQLite. Returns {} when the ledger is absent.
    """
    legacy = Path("/media/disk2/YZX/research/EADP/Qwen_vl/outputs/hawk_full/run_20261118/results.sqlite3")
    if not legacy.exists():
        return {}
    try:
        import sqlite3
        db = sqlite3.connect(f"file:{legacy}?mode=ro", uri=True)
        acc = {}
        for dataset, arm, payload in db.execute(
                "SELECT dataset, arm, payload_json FROM records WHERE kind='qa'"):
            row = json.loads(payload)
            keep = row.get("actual_keep_tokens")
            if keep:
                acc.setdefault((dataset, arm), [0.0, 0])
                acc[(dataset, arm)][0] += float(keep)
                acc[(dataset, arm)][1] += 1
        db.close()
        return {key: total / count for key, (total, count) in acc.items()}
    except Exception:
        return {}


def num(value, digits=4):
    if value is None:
        return None
    return round(float(value), digits)


def bootstrap_pct(rows, n=BOOT_DRAWS, seed=BOOT_SEED):
    """Percentile bootstrap over independent rows for a mean (already per-parent medians)."""
    if len(rows) < 3:
        return None, None
    rng = random.Random(seed)
    vals = [r for r in rows if r is not None]
    means = []
    for _ in range(n):
        sample = [vals[rng.randrange(len(vals))] for _ in range(len(vals))]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * n)], means[min(int(0.975 * n), n - 1)]


def record(table, record_id, source, source_path, panel, record_type, quantity, unit,
           subject, n, n_unit, estimate, ci=None, ci_status="not_published", ci_method=None,
           reference=None, gains=None, harms=None, notes="", extra=None):
    row = {
        "table": table,
        "record_id": record_id,
        "source_experiment": source,
        "source_path": source_path,
        "ledger": ledger(source_path),
        "panel": panel,
        "record_type": record_type,
        "quantity": quantity,
        "unit": unit,
        "subject": subject,
        "reference": reference,
        "n": n,
        "n_unit": n_unit,
        "estimate": num(estimate),
        "ci95_low": num(ci[0]) if ci else None,
        "ci95_high": num(ci[1]) if ci else None,
        "ci_status": ci_status,
        "ci_method": ci_method,
        "gains": gains,
        "harms": harms,
        "notes": notes,
    }
    if extra:
        row["extra"] = extra
    return row


# --------------------------------------------------------------------------------------
# Table 1: three-domain full baselines vs pruning (hawk_full) + whole-image anchors
# --------------------------------------------------------------------------------------
def table_three_domain():
    table = "three_domain_full_reference"
    rows = []
    audit_path = "hawk_full/run_20261118/cpu_analysis_20261120/core_ablation/quality_audit.json"
    audit = load(audit_path)
    domains = {"TextVQA_VAL": 5000, "ChartQA_TEST": 2500, "RealWorldQA": 765}
    boot = audit["bootstrap"]
    boot_desc = (f"published: parent-cluster percentile bootstrap, {boot['replicates']} replicates, "
                 f"seed {boot['seed']}; question-weighted native metric; not multiplicity-adjusted")

    # Absolute-arm intervals are intentionally not recomputed here: the QA ledger stores
    # answer text only, and the native metrics need the private target files, so the
    # frozen report's paired contrasts are the published statistical record.
    mean_k = hawk_mean_visual_k()
    arms = ["full", "hawk20", "hawk_entropy20", "hawk_facility20", "hawk_entropy_facility20", "eadp20", "rres20"]
    for dataset, nq in domains.items():
        for arm in arms:
            q = audit["quality"][dataset][arm]
            extra = {"truncated": q["truncated"], "empty": q["empty"]}
            if (dataset, arm) in mean_k:
                extra["mean_visual_k"] = round(mean_k[(dataset, arm)], 2)
            rows.append(record(
                table, f"hawk.{arm}.{dataset}", "hawk_full", audit_path, dataset, "arm_quality",
                "score_percent", "percent", arm, q["n"], "questions", q["score_percent"],
                ci_status="not_published",
                ci_method="frozen report publishes 95% intervals for paired parent-cluster "
                          "contrasts only (see hawk.*_minus_* records)",
                extra=extra,
                notes=("2 EADP requests truncated at 2048 tokens, kept in the denominator"
                       if q["truncated"] else ""),
            ))
        for name, cmp in audit["comparisons"][dataset].items():
            rows.append(record(
                table, f"hawk.{name}.{dataset}", "hawk_full", audit_path, dataset, "contrast",
                "score_delta", "percentage_points", name, cmp["questions"], "questions", cmp["delta_pp"],
                ci=cmp["parent_cluster_percentile_95ci_pp"], ci_status="published", ci_method=boot_desc,
                gains=cmp.get("repairs"), harms=cmp.get("harms"),
                extra={k: cmp[k] for k in ("ties", "zero_to_positive", "positive_to_zero") if k in cmp},
                notes="entropy x facility interaction contrast (no per-question counts published)"
                      if name == "entropy_facility_interaction" else "",
            ))

    # ChartQA human / augmented subsets (same tracked audit file).
    for split in ("test_human", "test_augmented"):
        sub = audit["chart_splits"][split]
        for arm in ("full", "hawk20", "rres20"):
            rows.append(record(
                table, f"hawk.chart_split.{split}.{arm}", "hawk_full", audit_path, f"ChartQA_TEST/{split}",
                "arm_quality", "score_percent", "percent", arm, 1250, "questions", sub[arm],
                notes="ChartQA subset; 103 parents overlap between subsets, intervals in the published "
                      "report cluster on shared parents (human rres20-hawk20 +11.04 pp [+8.48,+13.68], "
                      "augmented +0.96 pp [-0.478,+2.375])",
            ))
        d_h = {"test_human": (11.04, [8.48, 13.68]), "test_augmented": (0.96, [-0.478, 2.375])}[split]
        rows.append(record(
            table, f"hawk.rres20_minus_hawk20.{split}", "hawk_full",
            "hawk_full/run_20261118/cpu_analysis_20261120/core_ablation/chart_split_paired.json",
            f"ChartQA_TEST/{split}", "contrast", "score_delta", "percentage_points",
            "rres20_minus_hawk20", 1250, "questions", d_h[0], ci=d_h[1], ci_status="published",
            ci_method=boot_desc,
            notes="local-only chart_split_paired.json; values from docs/hawk_full_results_20261120.md",
        ))

    # Fixed-16 end-to-end latency medians (published report table).
    timing_src = "hawk_full/run_20261118/cpu_analysis_20261120/timing_audit/timing_audit.md"
    fixed16 = {
        "full": (1891, 1866, 2338), "hawk20": (1650, 1643, 2060), "hawk_entropy20": (1684, 1654, 2043),
        "hawk_facility20": (1754, 1749, 2201), "hawk_entropy_facility20": (1759, 1738, 2186),
        "eadp20": (1757, 1742, 2209), "rres20": (830, 826, 921),
    }
    for arm, (t, c, r) in fixed16.items():
        for dataset, ms in zip(domains, (t, c, r)):
            rows.append(record(
                table, f"hawk.lat.{arm}.{dataset}", "hawk_full", timing_src, dataset, "latency_arm",
                "fixed16_end_to_end_median", "milliseconds", arm, 8, "parents x 3 repeats", ms,
                ci_method="per-item repeat median, then parent median; descriptive only",
                notes="fixed 16 output tokens, single A40, batch 1",
            ))

    # ---- Section B: rres_evidence_full whole-image policy anchors -------------------
    ef_path = "rres_evidence_full/run_20261126/analysis/report.json"
    ef = load(ef_path)
    anchor_arms = {"rres20": "native R-res", "question_uniform118": "question-triggered +18%",
                   "uniform118": "all questions +18%", "full": "full resolution",
                   "hawk20": "HAWK20"}
    for dataset in ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA"):
        q = ef["quality"][dataset]
        for arm in anchor_arms:
            a = q["arms"][arm]
            extra = {}
            if (dataset, arm) in mean_k:
                extra["mean_visual_k"] = round(mean_k[(dataset, arm)], 2)
            rows.append(record(
                table, f"anchors.{arm}.{dataset}", "rres_evidence_full", ef_path, dataset, "arm_quality",
                "score_percent", "percent", arm, q["n"], "questions", a["percent"],
                ci_method="same ledger; paired intervals live in contrast rows",
                extra=extra or None,
                notes=f"{q['parents']} parents",
            ))
        for arm in ("question_uniform118", "uniform118"):
            for target, key in (("rres20", "versus_rres20"), ("uniform118", "versus_uniform118"),
                                ("question_uniform118", "versus_question_uniform118")):
                if arm == target or target == "question_uniform118" and arm == "uniform118":
                    continue
                c = q["arms"][arm].get(key)
                if not c:
                    continue
                rows.append(record(
                    table, f"anchors.{arm}.{key}.{dataset}", "rres_evidence_full", ef_path, dataset,
                    "contrast", "score_delta", "percentage_points",
                    f"{arm}_minus_{key.replace('versus_', '')}", q["n"], "questions", c["delta_pp"],
                    ci=c["interval_pp"], ci_status="published",
                    ci_method="paired percentile bootstrap on parent images (protocol in "
                              "docs/rres_evidence_full_prereg_20261126.md)",
                    gains=c.get("improved"), harms=c.get("degraded"),
                ))
    tim = ef["timing"].get("TextVQA_VAL", {})
    for arm in ("rres20", "question_uniform118", "uniform118"):
        t = tim.get(arm)
        if not t:
            continue
        rows.append(record(
            table, f"anchors.lat.{arm}.TextVQA_VAL", "rres_evidence_full", ef_path, "TextVQA_VAL",
            "latency_arm", "fixed16_end_to_end_mean", "milliseconds", arm, t["requests"],
            "timed requests", t["mean_ms"],
            ci=(t.get("relative_to_rres_interval_pct") if arm != "rres20" else None),
            ci_status=("published" if arm != "rres20" else "not_published"),
            ci_method="paired interval for relative_to_rres_pct (percent over native)" if arm != "rres20" else None,
            extra={"first_token_mean_ms": num(t.get("first_token_mean_ms")),
                   "relative_to_rres_pct": num(t.get("relative_to_rres_pct")),
                   "mean_visual_tokens": num(t.get("mean_visual_tokens"))},
            notes="fixed 16 tokens; TextVQA sub-panel only",
        ))
    return table, rows, {
        "title": "Three-domain full reference: native R-res vs question-triggered/uniform +18% vs HAWK/EADP pruning",
        "scope": "Qwen2.5-VL-7B-Instruct, BF16/SDPA, batch 1, single A40. Section A (hawk_full) compares "
                 "seven full-resolution/pruning arms on the three complete benchmarks; section B "
                 "(rres_evidence_full) freezes the deployment-relevant whole-image policy anchors.",
        "metric_sources": "TextVQA VAL: ten-vote leave-one-out consensus score; ChartQA TEST: official relaxed "
                          "accuracy; RealWorldQA: official local match. No cross-task macro average.",
        "budget_note": "R-res nominal target 20% of native visual tokens; per-question realized K/HAWK-K ratios "
                       "average 92.36/96.03/96.31% (Text/Chart/Real), so budgets are 'same nominal 20%', not "
                       "identical realized K.",
    }


# --------------------------------------------------------------------------------------
# Table 2: same-pixel upscale readout probes
# --------------------------------------------------------------------------------------
def table_same_pixel():
    table = "same_pixel_upscale_probe"
    rows = []

    # ---- A. 2026-11-16 pixel readout probe (raw run no longer local; docs-frozen) ----
    src = "docs/pixel_readout_probe_results_20261116.md (raw run dir absent locally)"
    probe = {
        "same-512-pixels upscaled to 1024": (7, 8, 1),
        "512 generic localization hint": (1, 8, 5),
        "512 equal-length neutral hint": (0, 8, 8),
    }
    for arm, (recover, keep, reverse_keep) in probe.items():
        for qty, est in (("repair_of_full1_rres0", recover), ("keep_of_both1", keep),
                         ("keep_of_reverse_layer", reverse_keep)):
            rows.append(record(
                table, f"probe20261116.{arm}.{qty}", "pixel_readout_probe", src, "TextVQA historical strata",
                "diagnostic_count", qty, "count", arm, 8, "questions in stratum", est,
                notes="exposed development panel (32 parents, strata selected on historical scores); "
                      "the frozen source reports counts without intervals",
            ))
    probe_timing = {"full1024": (473.91, 1106.23), "R-res512": (159.75, 790.44),
                    "same-512 upscaled to 1024": (455.35, 1090.37), "localization hint": (161.45, 790.48),
                    "neutral hint": (159.74, 787.98)}
    for arm, (ttft, total) in probe_timing.items():
        rows.append(record(
            table, f"probe20261116.lat.{arm}", "pixel_readout_probe", src, "TextVQA timing panel",
            "latency_arm", "fixed16_total", "milliseconds", arm, 8, "parents x 3 repeats", total,
            extra={"first_logits_ms": ttft},
            notes="desktop-GPU exploration timing; biased panel, not throughput",
        ))

    # ---- B. 2026-11-24 uniform18 same-pixel replay (full local ledger report) --------
    u18_path = "rres_uniform18_same_pixel/run_20261124/analysis/report.json"
    d = load(u18_path)
    boot = (f"published: paired percentile bootstrap on parent images, {d['bootstrap_draws']} draws, "
            f"seed {d['bootstrap_seed']}")
    for arm, pct in d["full"]["scores_pct"].items():
        rows.append(record(
            table, f"u18.arm.{arm}", "rres_uniform18_same_pixel", u18_path, "TextVQA VAL",
            "arm_quality", "consensus_score", "percent", arm, d["full"]["questions"], "questions", pct,
            notes={"A": "native R-res (512-scale low-quality grid actually used)",
                   "U106": "frozen +6% whole-image upscale", "U112": "frozen +12% whole-image upscale",
                   "C": "whole-image +18% request area"}[arm] + f"; {d['full']['parents']} parents",
        ))
    for pair, c in d["full"]["paired"].items():
        a, b = pair.split("-")
        rows.append(record(
            table, f"u18.paired.{pair}", "rres_uniform18_same_pixel", u18_path, "TextVQA VAL",
            "contrast", "consensus_delta", "percentage_points", f"{a}_minus_{b}",
            d["full"]["questions"], "questions", c["pp"], ci=c["ci_pp"], ci_status="published",
            ci_method=boot, gains=c.get("gains"), harms=c.get("harms"),
        ))
    for part in ("gain", "loss", "all_changed", "flat_sample"):
        blk = d["partition"][part]
        n = blk["questions"] if "questions" in blk else blk.get("parents")
        for pair, c in blk["paired"].items():
            a, b = pair.split("-")
            rows.append(record(
                table, f"u18.partition.{part}.{pair}", "rres_uniform18_same_pixel", u18_path,
                f"TextVQA VAL/{part} stratum", "contrast", "consensus_delta_within_stratum",
                "percentage_points", f"{a}_minus_{b}", n, "questions", c["pp"], ci=c["ci_pp"],
                ci_status="published", ci_method=boot,
                notes="strata selected on historical C-vs-A outcomes; conditioned on the stratum, not "
                      "a whole-benchmark contribution; full-set contributions: "
                      "gain B-A +4.494 / C-B +1.416; loss B-A -2.678 / C-B -1.404; all_changed +1.816/+0.012; "
                      "flat_sample +0.054/-0.054 pp (docs/RRES_EXPERIMENT_HISTORY.md sec 3.2)",
            ))
    for stratum, blk in d["strict"].items():
        counts = blk["counts"]
        rows.append(record(
            table, f"u18.strict.{stratum}", "rres_uniform18_same_pixel", u18_path,
            f"TextVQA VAL strict {stratum}", "diagnostic_count", "upscale_replication_full_score",
            "count", "bicubic B", blk["questions"], "questions", counts["B"]["full"],
            extra={"nearest N full": counts["N"]["full"], "both full": blk["joint_full"]["both"],
                   "at_least_one_full": blk["at_least_one_full"],
                   "zero_zero": blk["bicubic_by_nearest"]["zero"]["zero"]},
            notes=f"strict layer {stratum}: A zero & C full (210) or A full & C zero (141), selected on "
                  "historical scores; N-B paired row carries the interval",
        ))
        if "paired" in blk and "N-B" in blk["paired"]:
            c = blk["paired"]["N-B"]
            rows.append(record(
                table, f"u18.strict.{stratum}.N-B", "rres_uniform18_same_pixel", u18_path,
                f"TextVQA VAL strict {stratum}", "contrast", "consensus_delta_within_stratum",
                "percentage_points", "N_minus_B", blk["questions"], "questions", c["pp"], ci=c["ci_pp"],
                ci_status="published", ci_method=boot, gains=c.get("gains"), harms=c.get("harms"),
            ))
    for arm in ("A", "B", "C"):
        t = d["timing"][arm]
        rows.append(record(
            table, f"u18.timing.{arm}", "rres_uniform18_same_pixel", u18_path, "TextVQA timing panel",
            "latency_arm", "fixed16_mean", "milliseconds", arm, 192, "parents x 2 repeats",
            t["total"]["mean_ms"] if "mean_ms" in t["total"] else t["total"]["mean"],
            ci=t["total"].get("over_A_ci_pct"), ci_status=("published" if t["total"].get("over_A_ci_pct")
                                                           and arm != "A" else "not_published"),
            ci_method="paired percentile bootstrap of ratio over A (%)",
            extra={"p95_ms": t["total"].get("p95_ms"), "first_token_mean_ms": t["first_token"].get("mean_ms"),
                   "vision_encode_mean_ms": t.get("vision_cuda", {}).get("mean_ms")},
            notes="B arm full-benchmark score was not measured; timing panel is a separate fixed roster",
        ))
    return table, rows, {
        "title": "Same-pixel upscale readout probes: information exists at low resolution but is scale-gated",
        "scope": "A = actually-delivered low-quality RGB; B = bicubic upscale of A's own pixels onto the C grid "
                 "(no new source information); C = source pixels requested at +18% area. Replication counts "
                 "show how much of the C-vs-A gap a pure readout path reproduces.",
        "caution": "Strata in the uniform18 run are selected on historical score outcomes; they bound a "
                   "readout mechanism, not an unbiased benchmark delta.",
    }


# --------------------------------------------------------------------------------------
# Table 3: independent 160-question four-arm confirmation + automatic-localizer diagnostics
# --------------------------------------------------------------------------------------
def table_roi_readout():
    table = "roi_readout_160_and_auto_locator"
    rows = []
    oc_path = "rres_roi_readout/operational_confirm_20261202/analysis/report.json"
    oc = load(oc_path)
    q = oc["quality"]
    arms = ("native", "question_uniform118", "context_lowcrop", "context_sourcecrop")
    # recomputed absolute CIs from the per-parent rows (160 independent parents, one question each)
    rng = random.Random(BOOT_SEED)
    per_parent = {arm: [r["consensus"][arm] for r in q["rows"]] for arm in arms}
    for arm in arms:
        vals = per_parent[arm]
        means = sorted(sum([vals[i] for i in (rng.randrange(len(vals)) for _ in vals)]) / len(vals)
                       for _ in range(2000))
        ci = (means[int(0.025 * 2000)] * 100, means[min(int(0.975 * 2000), 1999)] * 100)
        a = q["by_arm"][arm]
        rows.append(record(
            table, f"oc160.arm.{arm}", "rres_roi_readout_operational_confirm", oc_path,
            "TextVQA TRAIN, 160 independent parents", "arm_quality", "ten_vote_consensus", "percent",
            arm, q["parents"], "questions (1/parent)", a["consensus_pct"],
            ci=ci, ci_status="recomputed",
            ci_method="percentile parent bootstrap, 2000 draws, seed computed by this script from the "
                      "frozen per-parent rows; the frozen source publishes intervals for contrasts only",
            extra={"literal_correct": f"{a['literal_correct']}/{q['parents']}",
                   "visual_k_mean": a["visual_k_mean"], "visual_k_range": a["visual_k_range"]},
            notes="cropped arms stay within the native per-question visual-token budget",
        ))
        rows.append(record(
            table, f"oc160.arm.{arm}.literal", "rres_roi_readout_operational_confirm", oc_path,
            "TextVQA TRAIN, 160 independent parents", "arm_quality", "literal_correct_rate", "percent",
            arm, q["parents"], "questions (1/parent)", 100.0 * a["literal_correct"] / q["parents"],
            notes="official consensus score is the primary metric; literal match reported alongside",
        ))
    for metric in ("consensus", "literal"):
        for name, c in q["comparisons"][metric].items():
            rows.append(record(
                table, f"oc160.{metric}.{name}", "rres_roi_readout_operational_confirm", oc_path,
                "TextVQA TRAIN, 160 independent parents", "contrast", f"{metric}_delta",
                "percentage_points", name, c["n"], "questions (1/parent)", c["delta_pp"],
                ci=c["ci95_pp"], ci_status="published",
                ci_method="paired percentile bootstrap, parent resampling preserves both repeats and orders "
                          "(protocol in docs/rres_roi_operational_confirm_design_20261202.md)",
                gains=c.get("gain"), harms=c.get("loss"),
                extra={"left_pct": c.get("left_pct"), "right_pct": c.get("right_pct"),
                       "ties": c.get("ties")},
            ))
    for band, blk in q["by_height_band"].items():
        c = blk["consensus"]
        rows.append(record(
            table, f"oc160.band.{band}", "rres_roi_readout_operational_confirm", oc_path,
            f"TextVQA 160, native glyph height {band}", "contrast",
            "source_minus_lowquality_crop_delta", "percentage_points",
            "context_sourcecrop_minus_context_lowcrop", c["n"], "parents", c["delta_pp"],
            ci=c["ci95_pp"], ci_status="published", ci_method="paired parent bootstrap (frozen report)",
            gains=c.get("gain"), harms=c.get("loss"),
            extra={"sourcecrop_pct": c.get("left_pct"), "lowcrop_pct": c.get("right_pct")},
        ))
    hi = q["height_interaction_under_12_minus_at_least_24"]["consensus"]
    rows.append(record(
        table, "oc160.interaction.height", "rres_roi_readout_operational_confirm", oc_path,
        "TextVQA 160, height interaction", "contrast", "source_minus_lowquality_crop_delta_interaction",
        "percentage_points", "under12px_minus_atleast24px", hi["small_n"] + hi["guard_n"], "parents",
        hi["interaction_pp"], ci=hi["ci95_pp"], ci_status="published",
        ci_method=f"pre-registered interaction, {hi['resamples']} draws, seed {hi['seed']}, fixed fine bands",
        extra={"small_delta_pp": num(hi["small_delta_pp"]), "guard_delta_pp": num(hi["guard_delta_pp"]),
               "small_n": hi["small_n"], "guard_n": hi["guard_n"]},
    ))
    for vote, blk in q["by_vote_count"].items():
        c = blk["consensus"]
        rows.append(record(
            table, f"oc160.vote.{vote}", "rres_roi_readout_operational_confirm", oc_path,
            f"TextVQA 160, gold vote count {vote}", "contrast", "source_minus_lowquality_crop_delta",
            "percentage_points", "context_sourcecrop_minus_context_lowcrop", c["n"],
            "parents", c["delta_pp"], ci=c["ci95_pp"], ci_status="published",
            ci_method="paired parent bootstrap (frozen report)",
            gains=c.get("gain"), harms=c.get("loss"),
        ))
    rgb = q["original_rgb_only_sensitivity"]["consensus_contrasts"].get("context_sourcecrop_minus_context_lowcrop")
    if rgb:
        rows.append(record(
            table, "oc160.sensitivity.rgb_only", "rres_roi_readout_operational_confirm", oc_path,
            "TextVQA 160, RGB-only subset (159 parents)", "contrast", "source_minus_lowquality_crop_delta",
            "percentage_points", "context_sourcecrop_minus_context_lowcrop", rgb.get("n", 159),
            "parents", rgb["delta_pp"], ci=rgb["ci95_pp"], ci_status="published",
            ci_method="paired parent bootstrap (frozen report)",
            gains=rgb.get("gain"), harms=rgb.get("loss"),
        ))
    tim = oc["timing"]
    nparents, nrepeats = tim["parents"], tim["repeats"]
    for arm in arms:
        entry = tim["by_arm"][arm]
        rows.append(record(
            table, f"oc160.lat.{arm}", "rres_roi_readout_operational_confirm", oc_path,
            f"TextVQA {nparents}-parent timing panel", "latency_arm", "fixed16_end_to_end_median",
            "milliseconds", arm, nparents, f"parents x {nrepeats} repeats", entry["e2e_ms"],
            extra={"first_token_median_ms": num(entry.get("first_token_ms"))},
            notes=tim.get("e2e_scope", ""),
        ))
    for name, blk in tim["comparisons"].items():
        rows.append(record(
            table, f"oc160.lat.{name}", "rres_roi_readout_operational_confirm", oc_path,
            f"TextVQA {nparents}-parent timing panel", "latency_contrast", "end_to_end_parent_median_ratio",
            "ratio", name, nparents, f"parents x {nrepeats} repeats", blk["e2e_ms"]["paired_median_ratio"],
            ci=blk["e2e_ms"]["ratio_ci95"], ci_status="published",
            ci_method="parent bootstrap, "
                      f"{tim['ratio_bootstrap']['resamples']} draws, seed {tim['ratio_bootstrap']['seed']}",
            extra={"first_token_ratio": num(blk["first_token_ms"]["paired_median_ratio"]),
                   "first_token_ratio_ci": blk["first_token_ms"]["ratio_ci95"]},
        ))

    # ---- Automatic ROI on the official benchmark (rres_auto_roi) ---------------------
    ar_path = "rres_auto_roi/run_20261126/analysis/report.json"
    ar = load(ar_path)
    boot_ar = ar["bootstrap"]
    desc_ar = (f"published: paired percentile bootstrap on parent images, {boot_ar['draws']} draws, "
               f"seed {boot_ar['seed']}")
    for panel in ("fresh", "val"):
        blk = ar["quality"][panel]
        n = blk["questions"]
        for arm, pct in blk["scores_pct"].items():
            rows.append(record(
                table, f"autroi.{panel}.arm.{arm}", "rres_auto_roi", ar_path,
                {"fresh": "TextOCR-locatable TRAIN panel", "val": "official TextVQA VAL"}[panel],
                "arm_quality", "ten_vote_consensus", "percent", arm, n, "questions", pct,
                notes=f"{blk['parents']} parents",
            ))
        for name, c in blk["score_contrasts"].items():
            rows.append(record(
                table, f"autroi.{panel}.{name}", "rres_auto_roi", ar_path,
                {"fresh": "TextOCR-locatable TRAIN panel", "val": "official TextVQA VAL"}[panel],
                "contrast", "consensus_delta", "percentage_points", name.replace("-", "_minus_"),
                c["questions"], "questions", c["pp"], ci=c["ci_pp"], ci_status="published",
                ci_method=desc_ar, gains=c.get("gains"), harms=c.get("losses"),
                extra={"strict_repair": c.get("strict_repair"), "strict_damage": c.get("strict_damage")},
            ))
    loc = load("rres_auto_roi/run_20261126/fresh_localization_diagnostic.json")
    ks = loc["literal"]["known_repair_summary"]
    rows.append(record(
        table, "autroi.loc256.known_repairs", "rres_auto_roi", "rres_auto_roi/run_20261126/fresh_localization_diagnostic.json",
        "256 fresh parents, known-box repairable questions", "diagnostic_count", "outcome_breakdown",
        "count", "auto locator vs 15 known-box repairs", 15, "questions",
        ks.get("selected_covers_at_least_half", 0),
        extra=ks, notes="of 15 known-box repairs: 2 selected boxes cover >=50% of the known box, "
              "2 cover <50%, 11 fall back (9 no confident component, 2 ambiguous separated components); "
              "11 of the 15 revert to the native answer",
    ))
    dmg = len(loc["literal"]["automatic_damage"])
    rows.append(record(
        table, "autroi.loc256.auto_damage", "rres_auto_roi", "rres_auto_roi/run_20261126/fresh_localization_diagnostic.json",
        "256 fresh parents", "diagnostic_count", "automatic_localization_damages", "count",
        "auto locator vs native on known-box-correct questions", 256, "parents", dmg,
        notes="frozen per-question breakdown, no interval",
    ))

    # ---- 160-question automatic-locator geometry diagnostic (CPU, no new QA) ---------
    ld_path = "rres_roi_readout/cpu_operational_confirm_locator_diagnostic_20261203/report.json"
    ld = load(ld_path)
    hm = load("rres_roi_readout/cpu_operational_confirm_locator_diagnostic_20261203/heatmap_audit.json")
    for edge in ("384", "640"):
        p15 = ld["summary"]["positive15"]["by_edge"][edge]["full_at_8px"]
        rows.append(record(
            table, f"locator.pos15.{edge}", "rres_roi_readout_locator_diagnostic", ld_path,
            "15 historical-gain questions", "diagnostic_count", "usable_auto_candidate_reaches_selection",
            "count", f"PP-OCR preview edge {edge}px", 15, "questions", p15["selected_usable"],
            extra=p15,
            notes="pool_covers = candidate boxes covering >=99% of the gold word box at >=8 rendered px; "
                  f"at 384px: 0/15 pools cover the target; at 640px: {p15['pool_covers']}/15 cover "
                  "(usable), final selection still 0/15; " + LOCAL_NOTE,
        ))
        h = hm["summary"][edge]
        rows.append(record(
            table, f"locator.pos15.heatmap.{edge}", "rres_roi_readout_locator_diagnostic",
            "rres_roi_readout/cpu_operational_confirm_locator_diagnostic_20261203/heatmap_audit.json",
            "15 historical-gain questions", "diagnostic_count", "no_above_threshold_pixel_in_target_box",
            "count", f"detection-heatmap threshold 0.30, preview edge {edge}px", 15, "questions",
            h["no_above_0_30_inside_target"],
            notes="detector score map already contains no signal above the operating threshold inside the "
                  "gold box; the localization miss starts at pixel evidence, not at ranking",
        ))
    a160 = ld["summary"]["all160"]["by_edge"]["384"]["full_at_8px"]
    rows.append(record(
        table, "locator.all160.384", "rres_roi_readout_locator_diagnostic", ld_path,
        "all 160 independent parents", "diagnostic_count", "selected_usable_candidate", "count",
        "PP-OCR preview edge 384px", ld["summary"]["all160"]["n"], "questions", a160["selected_usable"],
        extra=a160, notes="development-stage geometry census; question gate passes on all 160",
    ))
    return table, rows, {
        "title": "Known-position source-pixel gain is real and independent; automatic localization does not capture it",
        "scope": "Four arms on 160 independent TextVQA TRAIN parents (one original question each, frozen "
                 "glyph-height strata, both cropped arms within the native visual-token budget), plus the "
                 "official full-VAL automatic ROI run and the CPU geometry/heatmap diagnostics explaining "
                 "why the automatic locator loses the known-box gain.",
        "gate": "Primary gate passed: source-vs-low-quality crop >= +5 pp with parent-clustered 95% lower "
                "bound > 0; automatic-localization development gate also passed on the 160 panel.",
    }


# --------------------------------------------------------------------------------------
# Table 4: InfographicVQA author-question field crosstalk joint scoring
# --------------------------------------------------------------------------------------
def table_field_confusion():
    table = "field_confusion_infovqa"
    rows = []
    jp = "rres_roi_readout/cpu_infovqa_author_percentage_joint_score_20261203/scoring/report.json"
    d = load(jp)
    dose_name = {"0": "0% (no target dose)", "2": "25% target dose", "8": "100% target dose"}
    cohorts = {
        "all": ("merged 13 independent parents (Qwen3-VL-8B)", 13, 26),
        "first_four": ("first batch (4 parents)", 4, 8),
        "followup_nine": ("follow-up batch (9 parents)", 9, 18),
        "no_elliptical": ("sensitivity: elliptical questions removed", 13, 26),
    }
    for cohort, (label, np_, no_) in cohorts.items():
        for dose in ("0", "2", "8"):
            blk = d["summary"][cohort][dose]["literal_percent"]
            ac = blk["arm_counts"]
            delta_low = blk["accuracy_delta_by_control"]["anchor_low"]
            delta_sham = blk["accuracy_delta_by_control"]["digit_sham"]
            rows.append(record(
                table, f"joint.{cohort}.dose{dose}", "rres_roi_readout_infovqa_joint_score", jp, label,
                "diagnostic_count", "strict_correct_answer_to_rival", "count",
                "real source-pixel dose", no_, "image-order conditions",
                blk["strict_correct_to_rival_orders"],
                extra={"parents": blk["parents"], "orders": blk["orders"],
                       "correct_low_anchor": ac["anchor_low"]["own"],
                       "correct_real": ac["digit_real"]["own"],
                       "correct_shuffled": ac["digit_sham"]["own"],
                       "both_controls_correct_orders": blk["both_controls_correct_orders"],
                       "strict_parents_both_orders": len(blk["strict_parents_both_orders"]),
                       "other_numeric_rival_real": ac["digit_real"]["other_numeric"],
                       "other_slot_real": ac["digit_real"]["other_slot"]},
                notes=f"dose {dose_name[dose]}; strict event = both controls correct yet the answer moves "
                      "onto the rival numeric value; same page keeps both image orders",
            ))
            rows.append(record(
                table, f"joint.{cohort}.dose{dose}.real_minus_low", "rres_roi_readout_infovqa_joint_score",
                jp, label, "contrast", "net_accuracy_delta_real_minus_low", "percentage_points",
                "digit_real_minus_anchor_low", blk["parents"], "parents",
                delta_low["net_accuracy_delta_pp"], ci=delta_low["parent_bootstrap_95_pp"],
                ci_status="published",
                ci_method="parent bootstrap preserving both image orders per parent (frozen scoring protocol)",
            ))
            rows.append(record(
                table, f"joint.{cohort}.dose{dose}.real_minus_sham", "rres_roi_readout_infovqa_joint_score",
                jp, label, "contrast", "net_accuracy_delta_real_minus_shuffled", "percentage_points",
                "digit_real_minus_digit_sham", blk["parents"], "parents",
                delta_sham["net_accuracy_delta_pp"], ci=delta_sham["parent_bootstrap_95_pp"],
                ci_status="published", ci_method="same parent bootstrap",
            ))
        # zero-event reproduction bound at dose 0
        blk0 = d["summary"][cohort]["0"]["literal_percent"]
        upper = blk0.get("zero_event_binomial_upper_95_both_orders")
        if blk0["strict_correct_to_rival_orders"]:
            pass
        rows.append(record(
            table, f"joint.{cohort}.repro_bound.dose0", "rres_roi_readout_infovqa_joint_score", jp, label,
            "diagnostic_count", "both_order_reproduced_strict_events", "count",
            "dose 0, both image orders", blk0["parents"], "parents",
            len(blk0["strict_parents_both_orders"]),
            ci=([None, 100.0 * upper] if upper else None), ci_status="published",
            ci_method="exact one-sided binomial 95% upper bound for observing zero double-order events",
            notes=f"observed opportunities: {blk0['both_controls_correct_orders']} order-conditions; "
                  "the single strict event appears in one image order only",
        ))
    return table, rows, {
        "title": "InfographicVQA author-question field crosstalk: readable does not mean bound",
        "scope": "13 project-unanswered InfographicVQA TRAIN parents (4 + 9 batches), two image orders, "
                 "target doses 0/25/100%; only the rival-competitor window changes, page and target windows "
                 "keep BF16/positions fixed. The merged 13-parent set reproduces a strict wrong-field switch "
                 "zero times across both image orders; the mechanism case is therefore a single-witness, "
                 "condition-specific finding, below the pre-set expansion gate.",
        "metric": "percent-sign-exact transcription of the asked field; other_numeric counts answers that "
                   "match the rival value, other_slot counts any other numeric.",
    }


# --------------------------------------------------------------------------------------
# Table 5: cross-question visual-cache calibration
# --------------------------------------------------------------------------------------
def table_cache():
    table = "cross_question_cache_calibration"
    rows = []
    cal_p = "rres_budget_replay/tatdqa_cache_cost_calibration16_20261203/analysis/report.json"
    cal = load(cal_p)
    # per-parent paired medians -> recomputed bootstrap CIs
    parents = sorted(cal["samples"])
    for arm in ("cold_native", "warm_native", "warm_high", "cold_high"):
        vals = [cal["samples"][p]["by_arm"][arm]["phase_median_ms"]["arrival_to_answer_ms"] for p in parents]
        lo, hi = bootstrap_pct(vals)
        rows.append(record(
            table, f"cal.arm.{arm}", "tatdqa_cache_cost_calibration16", cal_p,
            "TAT-DQA development pages, fixed 16 tokens", "latency_arm",
            "end_to_end_arrival_to_answer_mean", "milliseconds", arm, cal["parents"], "parents",
            cal["mean_phase_ms_by_arm"][arm]["arrival_to_answer_ms"], ci=(lo, hi),
            ci_status="recomputed",
            ci_method=f"percentile parent bootstrap, {BOOT_DRAWS} draws, seed {BOOT_SEED}, on the frozen "
                      "per-parent medians (frozen report publishes means only)",
            extra={"vision_gpu_ms": cal["mean_phase_ms_by_arm"][arm]["vision_gpu_ms"],
                   "language_prefill_gpu_ms": cal["mean_phase_ms_by_arm"][arm]["language_prefill_gpu_ms"]},
            notes="shared verification question; arms differ only in cached-grid state",
        ))
    for metric, value in cal["mean_paired_costs_ms"].items():
        vals = [cal["paired_costs_ms"][p][metric] for p in parents]
        lo, hi = bootstrap_pct(vals)
        rows.append(record(
            table, f"cal.cost.{metric}", "tatdqa_cache_cost_calibration16", cal_p,
            "TAT-DQA development pages, fixed 16 tokens", "latency_contrast", metric, "milliseconds",
            metric, cal["parents"], "parents", value, ci=(lo, hi), ci_status="recomputed",
            ci_method=f"percentile parent bootstrap, {BOOT_DRAWS} draws, seed {BOOT_SEED} on paired "
                      "per-parent values",
        ))

    six_p = "rres_budget_replay/tatdqa_six_question_vision_20261203/paired_cost_audit/report.json"
    six = load(six_p)
    for name, blk in six["summaries"].items():
        rows.append(record(
            table, f"six.cost.{name}", "tatdqa_six_question_pilot", six_p, f"six-question sessions/{name}",
            "latency_contrast", "end_to_end_reuse_over_baseline", "ratio", "reuse_existing_high",
            blk["paired_observations"], "paired sessions", blk["ratio"],
            ci=blk["descriptive_parent_bootstrap_95"], ci_status="published",
            ci_method="descriptive parent bootstrap preserving orders and repeats (frozen report)",
            extra={"baseline_mean_ms": num(blk["baseline_mean_ms"], 1),
                   "reuse_mean_ms": num(blk["reuse_mean_ms"], 1), "parents": blk["parents"]},
            notes="single A40, near-zero inter-arrival gaps, visible feature cache",
        ))
    sco_p = "rres_budget_replay/cpu_tatdqa_six_question_score_20261203/analysis/report.json"
    sco = load(sco_p)
    for name, blk in sco["summaries"].items():
        m = blk["metrics"]
        ci = blk.get("parent_bootstrap_95_percent")
        rows.append(record(
            table, f"six.quality.{name}", "tatdqa_six_question_pilot", sco_p, f"six-question author EM/{name}",
            "contrast", "author_EM_reuse_minus_baseline", "percentage_points", "reuse_existing_high",
            blk["matched_responses"], "matched natural responses",
            100.0 * blk["reuse_minus_baseline_em"], ci=[100.0 * x for x in ci] if ci else None,
            ci_status="published" if ci else "not_published",
            ci_method="parent bootstrap (frozen scoring protocol)",
            extra={k: num(v["official_em"] * 100, 2) for k, v in m.items()},
            notes="per-question same-grid cache baseline vs reuse-high strategy; EM per arm in extra",
        ))

    replay_p = "rres_budget_replay/cpu_tatdqa_two_grid_calibrated_replay_20261203/report.json"
    replay = load(replay_p)
    for arm, blk in replay["arms"].items():
        turns = sum(v for k, v in blk["counts"].items() if k != "substitutions")
        rows.append(record(
            table, f"replay.{arm}", "tatdqa_two_grid_calibrated_replay", replay_p,
            "22 confirmation pages x 38 controlled orders", "projection",
            "fixed16_session_cost_ratio_to_exact", "ratio", arm, turns, "simulated turns",
            blk["ratio_to_exact"],
            ci_status="not_published",
            ci_method="deterministic CPU replay with measured per-arm means substituted; no sampling interval",
            extra={"change_ms_per_turn": num(blk["change_ms_per_turn"], 2), **blk["counts"],
                   "calibration_ms_by_arm": {k: num(v, 1) for k, v in replay["calibration_ms_by_arm"].items()}},
            notes="opportunistic = reuse high whenever resident (net gain 0.26% of session cost, ~2 ms/turn); "
                  "calibrated = top-up by cumulative cost (net +0.11%); quality and online serving not measured",
        ))
    return table, rows, {
        "title": "Cross-question visual-cache costs: measured arm calibration, six-question sessions, equal-capacity replay",
        "scope": "Same-image multi-question serving on one A40 with a visible feature cache. Calibration arms "
                 "separate the four states (cold/warm x native/high). The replay projects the confirmed 22-page "
                 "roster under equal residency capacity using measured means.",
        "decision": "Net projected gain is 0.26% (~2 ms/turn) with six-question quality unconfirmed "
                    "(author EM -0.69 pp); deployment claim is parked.",
    }


# --------------------------------------------------------------------------------------

def write_table(table, rows, meta):
    payload = {
        "table_id": table,
        "generated_utc": GENERATED,
        "generator": "tools/build_canonical_tables.py",
        "raw_ledgers": "source_path is relative to Qwen_vl/outputs/ unless prefixed with docs/; the "
                       "ledger field marks whether that raw file ships in this repository (in-repo) "
                       "or is local-only, in which case this table is the published record",
        **meta,
        "record_count": len(rows),
        "records": rows,
    }
    (TABLES / f"{table}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    columns = ["table", "record_id", "source_experiment", "source_path", "ledger", "panel", "record_type",
               "quantity", "unit", "subject", "reference", "n", "n_unit", "estimate", "ci95_low",
               "ci95_high", "ci_status", "ci_method", "gains", "harms", "notes", "extra"]
    with (TABLES / f"{table}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            r = dict(r)
            if isinstance(r.get("extra"), dict):
                r["extra"] = json.dumps(r["extra"], ensure_ascii=False)
            writer.writerow(r)
    print(f"{table}: {len(rows)} records")


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    for builder in (table_three_domain, table_same_pixel, table_roi_readout,
                    table_field_confusion, table_cache):
        table, rows, meta = builder()
        write_table(table, rows, meta)


if __name__ == "__main__":
    main()
