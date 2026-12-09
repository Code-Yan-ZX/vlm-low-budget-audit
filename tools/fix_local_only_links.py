#!/usr/bin/env python3
"""Remove dead markdown links to non-version-controlled Qwen_vl/outputs/ ledgers.

Rules, applied to docs/*.md, README.md, README_zh.md and Qwen_vl/README.md:

1. link targets that are tracked in git stay untouched;
2. links whose raw report is summarised by a canonical table are rewritten to point
   at the canonical table and the local ledger path is kept as a code span;
3. every other link to an untracked (or locally missing) outputs/ file becomes plain
   text with the archive path in a code span, so the repository publishes no dead links.

Run from the repository root:  python3 tools/fix_local_only_links.py [--dry-run]
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGETS = sorted((ROOT / "docs").glob("*.md")) + [ROOT / "README.md", ROOT / "README_zh.md",
                                                  ROOT / "Qwen_vl" / "README.md"]
LINK = re.compile(r"\[([^\]\n]*)\]\(([^)\s#]+)((?:#[^)]*))?\)")

# repo-root-relative raw path -> canonical table file (results/canonical_tables/*.csv)
CANONICAL = {
    "Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/report.md":
        "results/canonical_tables/three_domain_full_reference.csv",
    "Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/report.json":
        "results/canonical_tables/three_domain_full_reference.csv",
    "Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/final_summary.md":
        "results/canonical_tables/three_domain_full_reference.csv",
    "Qwen_vl/outputs/hawk_full/run_20261118/analysis_20261120T013128_539811Z_2621759/report.json":
        "results/canonical_tables/three_domain_full_reference.csv",
    "Qwen_vl/outputs/hawk_full/run_20261118/analysis_20261120T013128_539811Z_2621759/report.md":
        "results/canonical_tables/three_domain_full_reference.csv",
    "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124/analysis/report.md":
        "results/canonical_tables/same_pixel_upscale_probe.csv",
    "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124/analysis/report.json":
        "results/canonical_tables/same_pixel_upscale_probe.csv",
    "Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.json":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_auto_roi/run_20261126/analysis/report.md":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_auto_roi/run_20261126/analysis/report.json":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_auto_roi/run_20261126/fresh_localization_diagnostic.json":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_roi_readout/cpu_operational_confirm_locator_diagnostic_20261203/report.json":
        "results/canonical_tables/roi_readout_160_and_auto_locator.csv",
    "Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_author_percentage_joint_score_20261203/scoring/report.json":
        "results/canonical_tables/field_confusion_infovqa.csv",
    "Qwen_vl/outputs/rres_budget_replay/tatdqa_cache_cost_calibration16_20261203/analysis/report.json":
        "results/canonical_tables/cross_question_cache_calibration.csv",
    "Qwen_vl/outputs/rres_budget_replay/cpu_tatdqa_two_grid_calibrated_replay_20261203/report.json":
        "results/canonical_tables/cross_question_cache_calibration.csv",
    "Qwen_vl/outputs/rres_budget_replay/tatdqa_six_question_vision_20261203/paired_cost_audit/report.json":
        "results/canonical_tables/cross_question_cache_calibration.csv",
    "Qwen_vl/outputs/rres_budget_replay/cpu_tatdqa_six_question_score_20261203/analysis/report.json":
        "results/canonical_tables/cross_question_cache_calibration.csv",
    "Qwen_vl/outputs/rres_budget_replay/shared_pair_real_20261203/independent_analysis/report.md":
        "results/canonical_tables/cross_question_cache_calibration.csv",
    "Qwen_vl/outputs/rres_budget_replay/sequential_arrival_20261203/analysis/report.json":
        "results/canonical_tables/cross_question_cache_calibration.csv",
}


def tracked_set():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True).stdout
    return set(out.split())


def is_output_reference(rel_from_root: str) -> bool:
    return rel_from_root.startswith("Qwen_vl/outputs/") or "/outputs/" in rel_from_root


def rewrite(md: Path, tracked: set, dry: bool):
    text = md.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    counts = {"canonical": 0, "annotate": 0}
    fence = False
    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if fence or "](" not in line:
            continue

        def sub(match):
            label, target, anchor = match.group(1), match.group(2), match.group(3)
            if target.startswith(("http", "mailto:", "#", "/")):
                return match.group(0)
            resolved = os.path.normpath(md.parent / target)
            repo_rel = os.path.relpath(resolved, ROOT).replace(os.sep, "/")
            if not is_output_reference(repo_rel):
                return match.group(0)
            if repo_rel in tracked:
                return match.group(0)
            canonical = CANONICAL.get(repo_rel)
            if canonical:
                counts["canonical"] += 1
                link_rel = os.path.relpath(ROOT / canonical, md.parent).replace(os.sep, "/")
                return f"[{label}]({link_rel})（原始账本仅本地:`{repo_rel}`）"
            counts["annotate"] += 1
            return f"{label}（本地归档,未入库:`{repo_rel}`）"

        new_line = LINK.sub(sub, line)
        if new_line != line and not dry:
            lines[i] = new_line
    if not dry:
        md.write_text("".join(lines), encoding="utf-8")
    return counts


def main():
    dry = "--dry-run" in sys.argv
    tracked = tracked_set()
    totals = {"canonical": 0, "annotate": 0}
    for md in TARGETS:
        if not md.exists():
            continue
        counts = rewrite(md, tracked, dry)
        for key in totals:
            totals[key] += counts[key]
        if any(counts.values()):
            print(f"{md.relative_to(ROOT)}: canonical={counts['canonical']} annotate={counts['annotate']}")
    print("TOTAL", totals, "(dry-run, nothing written)" if dry else "")


if __name__ == "__main__":
    main()
