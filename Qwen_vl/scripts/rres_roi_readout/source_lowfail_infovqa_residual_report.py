"""Audit reciprocal input doses, replay standard anchors, and score the paired contrasts."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import source_lowfail_budget96_report as core
from scripts.rres_roi_readout import source_lowfail_infovqa_residual_worker as worker
from scripts.rres_roi_readout.operational_report import load_rows, require
from scripts.rres_roi_readout.source_lowfail_report import exact
from scripts.rres_roi_readout.stroke_ring_report import OLD_INPUT, OLD_METRIC
from scripts.rres_roi_readout.stvqa_receiver_confirm_report import boot_means, bootstrap_cells, delta_stats
from scripts.rres_roi_readout.stvqa_transfer_report import anls


LOW, SOURCE, RESTORE, SHAM_RESTORE, REMOVE, SHAM_REMOVE = worker.ARMS
PRIMARY = ((RESTORE, SHAM_RESTORE), (SHAM_REMOVE, REMOVE))
ANCHORS = ((SOURCE, LOW), (RESTORE, LOW), (SHAM_RESTORE, LOW), (REMOVE, SOURCE), (SHAM_REMOVE, SOURCE))
LABELS = dict(zip(worker.ARMS, ("实际低清", "完整原图", "准确加回", "置换加回", "准确减去", "置换减去"), strict=True))


def summarize(rows):
    samples = bootstrap_cells(rows)
    metrics = {}
    for metric in ("anls", "normalized_exact", "anls_strict_boundary"):
        values = {arm: np.array([row[metric][arm] for row in rows], dtype=float) for arm in worker.ARMS}
        effects = {}
        for first, second in (*PRIMARY, *ANCHORS):
            difference = values[first] - values[second]
            effects[f"{first}_minus_{second}"] = delta_stats(difference, boot_means(difference, samples))
        metrics[metric] = {"arm_means_pct": {arm: 100 * mean(scores) for arm, scores in values.items()},
                           "paired_effects": effects}
    return {"parents": len(rows), "metrics": metrics}


def report(prep, run):
    items, qa, metric, proof = core.audit(prep, run, worker=worker, bands=worker.BANDS)
    stage = read(run / "stage.json")
    archive = Path(stage["archive_run"])
    ledger = archive / "requests.jsonl"
    evidence = read(archive / "analysis/report.json")["audit"]
    require(sha(ledger) == evidence["ledger_sha256"] == stage["archive_requests_sha256"]
            and evidence["run_freeze_sha256"] == stage["archive_freeze_sha256"]
            and evidence["manifest_sha256"] == read(prep / "manifest.json")["original_panel_sha256"],
            "Independent natural anchor outputs are outside the preregistered run lineage")
    original = load_rows(ledger)
    rows = []
    for uid, item in items.items():
        family = qa[uid]
        for arm in (LOW, SOURCE):
            require(all(family[arm][key] == original["qa", uid, arm, None][key] for key in (*OLD_INPUT, *OLD_METRIC)),
                    f"Natural anchor did not replay identically at {uid}/{arm}")
        aliases = item["original_answer_aliases"]
        guesses = {arm: family[arm]["answer"] for arm in worker.ARMS}
        audit = item["residual_spatial_control"]
        rows.append({"id": uid, "parent": item["parent"], "height_band": item["height_band"],
                     "historical_fingerprint_scan_known": item["historical_fingerprint_scan_known"],
                     "predictions": guesses, "reference_aliases": aliases,
                     "anls": {arm: anls(guess, aliases) for arm, guess in guesses.items()},
                     "anls_strict_boundary": {arm: anls(guess, aliases, include_half=False) for arm, guess in guesses.items()},
                     "normalized_exact": {arm: exact(guess, aliases) for arm, guess in guesses.items()},
                     "relocated_energy_share": audit["relocated_energy_share"],
                     "visual_k": {arm: family[arm]["visual_k"] for arm in worker.ARMS}})
    primary = [row for row in rows if row["relocated_energy_share"] >= worker.MIN_RELOCATED_SHARE]
    summaries = {"primary": summarize(primary), "all": summarize(rows),
                 "no_known_fingerprint_exposure_primary": summarize(
                     [row for row in primary if not row["historical_fingerprint_scan_known"]]),
                 **{band: summarize([row for row in primary if row["height_band"] == band]) for band in worker.BANDS}}
    effects = summaries["primary"]["metrics"]["anls"]["paired_effects"]
    decision = all(effects[f"{first}_minus_{second}"]["ci95_pp"][0] > 0 for first, second in PRIMARY)
    return {"scope": "Known-field within-footprint reciprocal residual controls on InfographicVQA TRAIN original questions",
            "training": False, "metric": metric, "audit": {**proof, "prior_natural_anchor_replays_exact": 2 * len(rows),
            "prior_natural_ledger_sha256": sha(ledger)}, "min_relocated_energy_share": worker.MIN_RELOCATED_SHARE,
            "bidirectional_spatial_effect": decision, "primary_strata": dict(Counter(row["height_band"] for row in primary)),
            "summaries": summaries, "rows": rows}


def markdown(result):
    proof = result["audit"]
    stats = result["summaries"]["primary"]
    points = stats["metrics"]["anls"]
    exact_points = stats["metrics"]["normalized_exact"]["arm_means_pct"]
    lines = ["# InfographicVQA 同足迹像素排列干预", "",
             f"{result['summaries']['all']['parents']} 张图完成 {proof['counts']['qa']} 条问答，"
             f"{proof['gate_input_output_exact']} 条同轮重放及 {proof['prior_natural_anchor_replays_exact']} 条自然锚点重放通过。"
             f"{stats['parents']} 张满足预设 75% 残差能量移动门槛。", "",
             "| 输入 | ANLS × 100 | 精确正确率 |", "| --- | ---: | ---: |"]
    lines.extend(f"| {LABELS[arm]} | {points['arm_means_pct'][arm]:.2f} | {exact_points[arm]:.2f}% |"
                 for arm in worker.ARMS)
    lines.extend(["", "| 预设和锚点配对差 | ANLS 点 [95% 区间] |", "| --- | --- |"])
    for first, second in (*PRIMARY, *ANCHORS):
        row = points["paired_effects"][f"{first}_minus_{second}"]
        low, high = row["ci95_pp"]
        lines.append(f"| {LABELS[first]} − {LABELS[second]} | {row['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}] |")
    success = "通过" if result["bidirectional_spatial_effect"] else "未通过"
    lines.extend(["", f"双向空间排列效应门槛{success}。残差来自同一紧词框，置换改变了局部纹理排列。", "",
                  "[逐题与父图区间](report.json) · [原始账本](../requests.jsonl)", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--read-only", action="store_true")
    mode.add_argument("--recover-markdown", action="store_true",
                      help="Write the missing presentation only after re-auditing the exact existing JSON")
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    result = report(prep, run)
    path = run / "analysis/report.json"
    if args.recover_markdown:
        require(path.is_file() and not path.with_suffix(".md").exists() and read(path) == result,
                "Markdown recovery must reproduce the original complete JSON exactly")
        path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    elif not args.read_only:
        if path.exists() or path.with_suffix(".md").exists():
            raise FileExistsError(f"Preserving the existing reciprocal-control report {path}")
        presentation = markdown(result)
        save(path, result)
        path.with_suffix(".md").write_text(presentation, encoding="utf-8")
    print(json.dumps({"bidirectional_spatial_effect": result["bidirectional_spatial_effect"],
                      "primary_parents": result["summaries"]["primary"]["parents"]}), flush=True)
