"""Independently audit and report the cross-domain source intervention."""

from argparse import ArgumentParser
import json
from pathlib import Path

from scripts.rres_repair.common import read, save
from scripts.rres_roi_readout import source_lowfail_budget96_report as core
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_worker as worker


def report(prep, run):
    items, qa, metric, proof = core.audit(prep, run, worker=worker, bands=worker.BANDS)
    rows = core.score_rows(items, qa, prep, reference_aliases=lambda item: item["original_answer_aliases"])
    for row in rows:
        item = items[row["id"]]
        row["historical_fingerprint_scan_known"] = item["historical_fingerprint_scan_known"]
        row["glyph_height_context"] = item["glyph_height_context"]
        row["glyph_height_native"] = item["glyph_height_native"]
    cohorts = {"all": rows, "low_wrong": [row for row in rows if not row["normalized_exact"][worker.LOW]],
               "no_known_fingerprint_exposure": [row for row in rows if not row["historical_fingerprint_scan_known"]],
               **{band: [row for row in rows if row["height_band"] == band] for band in worker.BANDS}}
    paths = core.paths(rows)
    canonical_ids = set(paths["exterior_and_full_source_rescue_ids"])
    clean = [row["id"] for row in rows if row["id"] in canonical_ids and not any(
        row["pixel_support"]["context_annotations"][key] for key in
        ("other_protected_words_outside_closure_in_crop", "duplicate_target_annotations_outside_closure_in_photo"))]
    result = {"scope": "Original InfographicVQA TRAIN questions and official source fields at nominal whole-image K96",
              "training": False, "metric": {"primary": "cross-domain comparable project raw-answer ANLS",
              "cross-domain_reference": metric,
              "strict_boundary_sensitivity": True, "answers": "original official answer aliases"},
              "audit": proof, "physical": read(prep / "report.json")["physical_reviews"], "rows": rows, "paths": paths,
              "canonical_outside_rescue_without_other_annotated_text": clean,
              "quality": {key: core.summarize(cohort) for key, cohort in cohorts.items()},
              "dose": {key: core.position.dose_summary(cohort) for key, cohort in cohorts.items()}}
    return result


def markdown(result):
    text = core.markdown(result).replace("ST-VQA 更低视觉预算下的自然外围补采", "InfographicVQA 低预算原图补采与位置复验")
    paths = result["paths"]
    unexposed = result["quality"]["no_known_fingerprint_exposure"]
    effect = unexposed["effects"]["anls"].get(f"{worker.SOURCE}_minus_{worker.LOW}")
    sensitivity = [] if effect is None else [
        f"排除已知做过自动指纹筛查的父图后，保留 {unexposed['parents']} 图。"
        f"完整原图减低清为 {effect['delta_pp']:+.2f} ANLS 点。"]
    extras = [
        "",
        f"盲审通过 {result['physical']['accept']}，存疑 {result['physical']['uncertain']}，拒绝 {result['physical']['reject']}。",
        f"{paths['exterior_and_full_source_rescue_count']} 道完整原图和外围都救回的题中，"
        f"{len(result['canonical_outside_rescue_without_other_annotated_text'])} 道的外围裁图无其他官方 OCR 词或同答复标注。",
        *sensitivity,
        "已知词框、原始公开题目，InfographicVQA TRAIN 预定义子集。所有分数均按项目跨域的 ANLS 口径计算。",
    ]
    return text + "\n".join(extras) + "\n"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    prep, run = (path.resolve(strict=True) for path in (args.prep_dir, args.run_dir))
    result = report(prep, run)
    if not args.read_only:
        path = run / "analysis/report.json"
        if path.exists() or path.with_suffix(".md").exists():
            raise FileExistsError(f"Preserving the existing cross-domain report {path}")
        save(path, result)
        path.with_suffix(".md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"decision": result["paths"]["decision"],
                      "outside_rescue_without_other_annotated_text": result["canonical_outside_rescue_without_other_annotated_text"]},
                     ensure_ascii=False), flush=True)
