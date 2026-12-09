"""Count extra matched ST-VQA field pairs when only the horizontal gap is widened."""

from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from scripts.rres_roi_readout import stvqa_field_pair_prepare as field


CAPS = (5, 8, 12, 20, None)


def matching_pairs(row, record, word_index, renderer):
    geometry = field.geometry
    question = geometry.norm(row["question"])
    rows, columns = row["context_grid_hw"]
    canvas = (28 * columns, 28 * rows)
    fit = renderer.fitted_size(*row["source_wh"], canvas)
    origin = tuple((extent - size) // 2 for extent, size in zip(canvas, fit, strict=True))
    native_tokens = row["native"]["actual_visual_k"]
    grid = renderer.context_grid(row["native"]["grid_thw"])
    if (not 220 <= native_tokens <= 300 or grid is None or tuple(grid[-2:]) != (rows, columns)
            or not 0 <= native_tokens - (rows * columns + 16) == row["context_slack"] <= 3):
        raise ValueError(f"Unexpected source budget at {row['id']}")
    found = []
    for pair in record["candidates"]:
        if (pair["vertical_overlap_relative"] < geometry.MIN_VERTICAL_OVERLAP
                or pair["vertical_center_delta_relative"] > geometry.MAX_RELATIVE_Y_DELTA
                or pair["horizontal_gap_relative"] <= 0 or "translated_identical_crop" not in pair["passes"]):
            continue
        phrase = geometry.norm(word_index[pair["decoy_annotation_id"]]["utf8_string"])
        if field.contains_word(question, phrase):
            continue
        matched, reason = field.eligible_pair(row, record, pair, list(word_index.values()), fit, origin, renderer)
        if reason is None:
            found.append({"decoy_annotation_id": matched["decoy_annotation_id"],
                          "horizontal_gap_relative": matched["horizontal_gap_relative"]})
    return sorted(found, key=lambda pair: (pair["horizontal_gap_relative"], pair["decoy_annotation_id"]))


def scan():
    source, geometry, out = field.source, field.geometry, field.OUTPUT
    summary = out / "strict_gate"
    field.verify_freeze(summary)
    history, failures, older_paths = field.previous()
    excluded_ids = set(failures) | {row["id"] for row in history.values()}
    known, verdicts = {}, {}
    dependencies = {Path(__file__).resolve(), Path(field.__file__).resolve(), summary / "freeze.json",
                    source.METADATA / "manifest.json", geometry.OUTPUT / "report.json", geometry.ARCHIVE, *older_paths}
    for name in ("review", "reserve_review"):
        folder = out / name
        receipt = out / "receipts" / f"{name}.json"
        dependencies.update((folder / "freeze.json", receipt))
        physical = field.read(folder / "physical_audit.json")
        excluded_ids.update(row["id"] for row in physical["excluded"])
        known.update({row["parent"]: row for row in field.read(folder / "private_index.json")["items"]})
        verdicts.update(source.review_tools.load_decisions(receipt, folder))
    available = {row["id"]: row for row in field.read(source.METADATA / "manifest.json")["items"]}
    records = field.read(geometry.OUTPUT / "report.json")["panels"]["fresh_reserve_metadata"]
    with ZipFile(geometry.ARCHIVE) as archive:
        annotations = json.loads(archive.read("cocotext.v2.json"))
    renderer = source.review_tools.frozen_renderer()
    untouched, alternates = [], []
    for record in records:
        if record["parent"] in history or record["id"] in excluded_ids or record["band"] not in field.TARGETS:
            continue
        row = available[record["id"]]
        words = [annotations["anns"][str(key)] for key in annotations["imgToAnns"][str(row["coco_id"])]]
        pairs = matching_pairs(row, record, {word["id"]: word for word in words}, renderer)
        exposure = known.get(record["parent"])
        roster = untouched
        if exposure:
            verdict = verdicts[exposure["blind_id"]]
            if verdict["decision"] == "accept" and verdict["answer_tag"] == exposure["blind_target_tag"]:
                continue
            roster = alternates
            pairs = [pair for pair in pairs if pair["decoy_annotation_id"] != exposure["field_pair"]["decoy_annotation_id"]]
        if pairs:
            roster.append({"id": row["id"], "parent": row["parent"], "band": row["height_band"], "pairs": pairs})

    def cumulative(roster):
        counts = {}
        for cap in CAPS:
            bands = Counter(row["band"] for row in roster if cap is None or row["pairs"][0]["horizontal_gap_relative"] <= cap)
            counts["unbounded" if cap is None else str(cap)] = {band: bands[band] for band in field.TARGETS}
        return counts

    report = {"schema": 1, "scope": "Metadata feasibility only. Keep original vertical, lexical, crop, and native visual budget filters.",
              "metadata_records_scanned": len(records), "older_materialized_parent_count": len(history),
              "older_identity_attempt_reject_count": len(failures), "current_physical_parent_count": len(known),
              "untouched_cumulative_max_gap": cumulative(untouched),
              "previous_reject_alternate_cumulative_max_gap": cumulative(alternates),
              "untouched_candidate_parents": untouched, "exposed_reject_alternate_parents": alternates,
              "qa_model_outcomes_accessed": False, "new_photos_fetched": 0, "gpu_requests": 0}
    target = out / "horizontal_gap_audit"
    target.mkdir()
    field.save(target / "report.json", report)
    entry = source.review_tools.entry
    field.save(target / "freeze.json", {"files": [entry(path) for path in sorted(dependencies | {target / 'report.json'})]})
    print(field.verify_freeze(target))


if __name__ == "__main__":
    scan()
