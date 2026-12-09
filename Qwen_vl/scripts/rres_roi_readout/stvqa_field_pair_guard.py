"""Supplement the largest ST-VQA field band with adjacent lines on one carrier."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from scripts.rres_roi_readout import stvqa_field_pair_prepare as field


OUT = field.source.BUCKET / "cpu_stvqa_field_binding_adjacent_20261202"
HIGH = "h24_64"
FIRST_WINDOW = 18
STRICT_WINDOWS = ("review", "reserve_review")
GUARD_WINDOWS = ("guard_review", "guard_reserve_review")
METHOD = ("Choose A or B only when one visible word unambiguously answers the original question, both words are complete "
          "and on distinct adjacent typographic lines of one real sign, label, display or native photograph caption, "
          "and no other visible copy of either field is apparent. This excludes separate carriers, two distant rows "
          "with an intervening text row, and clipped or obscured words. No model outputs or true/decoy tags are shown.")


def strict_rows():
    return [row for name in STRICT_WINDOWS for row in field.read(field.OUTPUT / name / "private_index.json")["items"]]


def guard_match(row, report, words, renderer):
    geometry = field.geometry
    question = geometry.norm(row["question"])
    x, _, w, h = row["ocr_bbox_xywh"]
    rows, columns = row["context_grid_hw"]
    canvas = (28 * columns, 28 * rows)
    fit = renderer.fitted_size(*row["source_wh"], canvas)
    origin = tuple((extent - size) // 2 for extent, size in zip(canvas, fit, strict=True))
    grid = renderer.context_grid(row["native"]["grid_thw"])
    native = row["native"]["actual_visual_k"]
    if (not 220 <= native <= 300 or grid is None or tuple(grid[-2:]) != (rows, columns)
            or not 0 <= native - (rows * columns + 16) == row["context_slack"] <= 3):
        raise ValueError(f"Unexpected guard visual budget at {row['id']}")
    index = {word["id"]: word for word in words}
    found = []
    for pair in report["candidates"]:
        dx, _, dw, dh = pair["decoy_bbox_xywh"]
        x_delta = abs(x + w / 2 - dx - dw / 2) / max(h, dh)
        if (pair["vertical_overlap_relative"] != 0 or not .45 < pair["vertical_center_delta_relative"] <= 2.5
                or x_delta > 5 or "translated_identical_crop" not in pair["passes"]):
            continue
        phrase = geometry.norm(index[pair["decoy_annotation_id"]]["utf8_string"])
        if field.contains_word(question, phrase):
            continue
        match, issue = field.eligible_pair(row, report, pair, words, fit, origin, renderer)
        if issue is None:
            found.append({**match, "horizontal_center_delta_relative": x_delta})
    return sorted(found, key=lambda pair: (pair["vertical_center_delta_relative"], pair["horizontal_center_delta_relative"],
                  field.rank("guard-decoy", f"{row['parent']}/{pair['decoy_annotation_id']}")))


def queue(protocol):
    if OUT.exists():
        raise FileExistsError(f"Preserving the original adjacent-line guard cohort at {OUT}")
    source, geometry = field.source, field.geometry
    strict = field.OUTPUT / "strict_gate"
    strict_pin = field.verify_freeze(strict)
    history, failures, earlier = field.previous()
    old_parents = set(history) | {row["parent"] for row in strict_rows()}
    excluded_ids = set(failures)
    proofs = {protocol, Path(__file__).resolve(), Path(field.__file__).resolve(), strict / "freeze.json", *earlier,
              source.METADATA / "manifest.json", geometry.OUTPUT / "report.json", geometry.ARCHIVE}
    for name in STRICT_WINDOWS:
        folder = field.OUTPUT / name
        proofs.add(folder / "freeze.json")
        excluded_ids.update(row["id"] for row in field.read(folder / "physical_audit.json")["excluded"])
    available = {row["id"]: row for row in field.read(source.METADATA / "manifest.json")["items"]}
    geometry_records = field.read(geometry.OUTPUT / "report.json")["panels"]["fresh_reserve_metadata"]
    with ZipFile(geometry.ARCHIVE) as archive:
        annotations = json.loads(archive.read("cocotext.v2.json"))
    renderer = source.review_tools.frozen_renderer()
    candidates = []
    for record in geometry_records:
        if record["band"] != HIGH or record["parent"] in old_parents or record["id"] in excluded_ids:
            continue
        row = available[record["id"]]
        words = [annotations["anns"][str(key)] for key in annotations["imgToAnns"][str(row["coco_id"])]]
        matched = guard_match(row, record, words, renderer)
        if matched:
            candidates.append({**row, "field_pair": matched[0], "field_pair_layout": "adjacent_line",
                               "valid_decoy_choices": len(matched),
                               "field_priority_sha256": field.rank("guard-queue", row["parent"])})
    candidates.sort(key=lambda row: (row["field_priority_sha256"], row["id"]))
    if len(candidates) != len({row["parent"] for row in candidates}) or len(candidates) < FIRST_WINDOW:
        raise ValueError("The pre-outcome adjacent-line proposal does not support unique guard parents")
    old_rank = max(row["field_selection_rank"] for row in strict_rows() if row["height_band"] == HIGH)
    for rank, row in enumerate(candidates, 1):
        row["guard_rank"] = rank
        row["field_selection_rank"] = old_rank + rank
    with TemporaryDirectory(dir=OUT.parent, prefix=".field-guard-") as scratch:
        stage = Path(scratch) / "queue"
        stage.mkdir()
        field.save(stage / "queue.json", {"schema": 1, "strict_gate_freeze_sha256": strict_pin,
                   "scope": "Adjacent-line supplement for the 24–64 native projected glyph height band",
                   "old_physical_parents_excluded": len(old_parents), "old_identity_screen_rejects_excluded": len(excluded_ids),
                   "selection": {"first_window": FIRST_WINDOW, "guard_band": HIGH, "max_x_delta_glyph_height": 5,
                                 "y_delta_glyph_height": [.45, 2.5], "y_overlap": 0,
                                 "scale": "maximum target/decoy glyph height"},
                   "items": candidates, "qa_model_outcomes_accessed": False, "gpu_requests": 0})
        entry = source.review_tools.entry
        field.save(stage / "freeze.json", {"files": [*(entry(path) for path in sorted(proofs)),
                       entry(stage / "queue.json", OUT / "queue.json")]})
        stage.rename(OUT)
    print(len(candidates), field.verify_freeze(OUT), flush=True)


def stage_guard(reserve):
    source = field.source
    name = GUARD_WINDOWS[int(reserve)]
    dest = OUT / name
    if dest.exists():
        raise FileExistsError(f"Preserving the original adjacent-line review window {dest}")
    pin = field.verify_freeze(OUT)
    history, failures, _ = field.previous()
    registry, historical = source.geometry_tools.historical_registry()
    older = [*history.values(), *strict_rows()]
    first_pin = None
    if reserve:
        first_folder = OUT / GUARD_WINDOWS[0]
        first_pin = field.verify_freeze(first_folder)
        older.extend(field.read(first_folder / "private_index.json")["items"])
    for row in older:
        field.known.index_row(registry, row, {}, f"adjacent_guard_registered_parent:{row['parent']}")
        registry.parents.add(row["parent"])
    candidates = [row for row in field.read(OUT / "queue.json")["items"] if (row["guard_rank"] > FIRST_WINDOW) == reserve]
    if any(row["parent"] in registry.parents or row["id"] in failures for row in candidates):
        raise ValueError("Guard candidates overlap earlier identities")
    renderer, functions = source.review_tools.frozen_renderer(), source.geometry_tools.load_functions()
    sys.path.insert(0, str(field.UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image

    before = registry.snapshot_counts()
    with TemporaryDirectory(dir=OUT, prefix=f".{name}-") as scratch, ThreadPoolExecutor(max_workers=8) as pool:
        stage = Path(scratch) / name
        stage.mkdir()
        rows, exclusions, network_bytes = [], [], 0
        for item, (payload, receipt) in zip(candidates, pool.map(source.source_image, candidates), strict=True):
            reason = receipt.get("error")
            try:
                if payload is not None:
                    network_bytes += len(payload)
                    identity = source.pilot.visual_identity(payload)
                    reason = registry.reason(item["parent"], identity)
                    if reason is None and (identity["image_format"] != "JPEG" or identity["image_size"] != item["source_wh"]):
                        reason = "official_coordinate_frame_mismatch"
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                reason = str(error)
            if reason or payload is None:
                exclusions.append({"id": item["id"], "rank": item["guard_rank"], "reason": reason or "unavailable"})
                continue
            adjusted = source.adapt_geometry(item)
            mockups = source.geometry_tools.mockups(stage, adjusted, payload, renderer, functions)
            row = source.shared.full_row(stage, adjusted, receipt, mockups, identity, renderer, fetch_image)
            try:
                field.add_pair_rasters(stage, row, renderer)
            except ValueError as error:
                exclusions.append({"id": item["id"], "rank": item["guard_rank"], "reason": str(error)})
                continue
            color = int(field.rank("guard-tag", row["parent"])[0], 16) % 2
            rows.append({**row, "height_band": HIGH, "blind_id": "FG-" + field.rank("guard-opaque", row["parent"])[:10].upper(),
                         "blind_target_tag": "AB"[color], "blind_decoy_tag": "BA"[color]})
            registry.add(item["parent"], identity, row["id"])
        field.sheets(stage, rows)
        stimuli = field.read(stage / "stimuli.json")
        field.save(stage / "stimuli.json", {**stimuli, "instructions": METHOD})
        field.save(stage / "private_index.json", {"items": rows})
        field.save(stage / "physical_audit.json", {"queue_freeze_sha256": pin, "first_window_pin": first_pin,
                   "candidates_checked": len(candidates), "physically_staged": len(rows), "excluded": exclusions,
                   "historical_registry": historical, "identity_before": before, "identity_after": registry.snapshot_counts(),
                   "received_jpeg_bytes": network_bytes, "qa_model_outcomes_accessed": False, "gpu_requests": 0})
        entry = source.review_tools.entry
        proofs = [entry(path, dest / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file()]
        field.save(stage / "freeze.json", {"files": [*proofs, entry(OUT / "freeze.json"), entry(Path(__file__).resolve())]})
        stage.rename(dest)
    print(len(rows), field.verify_freeze(dest), flush=True)


def finalize():
    field.verify_freeze(OUT)
    dest = OUT / "admitted"
    if dest.exists():
        raise FileExistsError(f"Preserving the mixed-layout frozen roster at {dest}")
    strict = field.OUTPUT / "strict_gate"
    field.verify_freeze(strict)
    approvals = []
    counts, proofs = Counter(), {OUT / "freeze.json", strict / "freeze.json", Path(__file__).resolve()}
    for base, names, layout in ((field.OUTPUT, STRICT_WINDOWS, "same_line"), (OUT, GUARD_WINDOWS, "adjacent_line")):
        for name in names:
            folder, receipt = base / name, base / "receipts" / f"{name}.json"
            if not folder.exists() and name == GUARD_WINDOWS[1]:
                continue
            field.verify_freeze(folder)
            verdicts = field.source.review_tools.load_decisions(receipt, folder)
            known = field.read(folder / "private_index.json")["items"]
            if verdicts.keys() != {row["blind_id"] for row in known}:
                raise ValueError(f"Exact blind receipt coverage needed for {folder}")
            proofs.update({folder / "freeze.json", receipt})
            for row in known:
                verdict = verdicts[row["blind_id"]]
                counts[verdict["decision"]] += 1
                if verdict["decision"] == "accept" and verdict["answer_tag"] == row["blind_target_tag"]:
                    approvals.append((folder, {**row, "review": verdict, "review_bundle": name, "field_pair_layout": layout}))
                elif verdict["decision"] == "accept":
                    counts["accepted_but_selected_non_target"] += 1
    qualified = Counter(row["height_band"] for _, row in approvals)
    quotas = next((q for q in (field.TARGETS, field.FALLBACK) if all(qualified[band] >= q[band] for band in q)), None)
    if quotas is None:
        raise ValueError(f"The mixed-layout field quotas cannot be satisfied: {dict(qualified)}")
    if quotas == field.FALLBACK and not (OUT / GUARD_WINDOWS[1]).exists():
        raise ValueError("The prespecified guard reserve must be reviewed before falling back to 40")
    ranked = sorted(approvals, key=lambda item: (item[1]["height_band"], item[1]["field_selection_rank"]))
    chosen = [item for band, limit in quotas.items() for item in [x for x in ranked if x[1]["height_band"] == band][:limit]]
    if len(chosen) != len({row["parent"] for _, row in chosen}):
        raise ValueError("The mixed-layout roster repeats a source parent")
    items = [row for _, row in chosen]
    with TemporaryDirectory(dir=OUT, prefix=".guard-admitted-") as scratch:
        stage = Path(scratch) / "admitted"
        stage.mkdir()
        for folder, row in chosen:
            relative = Path(row["raw"]["path"]).parent
            shutil.copytree(folder / relative, stage / relative)
            for view in [row["raw"], *(v for arm in row["arms"].values() for v in arm["views"])]:
                if field.sha(stage / view["path"]) != view["sha256"] or field.sha(folder / view["path"]) != view["sha256"]:
                    raise ValueError(f"A field guard raster changed at {view['path']}")
        field.save(stage / "manifest.json", {"schema": 1, "scope": "Fresh ST-VQA, adjacent-line supplement for high glyphs only",
                   "target_by_band": quotas, "qualified_review_by_band": dict(qualified), "review_decisions": dict(counts),
                   "layout_counts": dict(Counter(row["field_pair_layout"] for row in items)),
                   "qa_model_outcomes_accessed": False, "gpu_requests": 0, "items": items})
        entry = field.source.review_tools.entry
        frozen = [entry(path) for path in sorted(proofs)]
        frozen.extend(entry(path, dest / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file())
        field.save(stage / "freeze.json", {"files": frozen})
        stage.rename(dest)
    print(len(items), field.verify_freeze(dest), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("queue").add_argument("--protocol", required=True, type=Path)
    stages.add_parser("review").add_argument("--reserve", action="store_true")
    stages.add_parser("finalize")
    args = parser.parse_args()
    if args.stage == "queue":
        queue(args.protocol.resolve(strict=True))
    elif args.stage == "review":
        stage_guard(args.reserve)
    else:
        finalize()
