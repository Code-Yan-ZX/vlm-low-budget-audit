"""Materialize independent TextVQA inputs after outcome-blind source-box review."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from math import ceil, floor, isclose
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze


OUTPUT = pilot.ROOT / "Qwen_vl/outputs/rres_roi_readout"
CANDIDATES = OUTPUT / "cpu_operational_confirm_candidates_20261202/manifest.json"
RUN = OUTPUT / "cpu_operational_confirm_20261202"
RENDERER = OUTPUT / "cpu_operational_oracle_20261202/prepare.py"
RENDERER_SHA = "27d55f4384f84e0fe20068b41363366b5996f05ae128fdb65cff6117b54f0939"
TARGETS = {"h00_06": 4, "h06_09": 12, "h09_12": 20, "h12_24": 60, "h24_64": 64}
TINY = tuple(TARGETS)[:3]
SALT = "rres-operational-confirm-review-20261202"
GUARD_REVIEW_LIMIT = 96
SHEET_ROWS = 3
SHEET_SIZE = (1300, 1170)
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


def rank(label, value):
    return sha256(f"{SALT}/{label}/{value}".encode()).hexdigest()


def frozen_renderer():
    if sha(RENDERER) != RENDERER_SHA:
        raise ValueError("The frozen operational development renderer has changed")
    spec = spec_from_file_location("rres_frozen_operational_oracle", RENDERER)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entry(path, destination=None):
    return {"path": str(destination or path), "sha256": sha(path), "size": path.stat().st_size}


def visible_card(sheet, top, source, question, opaque_id, box):
    """Place an unmodified view and a marked local view next to the question."""
    draw = ImageDraw.Draw(sheet)
    heading, label = ImageFont.truetype(str(FONT_PATH), 21), ImageFont.truetype(str(FONT_PATH), 15)
    draw.text((17, top + 8), f"{opaque_id}  |  {question}", font=heading, fill="#202124") if len(question) < 95 else None
    if len(question) >= 95:
        for index, segment in enumerate(wrap(f"{opaque_id}  |  {question}", width=106)):
            draw.text((17, top + 6 + 23 * index), segment, font=heading, fill="#202124")
    draw.text((17, top + 61), "Original photo", font=label, fill="#40454b")
    draw.text((680, top + 61), "Local context with the target outlined", font=label, fill="#40454b")
    full = ImageOps.contain(source, (640, 296), Image.Resampling.LANCZOS)
    # Show more surrounding content than either model crop for semantic review.
    x0, y0, x1, y1 = box
    dx = max((x1 - x0) * 1.05, source.width * .035)
    dy = max((y1 - y0) * 2.0, source.height * .048)
    window = (max(0, floor(x0 - dx)), max(0, floor(y0 - dy)),
              min(source.width, ceil(x1 + dx)), min(source.height, ceil(y1 + dy)))
    local = ImageOps.contain(source.crop(window), (599, 296), Image.Resampling.LANCZOS)
    sheet.paste(full, (17, top + 84))
    sheet.paste(local, (680, top + 84))
    for raster, origin, bounds in ((full, (17, top + 84), (0, 0, *source.size)),
                                   (local, (680, top + 84), window)):
        sx, sy = raster.width / (bounds[2] - bounds[0]), raster.height / (bounds[3] - bounds[1])
        rectangle = (origin[0] + floor((x0 - bounds[0]) * sx) - 3,
                     origin[1] + floor((y0 - bounds[1]) * sy) - 3,
                     origin[0] + ceil((x1 - bounds[0]) * sx) + 3,
                     origin[1] + ceil((y1 - bounds[1]) * sy) + 3)
        draw.rectangle(rectangle, outline="#e21b2d", width=2)
    draw.line((17, top + 386, SHEET_SIZE[0] - 17, top + 386), fill="#d0d3d9")


def contact_sheets(review, items):
    stimuli = []
    ordered = sorted(items, key=lambda item: rank("presentation", item["blind_id"]))
    (review / "sheets").mkdir()
    for start in range(0, len(ordered), SHEET_ROWS):
        path = Path("sheets") / f"sheet_{start // SHEET_ROWS + 1:03}.jpg"
        rows = ordered[start:start + SHEET_ROWS]
        sheet = Image.new("RGB", SHEET_SIZE, "white")
        for slot, item in enumerate(rows):
            with Image.open(review / item["raw_rel"]) as source:
                source = source.convert("RGB")
            x, y, w, h = item["ocr_bbox_xywh"]
            visible_card(sheet, slot * 390, source, item["question"], item["blind_id"], (x, y, x + w, y + h))
            stimuli.append({"blind_id": item["blind_id"], "question": item["question"],
                            "sheet": str(path), "row": slot + 1})
        sheet.save(review / path, quality=91, subsampling=0, optimize=True)
    save(review / "stimuli.json", {"schema": 1, "items": stimuli,
        "instructions": ("Check whether the outlined word is the relevant answer-bearing field for the original question. "
                         "Accept a readable and unambiguous field. Reject a wrong field or an answer requiring context "
                         "outside this box. Record unresolved cases as uncertain. Work from these stimuli without QA "
                         "predictions, answer votes, or compared resolutions.")})


def candidate_payloads(candidates):
    columns = ["image", "image_id", "question_id", "question", "image_width", "image_height", "answers", "set_name"]
    return dict(pilot.source_values(candidates, columns))


def matching_source(candidate, source):
    keys = ("image_id", "question_id", "question", "image_width", "image_height", "answers", "set_name")
    return all(candidate[key] == source[key] for key in keys)


def prepare_review(run, candidate_manifest):
    from scripts.rres_roi_readout.operational_confirm_candidates import exclusion_registry

    review_dir = run / "review"
    if review_dir.exists():
        raise FileExistsError(f"Preserving the frozen review package: {review_dir}")
    pin = verify_freeze(candidate_manifest.parent)
    data = read(candidate_manifest)
    if data["targets_by_band"] != TARGETS:
        raise ValueError("The candidate targets differ from the registered independent panel")
    run.mkdir(parents=True, exist_ok=True)
    save(run / "stage.json", {"stage": "checking_historical_exposure", "gpu_requests": 0})
    shards = sorted(pilot.TEXT.glob("train-*.parquet"))
    registry, history = exclusion_registry(pilot.text_candidates(shards))
    before = registry.snapshot_counts()
    considered = {key: [] for key in TARGETS}
    candidates = data["items"]
    if len(candidates) != len({row["parent"] for row in candidates}):
        raise ValueError("More than one candidate for an independent parent")
    for row in candidates:
        considered[row["height_band"]].append(row)
    for key, rows in considered.items():
        positions = [row["selection_rank"] for row in rows]
        if positions != sorted(set(positions)):
            raise ValueError(f"Candidate ordering changed within {key}")
    with TemporaryDirectory(dir=run, prefix=".review-stage-") as scratch:
        review = Path(scratch) / "review"
        (review / "raw").mkdir(parents=True)
        selected, rejections = [], {}
        for band, rows in considered.items():
            misses = []
            passed = 0
            for start in range(0, len(rows), 32):
                block = rows[start:start + 32]
                payloads = candidate_payloads(block)
                for row in block:
                    source = payloads.pop((row["source_parquet"], row["source_row"]))
                    if not matching_source(row, source):
                        raise ValueError(f"Frozen official question fields changed for {row['id']}")
                    raw = source["image"]["bytes"]
                    try:
                        info = pilot.visual_identity(raw)
                    except (OSError, ValueError, Image.DecompressionBombError):
                        misses.append({"id": row["id"], "reason": "unreadable"})
                        continue
                    if reason := registry.reason(row["source_image_id"], info):
                        witness = registry.near.match(info["dhash64"], info["image_size"]) if reason == "dhash" else None
                        misses.append({"id": row["id"], "reason": reason, "dhash_match": witness})
                        continue
                    if not pilot.valid_frame(row, info):
                        misses.append({"id": row["id"], "reason": "frame"})
                        continue
                    registry.add(row["source_image_id"], info, row["parent"])
                    opaque = "RV-" + rank("opaque-id", row["parent"])[:10].upper()
                    path = Path("raw") / f"{opaque}{info['suffix']}"
                    (review / path).write_bytes(raw)
                    selected.append({**row, "blind_id": opaque, "raw_rel": str(path), "identity": info})
                    passed += 1
                    if band == "h24_64" and passed >= GUARD_REVIEW_LIMIT:
                        break
                if band == "h24_64" and passed >= GUARD_REVIEW_LIMIT:
                    break
            rejections[band] = misses
            print(f"{band}: {passed} source inputs verified; rejects {dict(Counter(x['reason'] for x in misses))}", flush=True)
        contact_sheets(review, selected)
        metadata = {"candidate_manifest": str(candidate_manifest), "candidate_manifest_sha256": sha(candidate_manifest),
                    "candidate_freeze_sha256": pin, "stimuli_sha256": sha(review / "stimuli.json"),
                    "historical_exposures": history, "before": before, "after": registry.snapshot_counts(),
                    "accepted_physical_counts": dict(Counter(x["height_band"] for x in selected)),
                    "raster_rejected": rejections, "historical_model_outcomes_accessed": False}
        save(review / "physical_audit.json", metadata)
        save(review / "private_index.json", {"items": selected})
        pinned = [entry(path, review_dir / path.relative_to(review)) for path in sorted(review.rglob("*")) if path.is_file()]
        pinned += [entry(candidate_manifest), entry(candidate_manifest.parent / "freeze.json"), entry(Path(__file__).resolve())]
        save(review / "freeze.json", {"files": pinned})
        review.rename(review_dir)
    verify_freeze(review_dir)
    save(run / "stage.json", {"stage": "awaiting_blind_review", "stimuli": str(review_dir / "stimuli.json"),
             "stimuli_sha256": sha(review_dir / "stimuli.json"), "physical_counts": metadata["accepted_physical_counts"],
             "gpu_requests": 0})
    return review_dir / "stimuli.json"


def load_decisions(path, review):
    checked = read(path)
    expected = read(review / "stimuli.json")["items"]
    ids = {row["blind_id"] for row in expected}
    verdicts = {}
    if checked["stimuli_sha256"] != sha(review / "stimuli.json") or not checked["review_method"].strip():
        raise ValueError("The blind review receipt does not identify the frozen stimuli or review method")
    for row in checked["items"]:
        key = row["blind_id"]
        if (key not in ids or key in verdicts or row["decision"] not in ("accept", "reject", "uncertain")
                or not row["reviewer"].strip() or not row["reason"].strip()):
            raise ValueError(f"Incomplete, unknown, or duplicate blind review decision: {key}")
        verdicts[key] = row
    return verdicts


def select(rows, verdicts):
    chosen, tiny_reserve, deficits = [], [], []
    for band, limit in TARGETS.items():
        passed = [row for row in rows if row["height_band"] == band
                  and verdicts.get(row["blind_id"], {}).get("decision") == "accept"]
        chosen.extend(passed[:limit])
        if band in TINY:
            tiny_reserve.extend(passed[limit:])
            deficits.extend([band] * max(0, limit - len(passed)))
        elif len(passed) < limit:
            raise ValueError(f"Outcome-blind source review has accepted only {len(passed)} of {limit} {band} rows")
    for band in deficits:
        if not tiny_reserve:
            raise ValueError("Outcome-blind source review did not provide 36 accepted parents below 12 pixels")
        candidate = min(tiny_reserve, key=lambda row: (abs(TINY.index(band) - TINY.index(row["height_band"])),
                                                     rank(f"fallback/{band}", row["parent"])))
        tiny_reserve.remove(candidate)
        chosen.append(candidate)
    # Every selected rank is compared against every earlier reviewable candidate in that height band.
    for band in TARGETS:
        last_rank = max((row["selection_rank"] for row in chosen if row["height_band"] == band), default=0)
        if (unreviewed := [row["blind_id"] for row in rows if row["height_band"] == band
                           and row["selection_rank"] <= last_rank and row["blind_id"] not in verdicts]):
            raise ValueError(f"Earlier physical candidates in {band} lack blind verdicts: {unreviewed}")
    return sorted(chosen, key=lambda row: (row["height_band"], row["selection_rank"]))


def render_inputs(output, review, rows, verdicts):
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import fetch_image, smart_resize

    renderer = frozen_renderer()
    rendered = []
    with TemporaryDirectory(dir=output, prefix=".natural-rgb-") as scratch:
        base = Path(scratch)
        renderer.RUN, renderer.SOURCE = output, base / "manifest.json"
        for row in rows:
            raw = (review / row["raw_rel"]).read_bytes()
            if sha256(raw).hexdigest() != row["identity"]["image_sha256"]:
                raise ValueError(f"Frozen source image differs for {row['id']}")
            field = {"known_roi": row["bbox_normalized_xyxy"], "ocr_bbox_xywh": row["ocr_bbox_xywh"],
                     "ocr_annotation_id": row["ocr_annotation_id"], "gold_text": row["gold"],
                     "matched_answer": row["matched_answer"], "matched_votes": row["matched_votes"]}
            natural = pilot.materialize(base, raw, row["identity"], row, field, row["geometry"],
                                        row["glyph_height_native"], row["stratum"])
            if natural["prompt"] != row["prompt"]:
                raise ValueError(f"Source question changed in the stock prompt: {row['id']}")
            shape = renderer.context_grid(natural["views"]["native"]["grid"])
            if (shape is None or list(shape[-2:]) != row["context_grid_hw"] or shape[0] != row["context_slack"]
                    or not isclose(shape[1], row["context_aspect_distortion"], abs_tol=1e-12)):
                raise ValueError(f"Frozen context allocation differs for {row['id']}")
            item = renderer.inputs(natural, row["crop_normalized_xyxy"], shape, fetch_image, smart_resize)
            native, high, low, original = (item["arms"][key] for key in ("native", "question_uniform118", "context_lowcrop", "context_sourcecrop"))
            allowance = native["actual_visual_k"] - low["actual_visual_k"]
            if (allowance != shape[0] or not 0 <= allowance <= 3 or high["actual_visual_k"] <= native["actual_visual_k"]
                    or low["grid_thw"] != original["grid_thw"] or low["views"][0] != original["views"][0]
                    or low["views"][1]["grid"] != [1, 8, 8] or not item["crop_status"]["crop_rgb_differs"]):
                raise ValueError(f"The frozen four-arm intervention is ineligible for {row['id']}")
            record = {key: row[key] for key in ("source_parquet", "source_row", "height_band", "selection_rank", "matched_votes",
                            "matched_answer", "ocr_polygon_xy", "blind_id")}
            rendered.append({**item, **record, "source_dhash64": row["identity"]["dhash64"],
                             "source_raster_sha256": row["identity"]["pixel_sha256"],
                             "source_box_review": verdicts[row["blind_id"]]})
    return rendered


def finalize(run, receipt):
    if (run / "manifest.json").exists() or (run / "images").exists():
        raise FileExistsError(f"Preserving the existing confirmation manifest: {run}")
    review = run / "review"
    review_sha = verify_freeze(review)
    audit = read(review / "physical_audit.json")
    data = read(review / "private_index.json")["items"]
    verdicts = load_decisions(receipt, review)
    rows = select(data, verdicts)
    if len(rows) != sum(TARGETS.values()) or len({row["parent"] for row in rows}) != len(rows):
        raise ValueError("The independently selected panel has the wrong count or duplicate parents")
    with TemporaryDirectory(dir=run, prefix=".inputs-stage-") as scratch:
        output = Path(scratch) / "prepared"
        output.mkdir()
        items = render_inputs(output, review, rows, verdicts)
        counts = dict(Counter(row["height_band"] for row in items))
        frozen_receipt = output / "review_receipt.json"
        shutil.copyfile(receipt, frozen_receipt)
        prep = {"candidate_manifest": audit["candidate_manifest"], "candidate_manifest_sha256": audit["candidate_manifest_sha256"],
                "candidate_freeze_sha256": audit["candidate_freeze_sha256"], "review_freeze_sha256": review_sha,
                "renderer_sha256": RENDERER_SHA, "selected_by_band": counts, "registered_targets_by_band": TARGETS,
                "known_model_outcomes_accessed": False, "topic_upsampled": sum(row["topic_upsampled"] for row in items),
                "physical_checks": str(review / "physical_audit.json"), "review_stimuli_sha256": audit["stimuli_sha256"],
                "review_receipt_sha256": sha(frozen_receipt), "review_decisions": dict(Counter(x["decision"] for x in verdicts.values()))}
        save(output / "preparation_audit.json", prep)
        save(output / "manifest.json", {"schema": 1, "study_kind": "operational_oracle_independent",
             "source_kind": "independent_TextVQA_TRAIN", "cohort": "independent_TextVQA_TRAIN",
             "outcome_exposure": "previously_unanswered_in_project", "review_receipt_sha256": prep["review_receipt_sha256"],
             "source_manifest_sha256": prep["candidate_manifest_sha256"], "source_freeze_sha256": prep["candidate_freeze_sha256"],
             "items": items, "preparation_audit": "preparation_audit.json"})
        pinned = [entry(path, run / path.relative_to(output)) for path in sorted(output.rglob("*")) if path.is_file()]
        # The accepted visual evidence and its source provenance remain readable through their original freeze.
        pinned.extend(read(review / "freeze.json")["files"])
        pinned.extend([entry(review / "freeze.json"), entry(RENDERER), entry(Path(pilot.__file__).resolve())])
        save(output / "freeze.json", {"files": pinned, "source_review_verified": True})
        for name in ("images", "review_receipt.json", "preparation_audit.json", "manifest.json", "freeze.json"):
            (output / name).rename(run / name)
    verify_freeze(run)
    save(run / "stage.json", {"stage": "independent_cpu_frozen", "parents": len(items), "height_bands": counts,
                             "manifest_sha256": sha(run / "manifest.json"), "gpu_requests": 0})
    return run / "manifest.json"


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    review = modes.add_parser("prepare-review")
    review.add_argument("--candidate-manifest", type=Path, default=CANDIDATES)
    finish = modes.add_parser("finalize")
    finish.add_argument("--review-decisions", type=Path, required=True)
    for command in (review, finish):
        command.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    if args.mode == "prepare-review":
        result = prepare_review(args.run_dir.resolve(), args.candidate_manifest.resolve(strict=True))
    else:
        result = finalize(args.run_dir.resolve(strict=True), args.review_decisions.resolve(strict=True))
    print(result, flush=True)


if __name__ == "__main__":
    main()
