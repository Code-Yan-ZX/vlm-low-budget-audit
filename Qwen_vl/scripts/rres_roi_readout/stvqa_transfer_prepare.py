"""Materialize original COCO photographs for the fixed-rank ST-VQA transfer."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import math
import shutil
import sys
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import Request, urlopen

from PIL import Image

from scripts.rres_natural_readout import data as pilot
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_prepare as review_tools
from scripts.rres_roi_readout import vizwiz_transfer_pregate as geometry_tools
from scripts.rres_roi_readout import vizwiz_transfer_prepare as shared


BUCKET = geometry_tools.OUTPUT.parent
METADATA = BUCKET / "cpu_stvqa_transfer_candidates_20261202"
OUTPUT = BUCKET / "cpu_stvqa_transfer_20261202"
SOURCE_KIND = "independent_STVQA_COCO_Text_TRAIN"
BANDS = {"h00_06": 12, "h06_09": 12, "h09_12": 12, "h12_24": 12, "h24_64": 16}
MAX_BYTES = 8_000_000
PARALLEL = 12


def source_image(item):
    name = item["source_file_name"]
    expected = f"COCO_train2014_{int(item['coco_id']):012d}.jpg"
    url = item["source_url"]
    if name != expected or url != f"http://images.cocodataset.org/train2014/{name}":
        raise ValueError(f"The frozen row does not attest the official original image: {item['id']}")
    request = Request(url, headers={"Accept-Encoding": "identity"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=23) as response:
                length = int(response.headers.get("Content-Length", "0"))
                if (response.status != 200 or response.geturl() != url or response.headers.get_content_type() != "image/jpeg"
                        or response.headers.get("Content-Encoding", "identity") != "identity" or not 0 < length <= MAX_BYTES):
                    raise ValueError("Unexpected official image response identity or encoded length")
                payload = response.read(length + 1)
                receipt = {"source": url, "status": response.status, "etag": response.headers.get("ETag"),
                           "last_modified": response.headers.get("Last-Modified"), "encoded_bytes": len(payload),
                           "content_type": response.headers.get_content_type(), "encoded_sha256": sha256(payload).hexdigest(),
                           "attempts": attempt + 1}
            if length != len(payload) or not payload.startswith(b"\xff\xd8\xff"):
                raise ValueError("COCO encoded JPEG is truncated or has a different format")
            return payload, receipt
        except (OSError, URLError, TimeoutError, ValueError) as error:
            if attempt:
                return None, {"error": f"{type(error).__name__}: {error}", "source": url}
    raise AssertionError("Unreachable bounded source read")


def adapt_geometry(item):
    geo = item["geometry"]
    rows, cols = item["context_grid_hw"]
    x, y, w, h = item["ocr_bbox_xywh"]
    return {**item, "image_wh": item["source_wh"], "polygon_bounds_xyxy": [x, y, x + w, y + h],
            "source_image_id": item["source_file_name"], "source_image_integer_id": item["source_image_id"],
            "dataset": "STVQA_COCO_TRAIN",
            "native_grounding_height_px": item["glyph_height_native"],
            "native": {"grid_thw": geo["A_grid"], "requested_pixels": geo["A_pixels"]},
            "uniform118": {"grid_thw": geo["C_grid"], "requested_pixels": geo["C_pixels"]},
            "matched_pair": {"context_grid_thw": [1, 2 * rows, 2 * cols], "crop_grid_thw": [1, 8, 8],
                "slots_below_native": item["context_slack"], "context_aspect_distortion": item["context_aspect_distortion"]}}


def stage_band(out, band, items, pending, cap, registry, renderer, functions, fetch_image, metadata_pin):
    dest = out / "review" / band
    if dest.exists():
        raise FileExistsError(f"Preserving the first frozen review package {dest}")
    with TemporaryDirectory(dir=out, prefix=f".stvqa-{band}-") as scratch:
        stage = Path(scratch) / band
        stage.mkdir()
        rows, excluded = [], []
        for item in items:
            payload, receipt = pending[item["id"]].result()
            if payload is None:
                excluded.append({"id": item["id"], "rank": item["selection_rank"], "reason": receipt["error"]})
                continue
            try:
                info = pilot.visual_identity(payload)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                excluded.append({"id": item["id"], "rank": item["selection_rank"], "reason": str(error)})
                continue
            reason = registry.reason(item["parent"], info)
            if reason is None and (info["image_format"] != "JPEG" or info["image_size"] != item["source_wh"]):
                reason = "official_frame_mismatch"
            if reason:
                excluded.append({"id": item["id"], "rank": item["selection_rank"], "reason": reason})
                continue
            adjusted = adapt_geometry(item)
            rendered = geometry_tools.mockups(stage, adjusted, payload, renderer, functions)
            decision = bool(functions["question_hints"](item["question"])["text_readout"])
            output = shared.full_row(stage, adjusted, receipt, rendered, info, renderer, fetch_image)
            if output["prompt"] != item["prompt"] or not 220 <= math.prod(adjusted["native"]["grid_thw"]) // 4 <= 300:
                raise ValueError(f"The original question or stock visual budget differs for {item['id']}")
            rows.append({**output, "blind_id": "ST-" + review_tools.rank("stvqa-opaque", item["parent"])[:10].upper(),
                         "height_band": band, "previous_question_rule_triggers": decision})
            registry.add(item["parent"], info, item["id"])
            if len(rows) == cap:
                break
        review_tools.contact_sheets(stage, rows)
        save(stage / "private_index.json", {"items": rows})
        save(stage / "physical_audit.json", {"band": band, "source_candidate_freeze_sha256": metadata_pin,
             "image_candidates": len(items), "physical_passes": len(rows), "maximum_prepared": cap,
             "excluded": excluded, "last_staged_rank": rows[-1]["selection_rank"] if rows else None,
             "model_outcomes_used": False, "gpu_requests": 0})
        entries = [review_tools.entry(path, dest / path.relative_to(stage)) for path in sorted(stage.rglob("*")) if path.is_file()]
        entries += [review_tools.entry(path) for path in (METADATA / "freeze.json", review_tools.RENDERER,
                    *(Path(module.__file__).resolve() for module in (sys.modules[__name__], shared, review_tools, geometry_tools)))]
        save(stage / "freeze.json", {"files": entries})
        stage.rename(dest)
    digest = verify_freeze(dest)
    print(f"{band}: {len(rows)} photos, {len(excluded)} excluded. Public: {dest / 'stimuli.json'}", flush=True)
    return {"physical_passes": len(rows), "excluded": len(excluded), "freeze_sha256": digest,
            "stimuli_sha256": sha(dest / "stimuli.json"), "target": BANDS[band]}


def prepare(out):
    if out.exists():
        raise FileExistsError(f"Preserving existing ST-VQA transfer data: {out}")
    pin = verify_freeze(METADATA)
    document = read(METADATA / "manifest.json")
    if document["targets_by_band"] != BANDS:
        raise ValueError("The candidate panel differs from the registered five-bin comparison")
    items = document["items"]
    grouped = {band: [item for item in items if item["height_band"] == band] for band in BANDS}
    if len(items) != len({item["parent"] for item in items}) or sum(map(len, grouped.values())) != len(items):
        raise ValueError("The metadata did not fix one unique question per photo")
    out.mkdir(parents=True)
    (out / "review").mkdir()
    state = {"stage": "physical_review_staging", "gpu_requests": 0, "bands": {}}
    save(out / "stage.json", state)
    with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
        registry, historical = geometry_tools.historical_registry()
        before = registry.snapshot_counts()
        renderer, functions = review_tools.frozen_renderer(), geometry_tools.load_functions()
        sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
        from qwen_vl_utils import fetch_image

        for band, rows in grouped.items():
            ordered = sorted(rows, key=lambda row: row["selection_rank"])
            cap = document["review_caps_by_band"][band]
            # Queue only the number of registered review positions plus reserves available here.
            pending = {row["id"]: pool.submit(source_image, row) for row in ordered}
            state["bands"][band] = stage_band(out, band, ordered, pending, cap, registry, renderer, functions, fetch_image, pin)
            for future in pending.values():
                future.cancel()
            save(out / "stage.json", state)
    save(out / "physical_registry.json", {"before": before, "after": registry.snapshot_counts(), "historical": historical,
         "candidate_manifest_sha256": sha(METADATA / "manifest.json"), "candidate_freeze_sha256": pin, "gpu_requests": 0})
    state["stage"] = "awaiting_blind_referent_review"
    save(out / "stage.json", state)


def finalize(out, reviews):
    if any((out / name).exists() for name in ("images", "manifest.json", "freeze.json")):
        raise FileExistsError(f"Preserving an existing fixed-input experiment at {out}")
    registry = read(out / "physical_registry.json")
    receipts, selected, pins = {}, [], {}
    for band, target in BANDS.items():
        folder = out / "review" / band
        pin = verify_freeze(folder)
        file = reviews / f"{band}.json"
        decisions = review_tools.load_decisions(file, folder)
        rows = read(folder / "private_index.json")["items"]
        passing = []
        for row in rows:
            verdict = decisions.get(row["blind_id"])
            if verdict is None:
                raise ValueError(f"Earlier reviewed position missing in {band} at rank {row['selection_rank']}")
            if verdict["decision"] == "accept":
                passing.append({**row, "source_box_review": verdict})
            if len(passing) == target:
                break
        if len(passing) != target:
            raise ValueError(f"The blind screen supplied {len(passing)} of {target} required {band} photos")
        sources = read(folder / "stimuli.json")["items"]
        receipts[band] = {"review_freeze_sha256": pin, "source_receipt_sha256": sha(file),
                          "sources": [decisions[row["blind_id"]] for row in sources if row["blind_id"] in decisions],
                          "last_admitted_rank": passing[-1]["selection_rank"]}
        selected.extend(passing)
        for entry in read(folder / "freeze.json")["files"] + [review_tools.entry(file), review_tools.entry(folder / "freeze.json")]:
            pins[entry["path"]] = entry
    if len(selected) != 64 or len({row["parent"] for row in selected}) != 64:
        raise ValueError("The finalized transfer panel must contain 64 distinct source photos")
    with TemporaryDirectory(dir=out, prefix=".stvqa-final-") as scratch:
        stage = Path(scratch)
        for item in selected:
            directory = Path(item["raw"]["path"]).parent
            shutil.copytree(out / "review" / item["height_band"] / directory, stage / directory)
        receipt = stage / "review_receipt.json"
        save(receipt, {"bias_scope": "outcome-blind visual source-field review", "by_band": receipts})
        receipt_sha = sha(receipt)
        save(stage / "manifest.json", {"schema": 1, "source_kind": SOURCE_KIND, "cohort": SOURCE_KIND,
              "outcome_exposure": "previously_unanswered_in_project", "target_by_band": BANDS,
              "uniform_baseline_unconditional": True, "review_receipt_sha256": receipt_sha,
              "source_manifest_sha256": registry["candidate_manifest_sha256"],
              "source_freeze_sha256": registry["candidate_freeze_sha256"], "items": selected})
        save(stage / "preparation_audit.json", {"selected_count": len(selected), "review_receipt_sha256": receipt_sha,
             "counts_by_band": dict(Counter(row["height_band"] for row in selected)),
             "last_admitted_rank_by_band": {name: data["last_admitted_rank"] for name, data in receipts.items()},
             "model_outcomes_used": False, "gpu_requests": 0})
        for path in sorted(stage.rglob("*")):
            if path.is_file():
                entry = review_tools.entry(path, out / path.relative_to(stage))
                pins[entry["path"]] = entry
        pins[str(out / "physical_registry.json")] = review_tools.entry(out / "physical_registry.json")
        save(stage / "freeze.json", {"files": list(pins.values()), "source_review_verified": True})
        for name in ("images", "manifest.json", "review_receipt.json", "preparation_audit.json", "freeze.json"):
            (stage / name).rename(out / name)
    freeze = verify_freeze(out)
    save(out / "stage.json", {"stage": "cpu_64_parent_external_input_frozen", "parents": 64,
                             "review_receipt_sha256": receipt_sha, "freeze_sha256": freeze, "gpu_requests": 0})
    return out / "manifest.json"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prepare_cmd, final_cmd = modes.add_parser("prepare"), modes.add_parser("finalize")
    for command in (prepare_cmd, final_cmd):
        command.add_argument("--output", type=Path, default=OUTPUT)
    final_cmd.add_argument("--reviews", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.output.resolve())
    else:
        print(finalize(args.output.resolve(), args.reviews.resolve(strict=True)), flush=True)
