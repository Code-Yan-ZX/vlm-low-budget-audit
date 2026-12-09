"""Audit exact source partitions and freeze CPU OCR for three exposed word cases."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
from PIL import __version__ as pillow_version

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import stroke_filter_ocr as prior
from scripts.rres_roi_readout import stvqa_receiver_ocr_witness as witness
from scripts.rres_roi_readout.low_crop_stability_replay import recognizer


LOW = "context_lowcrop"
SOURCE = "context_sourcecrop"
INSIDE = {0: "stroke_restore", **{r: f"source_inside_r{r}" for r in (1, 2, 4)}}
OUTSIDE = {0: "stroke_blur", **{r: f"source_outside_r{r}" for r in (1, 2, 4)}}
NEAR, CORE_AND_FAR = "source_only_near_r4", "source_core_and_far_r4"
ANCHORS = (LOW, SOURCE, OUTSIDE[0], INSIDE[0])
ARMS = (*ANCHORS, *(arm for r in (1, 2, 4) for arm in (INSIDE[r], OUTSIDE[r])), NEAR, CORE_AND_FAR)
REGIONS = ("tight_target", "dilated_target_r4")
EXPOSURE = "selected_previously_observed_natural_repair_witnesses"


def mask_for(box):
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= 112 and 0 <= y0 < y1 <= 112):
        raise ValueError(f"Invalid receiver rectangle {box}")
    mask = np.zeros((112, 112), dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def partitions(item):
    uid = item["id"]
    x0, y0, x1, y1 = item["stroke_filter"]["content_bounds_xyxy"]
    l, t, r, b = core = item["stroke_filter"]["target_roi_xyxy"]
    real_content = mask_for((x0, y0, x1, y1))
    if np.any(mask_for(core) & ~real_content):
        raise ValueError(f"Target extends outside real content at {uid}")
    declared = item["stroke_ring"]["dilation_roi_xyxy"]
    boxes = {radius: [max(x0, l - radius), max(y0, t - radius), min(x1, r + radius), min(y1, b + radius)]
             for radius in INSIDE}
    if {str(radius): box for radius, box in boxes.items()} != declared:
        raise ValueError(f"Dilation coordinates differ from exact receiver expansions at {uid}")
    inside = {radius: mask_for(box) for radius, box in boxes.items()}
    target_label = str(item["ocr_annotation_id"])
    for word in item["stroke_filter"]["projected_protected_words"]:
        if str(word["id"]) != target_label and np.any(mask_for(word["protected_roi_xyxy"]) & inside[4]):
            raise ValueError(f"Word guard intersects another projected annotation at {uid}")
    annulus = inside[4] & ~inside[0]
    masks = {LOW: np.zeros_like(real_content), SOURCE: real_content, NEAR: annulus,
             CORE_AND_FAR: real_content & ~annulus}
    for radius, mask in inside.items():
        masks[INSIDE[radius]] = mask
        masks[OUTSIDE[radius]] = real_content & ~mask
    return real_content, masks, boxes


def audit_pixels(item, paths, rasters, real_content, masks):
    delta = rasters[SOURCE].astype(np.int32) - rasters[LOW].astype(np.int32)
    energy = np.sum(delta * delta, axis=2, dtype=np.int64)
    changed = energy > 0
    condition = {}
    if not np.any(changed):
        raise ValueError(f"Identical frozen low and source receivers at {item['id']}")
    for arm, mask in masks.items():
        a = rasters[arm]
        if (not np.array_equal(a[mask], rasters[SOURCE][mask])
                or not np.array_equal(a[~mask], rasters[LOW][~mask])
                or np.any(a[~real_content] != witness.GRAY)):
            raise ValueError(f"Wrong source lineage at {item['id']}/{arm}: {paths[arm]}")
        condition[arm] = {"donor_pixels": int(mask.sum()), "changed_vs_low_pixels": int((mask & changed).sum()),
                          "source_low_squared_rgb_energy": int(energy[mask].sum())}
    return condition


def predict(items, registered, prep, session, files):
    predictions = []
    for item in items:
        uid = item["id"]
        old = registered[uid]
        if (set(item["arms"]) != set(ARMS)
                or any(item[k] != old[k] for k in ("parent", "stroke_filter", "crop_status", "ocr_annotation_id"))):
            raise ValueError(f"Frozen crop geometry or ancestry changed at {uid}")
        for arm in ANCHORS:
            view = item["arms"][arm]["views"][1]
            prior_view = old["arms"][arm]["views"][1]
            if any(view[key] != prior_view[key] for key in ("sha256", "rgb_sha256", "wh", "grid")):
                raise ValueError(f"Historical anchor bytes or grid changed at {uid}/{arm}")
        real, masks, boxes = partitions(item)
        regions = {"tight_target": prior.boxes(item)["tight_target"], "dilated_target_r4": boxes[4]}
        rasters, paths, views, repeat = {}, {}, {}, {}
        for arm in ARMS:
            view = item["arms"][arm]["views"][1]
            image, path = prior.open_crop(view, prep)
            files.add(path)
            rasters[arm], paths[arm] = np.asarray(image), path
            observed = {"receiver_rgb_sha256": view["rgb_sha256"]}
            for region, box in regions.items():
                crop = image.crop(box)
                rgb_sha = sha256(crop.tobytes()).hexdigest()
                prediction = witness.transcribe(*session, crop)
                key = (crop.size, rgb_sha)
                if repeat.setdefault(key, prediction) != prediction:
                    raise ValueError(f"Identical OCR crop bytes did not replay at {uid}/{region}/{arm}")
                observed[region] = {**prediction, "region_rgb_sha256": rgb_sha}
            views[arm] = observed
        pixels = audit_pixels(item, paths, rasters, real, masks)
        predictions.append({"id": uid, "parent": item["parent"], "regions_xyxy": regions,
                            "pixel_audit": pixels, "views": views})
    return predictions


def score(items, predictions):
    rows = []
    for item, observed in zip(items, predictions, strict=True):
        gold = witness.normalize(item["gold"])
        if item["id"] != observed["id"] or not any(char.isalnum() for char in gold):
            raise ValueError(f"OCR and normalized text roster disagree at {item['id']}")
        exact = {region: {arm: observed["views"][arm][region]["normalized_text"] == gold for arm in ARMS}
                 for region in REGIONS}
        rows.append({"id": item["id"], "parent": item["parent"], "reference": item["gold"], "exact": exact})
    return {"parents": len(rows), "rows": rows,
            "exact_counts": {region: {arm: sum(row["exact"][region][arm] for row in rows) for arm in ARMS}
                             for region in REGIONS}}


def run(prep, output):
    if output.exists():
        raise FileExistsError(f"Preserving existing OCR evidence: {output}")
    manifest = prep / "manifest.json"
    prep_digest = verify_freeze(prep)
    panel = read(manifest)
    prior_manifest = Path(panel["source_manifest_path"]).resolve(strict=True)
    items = panel["items"]
    if (panel["outcome_exposure"] != EXPOSURE or len(items) != 3
            or len({item["id"] for item in items}) != 3 or len({item["parent"] for item in items}) != 3
            or panel["source_manifest_sha256"] != sha(prior_manifest)
            or panel["source_freeze_sha256"] != verify_freeze(prior_manifest.parent)):
        raise ValueError("Expected the three frozen, exposed reciprocal-repair witnesses")
    model = prior.READER / "en_PP-OCRv4_rec_mobile.onnx"
    recognizer_protocol = prior.READER / "protocol.json"
    decoder = Path(witness.__file__)
    if (sha(model) != witness.MODEL_SHA
            or read(recognizer_protocol)["prediction_script_sha256"] != sha(decoder)):
        raise ValueError("Fixed PP-OCRv4 recognition or decoder has changed")
    session = recognizer(model)
    files = {manifest, prep / "freeze.json", prior_manifest, prior_manifest.parent / "freeze.json",
             model, recognizer_protocol, decoder, Path(prior.__file__), Path(recognizer.__code__.co_filename)}
    observed = predict(items, {row["id"]: row for row in read(prior_manifest)["items"]}, prep, session, files)
    with TemporaryDirectory(dir=output.parent, prefix=".stroke-ring-ocr-") as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        copy2(__file__, bundle / Path(__file__).name)
        predictions = bundle / "predictions.json"
        save(predictions, {"scope": EXPOSURE, "prep_manifest_sha256": sha(manifest), "prep_freeze_sha256": prep_digest,
                           "recognizer_sha256": sha(model), "provider": session[0].get_providers(),
                           "versions": {"numpy": np.__version__, "pillow": pillow_version},
                           "arms": list(ARMS), "regions": list(REGIONS), "gpu_requests": 0,
                           "ocr_requests": len(items) * len(ARMS) * len(REGIONS), "rows": observed})
        result = {"prediction_sha256": sha(predictions), **score(items, observed)}
        save(bundle / "report.json", result)
        local = [{**witness.bind(path), "path": str(output / path.name)} for path in sorted(bundle.iterdir())]
        save(bundle / "freeze.json", {"files": local + [witness.bind(path) for path in sorted(files)]})
        bundle.rename(output)
    print({"freeze_sha256": verify_freeze(output), "parents": result["parents"],
           "exact_counts": result["exact_counts"]}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--ocr-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.prep_dir.resolve(strict=True), args.ocr_dir.resolve())
