"""Build single-field source restorations on a frozen shared ST-VQA crop."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.estvqa_receiver_ocr_pregate import write_view
from scripts.rres_roi_readout.operational_worker import inside
from scripts.rres_roi_readout.stvqa_dual_union_worker import load_manifest
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


TRANSITION_PX = 1.


def word_mask(box, crop):
    x, y, w, h = box
    left, top, right, bottom = crop["source_box"]
    fit_x, fit_y = crop["crop_fit_wh"]
    start_x, start_y = crop["crop_origin_xy"]
    x0, x1 = ((edge - left) * fit_x / (right - left) + start_x for edge in (x, x + w))
    y0, y1 = ((edge - top) * fit_y / (bottom - top) + start_y for edge in (y, y + h))
    center = np.arange(112, dtype=float) + .5
    dx = np.maximum(x0 - center, center - x1)
    dy = np.maximum(y0 - center, center - y1)
    alpha = np.clip(1. - np.maximum(dy[:, None], dx[None, :]) / TRANSITION_PX, 0., 1.)
    on_content = ((center[:, None] >= start_y) & (center[:, None] < start_y + fit_y)
                  & (center[None, :] >= start_x) & (center[None, :] < start_x + fit_x))
    return alpha * on_content


def restore(low, original, mask_a, mask_b):
    support_a, support_b = mask_a > 0, mask_b > 0
    if (support_a & support_b).any():
        raise ValueError("field_transition_support_overlaps")
    delta = original.astype(float) - low
    restore_a = np.rint(delta * mask_a[:, :, None]).astype(np.int16)
    restore_b = np.rint(delta * mask_b[:, :, None]).astype(np.int16)
    if not restore_a.any() or not restore_b.any():
        raise ValueError("a_field_has_no_source_pixel_difference")
    return {"only_a": (low + restore_a).astype(np.uint8), "only_b": (low + restore_b).astype(np.uint8),
            "both": (low + restore_a + restore_b).astype(np.uint8)}


def arrays(photo, prep):
    rasters = []
    for arm in ("context_lowcrop", "context_sourcecrop"):
        spec = photo["arms"][arm]["views"][1]
        with Image.open(inside(prep, spec["path"])) as image:
            rasters.append(np.asarray(image))
    return tuple(rasters)


def run(prep, output):
    parent_freeze = verify_freeze(prep)
    manifest = prep / "manifest.json"
    photos = load_manifest(manifest)
    if len(photos) != 22:
        raise ValueError("Expected all 22 outcome-blind parents from the two frozen review windows")
    output.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__).resolve(), manifest, prep / "freeze.json"]
    cases = []
    for uid, photo in photos.items():
        low, original = arrays(photo, prep)
        masks = [word_mask(question["ocr_bbox_xywh"], photo["crop_status"]) for question in photo["questions"]]
        row = {"id": uid, "parent": photo["parent"], "field_pair_layout": photo["field_pair_layout"]}
        cases.append(row)
        try:
            interventions = restore(low, original, *masks)
        except ValueError as issue:
            row.update(status="excluded_before_model", reason=str(issue))
            continue
        support = [mask > 0 for mask in masks]
        expected = (support[0], support[1], support[0] | support[1])
        if any(not np.array_equal(image[~region], low[~region])
               for image, region in zip(interventions.values(), expected, strict=True)):
            raise AssertionError(f"An intervention changed pixels outside its field at {uid}")
        views = {}
        for name, image in interventions.items():
            path = output / "views" / uid / f"{name}.png"
            views[name] = write_view(path, Image.fromarray(image), output)
            files.append(path)
        row.update(status="rendered", views=views, mask_support_pixels=[int(region.sum()) for region in support],
                   changed_pixels={name: int((image != low).any(axis=2).sum()) for name, image in interventions.items()})
    report = output / "report.json"
    save(report, {"scope": "CPU-only selective restoration witness", "input_freeze_sha256": parent_freeze,
                  "input_manifest_sha256": sha(manifest), "transition_px": TRANSITION_PX, "gpu_requests": 0,
                  "qualified": sum(row["status"] == "rendered" for row in cases), "parents": cases})
    save(output / "freeze.json", {"files": [bind(path) for path in [report, *files]]})
    print(verify_freeze(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prep-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.prep_dir.resolve(strict=True), args.output.resolve())
