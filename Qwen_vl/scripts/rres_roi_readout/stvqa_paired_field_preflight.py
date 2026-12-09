"""Replay all paired-field inputs through the stock CPU processor."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

from PIL import Image

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.operational_worker import inside
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


CROPS = ("context_lowcrop", "only_a", "only_b", "both")
ARMS = (*dual.ARMS[:2], *CROPS)


def prepare(prep, rasters):
    expected = {path.name: verify_freeze(path) for path in (prep, rasters)}
    manifest, report = prep / "manifest.json", rasters / "report.json"
    data = read(report)
    if data["input_manifest_sha256"] != sha(manifest) or data["input_freeze_sha256"] != expected[prep.name]:
        raise ValueError("The rendered inputs come from a different parent manifest")
    photos = dual.load_manifest(manifest)
    prepared = {}
    for row in data["parents"]:
        if row["status"] != "rendered":
            continue
        photo = photos[row["id"]]
        if row["parent"] != photo["parent"] or row["field_pair_layout"] != photo["field_pair_layout"]:
            raise ValueError(f"Parent identity or layout changed at {photo['id']}")
        native, uniform, low = (photo["arms"][arm] for arm in ARMS[:3])
        structure = low["views"][1]
        arms = dict(zip(ARMS[:3], (native, uniform, low), strict=True))
        for arm in CROPS[1:]:
            stamp = row["views"][arm]
            raster = inside(rasters, stamp["path"])
            if stamp["wh"] != structure["wh"] or sha(raster) != stamp["sha256"]:
                raise ValueError(f"Frozen intervention changed at {photo['id']}/{arm}")
            arms[arm] = {**low, "views": [low["views"][0], {**structure, **stamp, "path": str(raster)}]}
        prepared[row["id"]] = {**photo, "arms": arms}
    if len(prepared) != data["qualified"] or len(prepared) < 16:
        raise ValueError("The compiled six-arm input requires at least 16 qualified parents")
    return prepared, expected


def raster_pair(prep, item, arm):
    views = item["arms"][arm]["views"]
    images = []
    for view in views:
        path = Path(view["path"])
        if not path.is_absolute():
            path = inside(prep, path)
        with Image.open(path) as raster:
            images.append(raster.copy())
    return images


def verify_inputs(requests):
    first, second = requests.values()
    equal_vision = (*dual.VISUAL, "view_rgb_sha256", *dual.PACKED)
    for arm in ARMS:
        if (any(first[arm][key] != second[arm][key] for key in equal_vision)
                or any(first[arm][key] == second[arm][key] for key in dual.TEXT[:2])):
            raise ValueError(f"Changing the question did not preserve identical vision for {arm}")
    for rows in requests.values():
        baseline = rows[CROPS[0]]
        for arm in CROPS[1:]:
            row = rows[arm]
            if (any(row[key] != baseline[key] for key in (*dual.VISUAL, *dual.TEXT, dual.PACKED[0]))
                    or row["view_rgb_sha256"][0] != baseline["view_rgb_sha256"][0]):
                raise ValueError(f"Frozen text/layout or context RGB changed across source conditions at {arm}")
        if len({rows[arm][dual.PACKED[1]] for arm in CROPS}) != len(CROPS):
            raise ValueError("The two independent pixel interventions must yield four distinct local tensors")


def run(prep, rasters, output):
    photos, pins = prepare(prep, rasters)
    processor = load_cpu_processor(MODEL, UPSTREAM)
    import torch
    from qwen_vl_utils.vision_process import fetch_image
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    config = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    load_pair = partial(raster_pair, prep)
    resolved = {}
    for photo in photos.values():
        requests = {}
        for item in dual.question_items(photo):
            requests[item["id"]] = {
                arm: dual.cpu_arm(item, arm, processor, config, Qwen2_5_VLModel, torch, fetch_image,
                                  pair_loader=load_pair if arm in CROPS else None)
                for arm in ARMS
            }
        verify_inputs(requests)
        resolved.update(requests)
    output.mkdir(parents=True, exist_ok=False)
    report = output / "report.json"
    save(report, {"stage": "exact_cpu_processor_replay", "parents": len(photos), "questions": len(resolved),
                  "rgb_replays": len(resolved) * len(ARMS), "packed_replays": len(resolved) * len(ARMS),
                  "source_freezes": pins, "arms": ARMS, "gpu_requests": 0, "resolved_questions": resolved})
    files = [report, Path(__file__).resolve(), Path(dual.__file__).resolve(), prep / "freeze.json", rasters / "freeze.json"]
    save(output / "freeze.json", {"files": [bind(path) for path in files]})
    print(verify_freeze(output), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("prep-dir", "raster-dir", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    run(args.prep_dir.resolve(strict=True), args.raster_dir.resolve(strict=True), args.output.resolve())
