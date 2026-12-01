"""Measure the pretrained patch projection response to symmetric still-image slots."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb
from safetensors import safe_open
import torch

from scripts.rres_repair.common import MODEL, ROOT, read, save, sha


SOURCE = ROOT / "Qwen_vl/outputs/rres_axis_sampling/run_20261127"
DEFAULT = ROOT / "Qwen_vl/outputs/rres_temporal_slot_probe/cpu_20261127"
SALT = "phase-cpu-mech-20261127"
PARENTS, PATCH, SIDE, RESIDUAL_CAP = 24, 14, 56, 8. / 255.
WEIGHT_KEY = "visual.patch_embed.proj.weight"


def bfloat16_round(values):
    return torch.from_numpy(np.ascontiguousarray(values)).bfloat16().float().numpy()


def summary_stats(rows, names):
    return {name: dict(zip(("p10", "median", "p90"), np.quantile(rows[name], (.1, .5, .9)).tolist()))
            for name in names}


def load_weight():
    index = MODEL / "model.safetensors.index.json"
    path = MODEL / read(index)["weight_map"][WEIGHT_KEY]
    with safe_open(str(path), framework="pt", device="cpu") as shard:
        tensor = shard.get_tensor(WEIGHT_KEY)
    if tensor.shape != (1280, 3, 2, PATCH, PATCH):
        raise ValueError("Unexpected pinned Qwen static-image patch layout")
    byte_hash = sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    weight = tensor.float().numpy()
    first, second = (weight[:, :, i].reshape(weight.shape[0], -1) for i in (0, 1))
    common, difference = first + second, first - second
    ratio = np.linalg.norm(difference, axis=1) / np.linalg.norm(common, axis=1)
    cosine = np.sum(first * second, axis=1) / (np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1))
    receipt = {"key": WEIGHT_KEY, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
               "tensor_sha256": byte_hash, "checkpoint_shard": str(path), "index_sha256": sha(index),
               "global_frobenius_ratio": float(np.linalg.norm(difference) / np.linalg.norm(common)),
               "channels": summary_stats({"difference_over_sum": ratio, "slot_cosine": cosine},
                                         ("difference_over_sum", "slot_cosine"))}
    return common, difference, receipt


def patch_rows(image):
    patches = SIDE // PATCH
    return np.ascontiguousarray(image.reshape(patches, PATCH, patches, PATCH, 3).transpose(0, 2, 4, 1, 3)
                                ).reshape(patches**2, -1)


def rms(value):
    return float(np.sqrt(np.mean(value * value)))


def test_photo(item, mean, std, common, difference):
    source = Path(item["image_path"])
    if sha(source) != item["image_sha256"]:
        raise ValueError(f"Source pixels differ from the existing manifest: {source}")
    _, height, width = item["geometry"]["uniform118"]["grid"]
    height, width = height * PATCH, width * PATCH
    with Image.open(source) as image:
        raw = to_rgb(image)
    bicubic = Image.Resampling.BICUBIC
    thumb = raw.resize((width, height), bicubic)
    higher = np.asarray(raw.resize((2 * width, height), bicubic), dtype=np.float32) / 255.
    lower = np.asarray(thumb.resize((2 * width, height), bicubic), dtype=np.float32) / 255.
    residual = .5 * ((higher[:, 1::2] - higher[:, ::2]) - (lower[:, 1::2] - lower[:, ::2]))
    rgb = np.asarray(thumb, dtype=np.float32) / 255.
    top, left = (height // (2 * PATCH) - 1) * PATCH, (width // (2 * PATCH) - 1) * PATCH
    image_slice = np.s_[top:top + SIDE, left:left + SIDE]
    rgb, residual = rgb[image_slice], residual[image_slice]
    available = np.minimum(RESIDUAL_CAP, np.minimum(rgb, 1 - rgb))
    residual = np.clip(residual, -available, available)

    stock = bfloat16_round((rgb - mean) / std)
    offset = residual / std
    positive, negative = bfloat16_round(stock + offset), bfloat16_round(stock - offset)
    nonidentical = positive != negative
    symmetric = positive + negative == 2 * stock
    positive, negative = np.where(symmetric, positive, stock), np.where(symmetric, negative, stock)
    if not np.array_equal(positive + negative, 2 * stock):
        raise ValueError("BF16 slot pair changed the stock midpoint")
    lower_bound, upper_bound = bfloat16_round(-mean / std), bfloat16_round((1 - mean) / std)
    outside = ((positive < lower_bound) | (positive > upper_bound)
               | (negative < lower_bound) | (negative > upper_bound))
    before = patch_rows(stock) @ common.T
    delta = patch_rows((positive - negative) / 2) @ difference.T
    cast_delta = bfloat16_round(before + delta) - bfloat16_round(before)
    return {"id": item["id"], "parent": item["parent"], "source_sha256": item["image_sha256"],
            "stock_image_wh": [width, height], "local_fixture_box": [left, top, left + SIDE, top + SIDE],
            "symmetric_share_of_nonidentical": float(np.count_nonzero(nonidentical & symmetric)
                                                      / max(1, np.count_nonzero(nonidentical))),
            "fp32_delta_over_stock_rms": rms(delta) / rms(before),
            "bf16_output_delta_over_stock_rms": rms(cast_delta) / rms(before),
            "changed_bf16_output_share": float(np.count_nonzero(cast_delta) / cast_delta.size),
            "mean_absolute_residual_intensity": float(np.mean(np.abs(residual)) * 255.),
            "bf16_pairs_outside_representable_rgb_range": int(np.count_nonzero(outside))}


def run(output):
    manifest = SOURCE / "data/manifest.json"
    preprocessor_path = MODEL / "preprocessor_config.json"
    preprocessor = read(preprocessor_path)
    mean, std = (np.array(preprocessor[field], dtype=np.float32) for field in ("image_mean", "image_std"))
    old_dev = (item for item in read(manifest)["items"] if item["role"] == "dev")
    items = sorted(old_dev, key=lambda item: sha256(f"{SALT}/{item['id']}".encode()).digest())[:PARENTS]
    if len(items) != PARENTS:
        raise ValueError("The exposed source roster changed")
    common, difference, weight_receipt = load_weight()
    rows = [test_photo(item, mean, std, common, difference) for item in items]
    fields = ("symmetric_share_of_nonidentical", "fp32_delta_over_stock_rms", "bf16_output_delta_over_stock_rms",
              "changed_bf16_output_share", "mean_absolute_residual_intensity", "bf16_pairs_outside_representable_rgb_range")
    result = {"n": len(rows), "salt": SALT, "context_exact_at_patch_input": True, "local_fixture_px": SIDE,
              "per_channel_intensity_residual_cap": RESIDUAL_CAP, "weight": weight_receipt,
              "actual_image_stats": summary_stats({key: [row[key] for row in rows] for key in fields}, fields),
              "total_bf16_pair_range_violations": sum(row["bf16_pairs_outside_representable_rgb_range"] for row in rows),
              "source_scope": "prior exposed axis development images, no votes or QA outputs accessed",
              "source_manifest_sha256": sha(manifest), "source_freeze_sha256": sha(SOURCE / "freeze.json"),
              "preprocessor_sha256": sha(preprocessor_path), "method_sha256": sha(__file__),
              "vision_blocks_evaluated": 0, "window_aggregation_evaluated": False, "qa_generations": 0}
    output.mkdir(parents=True, exist_ok=False)
    save(output / "rows.json", rows)
    save(output / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    print(json.dumps(run(parser.parse_args().output.resolve()), indent=2, ensure_ascii=False))
