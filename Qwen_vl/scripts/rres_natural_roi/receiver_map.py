"""Verify the exact nested 4×4 and 8×8 post-merger crop lattices."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.rres_merger_crossover.transport import merger_shape, nearest_centers
from scripts.rres_repair.common import read, save, sha, verify_freeze


def nested_groups(small, large):
    sh, sw = merger_shape(small)
    lh, lw = merger_shape(large)
    if (lh, lw) != (2 * sh, 2 * sw):
        raise ValueError("Expected every coarse cell to cover exactly a 2×2 group")
    forward = nearest_centers(small, large)
    backward = nearest_centers(large, small)
    groups = [[(2 * y + dy) * lw + 2 * x + dx for dy in (0, 1) for dx in (0, 1)]
              for y in range(sh) for x in range(sw)]
    if Counter(forward) != {p: 4 for p in range(sh * sw)} or any(
        backward[i] not in members or any(forward[j] != i for j in members) for i, members in enumerate(groups)
    ):
        raise ValueError("Nearest indices do not respect the exact nested physical supports")
    return forward, backward, groups


def audit(manifest, output):
    import torch

    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    freeze_sha = verify_freeze(manifest.parent)
    items = read(manifest)["items"]
    small, large = [1, 8, 8], [1, 16, 16]
    for item in items:
        for source in ("low", "source"):
            lo, hi = (item["views"][f"{source}{k}"] for k in (16, 64))
            if (lo["grid"], hi["grid"], lo["wh"], hi["wh"]) != (small, large, [112] * 2, [224] * 2):
                raise ValueError(f"Grid or materialized raster differs for {item['id']}/{source}")
        for name in ("offset_xy", "content_wh"):
            if [2 * n for n in item["letterbox"]["16"][name]] != item["letterbox"]["64"][name]:
                raise ValueError(f"Letterboxed geometry differs for {item['id']}")
    forward, backward, groups = nested_groups(small, large)
    rng = torch.Generator(device="cpu").manual_seed(20261202)
    values = torch.randn((16, 3584), generator=rng).to(torch.bfloat16)
    repeated = values[forward]
    mean_replayed = repeated[torch.tensor(groups)].float().mean(dim=1).to(values.dtype)
    if not torch.equal(repeated[backward], values) or not torch.equal(mean_replayed, values) or torch.cuda.is_initialized():
        raise ValueError("Expected exact nearest and area-average BF16 round trips on CPU")
    report = {"manifest_sha256": sha(manifest), "preparation_freeze_sha256": freeze_sha, "parents": len(items),
              "view_arms": ["low16", "low64"], "merged_small_grid": [4, 4], "merged_large_grid": [8, 8],
              "small_donors_at_large_slots": forward, "large_nearest_donors_at_small_slots": backward,
              "large_members_per_small_cell": groups, "bf16_nearest_roundtrip_exact": True,
              "bf16_mean_roundtrip_exact": True, "scope": "geometry and numerical operator check only", "gpu_requests": 0}
    save(output, report)
    print(f"Aligned 4×4 and 8×8 across {len(items)} natural crops", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.manifest.resolve(strict=True), args.output.resolve())
