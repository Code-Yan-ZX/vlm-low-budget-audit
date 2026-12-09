"""Check which fixed square receiver grids leave a native-budget context."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import isqrt
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
SOURCE = ROOT / "cpu_stvqa_transfer_candidates_20261202"
CURRENT = ROOT / "cpu_stvqa_transfer_20261202"
OUTPUT = ROOT / "cpu_stvqa_receiver_lattice_20261202.json"


def context_grid(grid, receiver_tokens):
    _, patch_h, patch_w = grid
    h, w = patch_h // 2, patch_w // 2
    candidates = []
    for rows in range(1, h + 1):
        for cols in range(1, w + 1):
            slack = h * w - rows * cols - receiver_tokens
            ratio = (cols / rows) / (w / h)
            distortion = max(ratio, 1 / ratio)
            if 0 <= slack <= 3 and distortion <= 1.1:
                candidates.append((slack, distortion, h + w - rows - cols, rows, cols))
    return min(candidates, default=None)


def run(output, receiver_tokens):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    source_pin, current_pin = verify_freeze(SOURCE), verify_freeze(CURRENT)
    rows = read(SOURCE / "manifest.json")["items"]
    current_parents = {row["parent"] for row in read(CURRENT / "manifest.json")["items"]}
    reviewed = {item["parent"] for folder in (CURRENT / "review", CURRENT / "strict/review")
                for path in folder.glob("*/private_index.json") for item in read(path)["items"]}
    if not current_parents <= reviewed:
        raise ValueError("The reviewed ST-VQA parents must include the current evaluation panel")

    table, grid_counts = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        grid = row["native"]["grid_thw"]
        native_k = row["native"]["actual_visual_k"]
        if not 220 <= native_k <= 300 or not 0 <= row["glyph_height_native"] < 64:
            continue
        original_height = row["ocr_bbox_xywh"][3]
        group = "current_64" if row["parent"] in current_parents else "fresh_metadata" if row["parent"] not in reviewed else None
        if group is None:
            continue
        case = f"{group}/{row['height_band']}"
        table[case].update(total=1, original_at_least_16_px=original_height >= 16)
        for k in receiver_tokens:
            match = context_grid(grid, k)
            table[case].update({f"has_context_for_{k}": bool(match),
                                f"matched_{k}_and_original_at_least_16_px": bool(match and original_height >= 16)})
        grid_counts[group][f"{grid[1] // 2}x{grid[2] // 2}"] += 1
    save(output, {"source_candidate_freeze_sha256": source_pin, "current_panel_freeze_sha256": current_pin,
                  "implementation_sha256": sha(Path(__file__)), "unique_reviewed_parents_excluded_from_fresh": len(reviewed),
                  "constraints": {"native_visual_k": [220, 300], "max_one_sided_slack": 3,
                                  "max_context_aspect_distortion": 1.1,
                                  "receiver_wh_by_token_count": {k: [28 * isqrt(k)] * 2 for k in receiver_tokens},
                                  "unchanged_outer_grid_in_all_future_arms": True},
                  "summary": dict(sorted(table.items())), "native_context_grids": grid_counts,
                  "gpu_requests": 0, "model_outcomes_read": False,
                  "scope": "Source box geometry only. Fresh counts precede physical and referent review."})
    print(output, dict(sorted(table.items())), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--receiver-tokens", nargs="+", choices=(16, 36, 64), type=int, default=[64])
    args = parser.parse_args()
    run(args.output.resolve(), tuple(dict.fromkeys(args.receiver_tokens)))
