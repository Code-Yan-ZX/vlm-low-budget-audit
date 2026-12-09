"""Map physical post-merger tokens between two grids of the same image."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.rres_repair.common import read, save, sha


def merger_shape(grid):
    t, h, w = grid
    if t != 1 or h < 2 or w < 2 or h % 2 or w % 2:
        raise ValueError(f"Expected one complete Qwen 2×2 merger lattice: {grid}")
    return h // 2, w // 2


def nearest_centers(donor, receiver):
    """Select the donor cell containing each normalized receiver center."""
    donor_h, donor_w = merger_shape(donor)
    receiver_h, receiver_w = merger_shape(receiver)
    ys = [(2 * y + 1) * donor_h // (2 * receiver_h) for y in range(receiver_h)]
    xs = [(2 * x + 1) * donor_w // (2 * receiver_w) for x in range(receiver_w)]
    return [y * donor_w + x for y in ys for x in xs]


def audit(manifest, output):
    if output.exists():
        raise FileExistsError(f"Preserving the previous CPU mapping audit: {output}")
    records = []
    for item in read(manifest)["items"]:
        a, b = (item["views"][name]["grid"] for name in ("native", "same_pixels"))
        ah, aw = merger_shape(a)
        bh, bw = merger_shape(b)
        aa, bb = (nearest_centers(grid, grid) for grid in (a, b))
        ab, ba = nearest_centers(a, b), nearest_centers(b, a)
        if (not (bh > ah and bw > aw) or aa != list(range(ah * aw)) or bb != list(range(bh * bw))
                or sorted(set(ab)) != aa or len(set(ba)) != ah * aw
                or any(ab[ba[index]] != index for index in aa)):
            raise ValueError(f"Unexpected non-injective dense-to-native map or uncovered native token: {item['id']}")
        counts = Counter(ab)
        records.append({"id": item["id"], "parent": item["parent"], "native_k": ah * aw, "dense_k": bh * bw,
                        "native_grid": a, "dense_grid": b, "dense_to_native": ba, "native_to_dense": ab,
                        "native_donor_multiplicities": dict(sorted(Counter(counts.values()).items()))})
    if len({row["parent"] for row in records}) != len(records):
        raise ValueError("Expected one question per parent")
    out = {"manifest_sha256": sha(manifest), "implementation_sha256": sha(__file__), "parents": len(records),
           "identity_and_native_roundtrip_exact": True,
           "bounds_scope": "Integer proofs checked on all manifest geometries. Real BF16 stock model identities are pending.",
           "n_receiver_shapes": len({(row["native_k"], row["dense_k"]) for row in records}), "rows": records}
    save(output, out)
    return out


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest.resolve(), args.output.resolve())
    print(f"{result['parents']} parent grids pass exact integer mapping and native roundtrip", flush=True)
