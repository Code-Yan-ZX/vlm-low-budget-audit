"""Prepare reciprocal spatial controls for the exact source–low target residual."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from statistics import median

import numpy as np
from PIL import Image
import scipy
from scipy.optimize import linear_sum_assignment

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.operational_report import LOW, SOURCE
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
INPUT = ROOT / "cpu_source_lowfail_blind_20261202"
OUTPUT = ROOT / "cpu_source_lowfail_residual_20261202"
SOURCE_STUDY = "stvqa_source_lowfail_20261202"
STUDY = "stvqa_source_lowfail_reciprocal_residual_20261202"
PATCH, LOW_RGB_MAX, MOVE_MIN = 14, 16, 3
TRUE_RESTORE, PERMUTED_RESTORE = "target_true_restore", "target_permuted_restore"
TRUE_REMOVE, PERMUTED_REMOVE = "target_true_remove", "target_permuted_remove"
ARMS = (LOW, SOURCE, TRUE_RESTORE, PERMUTED_RESTORE, TRUE_REMOVE, PERMUTED_REMOVE)


def rgb_hash(raster):
    return sha256(np.asarray(raster, dtype=np.uint8).tobytes()).hexdigest()


def open_crop(view, source, bindings):
    path = (source / view["path"]).resolve(strict=True)
    if bindings.get(path, {}).get("sha256") != view["sha256"]:
        raise ValueError(f"The source freeze does not bind {path}")
    with Image.open(path) as image:
        if image.mode != "RGB" or image.size != (112, 112) or list(image.size) != view["wh"]:
            raise ValueError(f"Unexpected RGB receiving raster at {path}")
        raster = np.array(image, dtype=np.int16)
    if rgb_hash(raster) != view["rgb_sha256"]:
        raise ValueError(f"The crop changed after source admission at {path}")
    return raster


def vector_multiset(vectors):
    values, multiplicities = np.unique(vectors, axis=0, return_counts=True)
    return np.column_stack((values, multiplicities)).astype("<i4", copy=False)


def bijection(coords, low, delta):
    n = len(delta)
    delta_energy = np.square(delta, dtype=np.int64).sum(axis=1)
    if n < 2 or not np.any(delta_energy):
        return np.arange(n)
    distance = np.abs(coords[:, None] - coords[None, :]).max(axis=2)
    color_distance = np.abs(low[:, None] - low[None, :]).max(axis=2)
    source = low + delta
    restored = low[:, None] + delta[None, :]
    removed = source[:, None] - delta[None, :]
    both_gamut = np.all((0 <= restored) & (restored <= 255) & (0 <= removed) & (removed <= 255), axis=2)
    legal = both_gamut & (color_distance <= LOW_RGB_MAX) & (distance >= MOVE_MIN)
    legal |= np.eye(n, dtype=bool)
    different = np.any(delta[:, None] != delta[None, :], axis=2)
    # The distance bonus cannot overtake a single unit of moved squared RGB energy.
    reward = np.where(different, delta_energy[None, :] * ((PATCH - 1) * n + 1)
                      + np.where(delta_energy[None, :] > 0, distance, 0), 0)
    destinations, donors = linear_sum_assignment(np.where(legal, -reward, np.inf))
    if (not np.array_equal(destinations, np.arange(n)) or not np.array_equal(np.sort(donors), destinations)
            or not np.all(legal[destinations, donors]) or not np.all(both_gamut[destinations, donors])):
        raise ValueError("The spatial control must be a legal bijection in both RGB directions")
    return donors


def prepare_residual(low, source, target):
    delta = np.zeros_like(low)
    permutation = np.zeros_like(low)
    x0, y0, x1, y1 = target
    delta[y0:y1, x0:x1] = source[y0:y1, x0:x1] - low[y0:y1, x0:x1]
    patches = []
    for py in range(y0 // PATCH * PATCH, y1, PATCH):
        for px in range(x0 // PATCH * PATCH, x1, PATCH):
            box = [max(px, x0), max(py, y0), min(px + PATCH, x1), min(py + PATCH, y1)]
            gx0, gy0, gx1, gy1 = box
            y, x = np.mgrid[gy0:gy1, gx0:gx1].reshape(2, -1)
            coords, original = np.column_stack((x, y)), delta[y, x]
            colors = low[y, x]
            donors = bijection(coords, colors, original)
            relocated = original[donors]
            original_multiset, permuted_multiset = map(vector_multiset, (original, relocated))
            if not np.array_equal(original_multiset, permuted_multiset):
                raise ValueError(f"Signed RGB residual multiset changed within patch {box}")
            permutation[y, x] = relocated
            energy = np.square(original, dtype=np.int64).sum(axis=1)
            different = np.any(original != relocated, axis=1)
            carried = (energy[donors] > 0) & different
            moved = energy[donors][carried]
            route = np.abs(coords - coords[donors]).max(axis=1)
            color = np.abs(colors - colors[donors]).max(axis=1)
            if np.any(carried & ((route < MOVE_MIN) | (color > LOW_RGB_MAX))):
                raise ValueError(f"Invalid receiving coordinate or color in patch {box}")
            patches.append({"patch_origin_xy": [px, py], "active_target_xyxy": box, "pixels": len(original),
                            "signed_rgb_triplet_multiset_sha256": sha256(original_multiset.tobytes()).hexdigest(),
                            "donor_row_permutation_sha256": sha256(donors.astype("<u2").tobytes()).hexdigest(),
                            "changed_pixels": int(np.count_nonzero(energy)),
                            "organically_relocated_nonzero_pixels": int(np.count_nonzero(carried)),
                            "rgb_squared_difference": int(energy.sum()), "rgb_squared_difference_relocated": int(moved.sum()),
                            "energy_weighted_chebyshev_movement": int(np.dot(moved, route[carried])),
                            "maximum_low_rgb_distance": int(color.max()),
                            "minimum_nonzero_chebyshev_movement": int(route[carried].min()) if moved.size else None})
    return delta, permutation, patches


def seed_rasters(low, source, target, delta, permutation):
    rasters = {TRUE_RESTORE: low + delta, PERMUTED_RESTORE: low + permutation,
               TRUE_REMOVE: source - delta, PERMUTED_REMOVE: source - permutation}
    x0, y0, x1, y1 = target
    mask = np.zeros(low.shape[:2], dtype=bool)
    mask[y0:y1, x0:x1] = True
    if (not np.array_equal(delta[mask], (source - low)[mask]) or np.any(delta[~mask]) or np.any(permutation[~mask])):
        raise ValueError("Residual support differs from the registered tight target")
    energy = int(np.square(delta, dtype=np.int64).sum())
    changed = int(np.count_nonzero(np.any(delta, axis=2)))
    proof = {}
    for name, raster in rasters.items():
        base = low if name in (TRUE_RESTORE, PERMUTED_RESTORE) else source
        difference = raster - base
        if (np.any(difference[~mask]) or np.any(raster < 0) or np.any(raster > 255)
                or np.square(difference, dtype=np.int64).sum() != energy
                or np.count_nonzero(np.any(difference, axis=2)) != changed):
            raise ValueError(f"The {name} arm differs in target support, dose, change count or requires clipping")
        proof[name] = {"rgb_sha256": rgb_hash(raster), "rgb_min": int(raster.min()), "rgb_max": int(raster.max()),
                       "changed_pixels": changed, "changed_outside_tight_pixels": 0,
                       "source_low_rgb_squared_difference": energy, "clipped_values": 0}
    anchor_sum = low + source
    if (not np.array_equal(rasters[TRUE_RESTORE] + rasters[TRUE_REMOVE], anchor_sum)
            or not np.array_equal(rasters[PERMUTED_RESTORE] + rasters[PERMUTED_REMOVE], anchor_sum)
            or not np.array_equal(rasters[TRUE_RESTORE][mask], source[mask])
            or not np.array_equal(rasters[TRUE_REMOVE][mask], low[mask])):
        raise ValueError("The forward and reverse arms are not exact signed reciprocals of the same base")
    return rasters, proof


def stage(item, source_dir, bindings, output):
    uid, layout = item["id"], item["layout"]
    anchors = {arm: item["arms"][arm] for arm in (LOW, SOURCE)}
    low_arm, source_arm = anchors.values()
    if (item["blind_referent"]["decision"] != "accept" or low_arm["views"][0] != source_arm["views"][0]
            or low_arm["grid_thw"] != source_arm["grid_thw"] or low_arm["grid_thw"][1] != [1, 8, 8]):
        raise ValueError(f"Admission, common context, or local receiving geometry changed at {uid}")
    low, source = (open_crop(arm["views"][1], source_dir, bindings) for arm in anchors.values())
    target = layout["target_xyxy"]
    x0, y0, x1, y1 = target
    left, top, right, bottom = layout["content_bounds_xyxy"]
    if not all(type(value) is int for value in target) or not (0 <= left <= x0 < x1 <= right <= 112
                                                             and 0 <= top <= y0 < y1 <= bottom <= 112):
        raise ValueError(f"The admitted tight word mask is outside the physical image raster at {uid}")
    delta, permutation, patches = prepare_residual(low, source, target)
    rasters, proof = seed_rasters(low, source, target, delta, permutation)
    moved = sum(patch["rgb_squared_difference_relocated"] for patch in patches)
    energy = proof[TRUE_RESTORE]["source_low_rgb_squared_difference"]
    changed = proof[TRUE_RESTORE]["changed_pixels"]
    if energy != sum(patch["rgb_squared_difference"] for patch in patches) or changed != sum(
            patch["changed_pixels"] for patch in patches):
        raise ValueError(f"Patch accounting differs from full raster at {uid}")
    folder = output / "images" / uid
    folder.mkdir(parents=True)
    arms, written = dict(anchors), []
    for name, raster in rasters.items():
        path = folder / f"{name}.png"
        Image.fromarray(raster.astype(np.uint8)).save(path)
        with Image.open(path) as encoded:
            if encoded.mode != "RGB" or not np.array_equal(encoded, raster):
                raise ValueError(f"Round-trip changed the engineered raster at {uid}/{name}")
        stamp = {**low_arm["views"][1], "role": name, "path": str(path), "sha256": sha(path),
                 "rgb_sha256": proof[name]["rgb_sha256"]}
        arms[name] = {**low_arm, "views": [low_arm["views"][0], stamp]}
        written.append(path)
    duplicates = defaultdict(list)
    for arm, spec in arms.items():
        duplicates[spec["views"][1]["rgb_sha256"]].append(arm)
    dose = {"tight_roi_xyxy": target, "target_pixels": (x1 - x0) * (y1 - y0),
            "target_rms_per_rgb_channel": (energy / (3 * (x1 - x0) * (y1 - y0))) ** .5,
            "patch_active_count": len(patches), "patches": patches, "rgb_squared_difference": energy,
            "rgb_squared_difference_relocated": moved, "relocated_energy_share": moved / energy if energy else None,
            "changed_pixels": changed,
            "relocated_changed_pixels": sum(patch["organically_relocated_nonzero_pixels"] for patch in patches),
            "energy_weighted_mean_chebyshev_move": sum(patch["energy_weighted_chebyshev_movement"] for patch in patches) / moved if moved else None,
            "aligned_residual_cosine": int((delta * permutation.astype(np.int64)).sum()) / energy if energy else None,
            "signed_forward_reverse_exact": True, "no_clipping_in_both_directions": True,
            "patch_and_footprint_exact": True, "arms": proof,
            "duplicate_rgb_groups": [group for group in duplicates.values() if len(group) > 1]}
    return {**item, "arms": arms, "residual_spatial_control": dose}, written


def prepare(source, output, *, source_study=SOURCE_STUDY, study=STUDY):
    source_pin = verify_freeze(source)
    manifest = source / "manifest.json"
    bindings = {Path(entry["path"]).resolve(): entry for entry in read(source / "freeze.json")["files"]}
    data = read(manifest)
    parents = data["items"]
    if (bindings[manifest]["sha256"] != sha(manifest) or data["study_kind"] != source_study
            or data["vlm_requests"] != 0 or data["training"] is not False or not parents
            or not len(parents) == len({item["parent"] for item in parents}) == len({item["id"] for item in parents})):
        raise ValueError("The residual prep requires the whole blinded, outcome-independent source cohort")
    output.mkdir(parents=True, exist_ok=False)
    prepared, written = [], []
    for item in parents:
        row, artifacts = stage(item, source, bindings, output)
        prepared.append(row)
        written += artifacts
    snapshot = output / Path(__file__).name
    copy2(__file__, snapshot)
    settings = {"patch_side_px": PATCH, "low_rgb_max_chebyshev_levels": LOW_RGB_MAX,
                "relocation_min_chebyshev_px": MOVE_MIN, "scipy_version": scipy.__version__,
                "numpy_version": np.__version__, "selection_filters": [],
                "objective": "maximize truly relocated signed RGB squared energy, then nonzero travel distance"}
    rows = [{"id": item["id"], "height_band": item["height_band"], **item["residual_spatial_control"]}
            for item in prepared]
    shares = [row["relocated_energy_share"] for row in rows if row["relocated_energy_share"] is not None]
    source_fields = {"source_manifest_path": str(manifest), "source_manifest_sha256": sha(manifest),
                     "source_freeze_sha256": source_pin, "outcome_exposure": data["outcome_exposure"],
                     "study_kind": study, "training": False, "model_requests": 0}
    comparison = {"support": "tight answer-bearing target projected in the frozen 112px crop",
                  "dose": "signed RGB vector multiset exact per 14px receiving patch in both directions",
                  "scope": "permutes source-minus-low residuals; changes spatial correlations and inserted spectrum",
                  "interpretation": "tests whether arranged source evidence helps within the same footprint and dose"}
    path, report = output / "manifest.json", output / "report.json"
    save(path, {**source_fields, "arms": list(ARMS), "settings": settings, "items": prepared})
    save(report, {**source_fields, "arms": list(ARMS), "settings": settings, "comparison": comparison,
                  "parents": len(rows), "zero_residual_parents": len(rows) - len(shares),
                  "new_png_rasters": len(written), "exact_clipping_free_reciprocal_parents": len(rows),
                  "relocated_energy_share_median": median(shares) if shares else None,
                  "relocated_energy_share_min": min(shares) if shares else None,
                  "relocated_energy_share_at_least_075_parents": sum(value >= .75 for value in shares),
                  "relocated_energy_share_at_least_090_parents": sum(value >= .90 for value in shares), "items": rows})
    pins = {str(file): bind(file) for file in (snapshot, path, report, source / "freeze.json", manifest, *written)}
    for item in parents:
        assets = (item["raw"], *(view for arm in (LOW, SOURCE) for view in item["arms"][arm]["views"]))
        for asset in assets:
            bound = (source / asset["path"]).resolve(strict=True)
            if bindings[bound]["sha256"] != asset["sha256"]:
                raise ValueError(f"The anchor or raw photo changed at {bound}")
            pins[str(bound)] = bindings[bound]
    save(output / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    print(f"{len(prepared)} frozen photos and {len(written)} engineered rasters. {verify_freeze(output)}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    prepare(args.source.resolve(strict=True), args.out.resolve())


if __name__ == "__main__":
    main()
