"""Summarize window geometry on previously exposed project development material."""
from argparse import ArgumentParser
from collections import Counter
import json
from math import floor, nextafter
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import ROOT, read, save, sha
from .bridge import HIGH, candidate, eligible


OUTPUTS = ROOT / "Qwen_vl/outputs"
BOXED = OUTPUTS / "rres_auto_roi/run_20261126"
RUN = OUTPUTS / "rres_window_bridge/cpu_20261127"
DEV_MANIFESTS = (
    OUTPUTS / "rres_axis_sampling/run_20261127/data/manifest.json",
    OUTPUTS / "rres_context_strip/run_20261127/data/manifest.json",
)


def crossed(box, grid, axis, phase=0):
    coordinates, patch_count = (box[::2], grid[2]) if axis == "x" else (box[1::2], grid[1])
    start, end = (coordinate * 14 * patch_count - phase for coordinate in coordinates)
    return floor(start / 112) != floor(nextafter(end, start) / 112)


def prior_change(rows):
    if not rows:
        return {"parents": 0}
    native = np.array([row["scores"]["native"] for row in rows])
    high = np.array([row["scores"]["uniform118"] for row in rows])
    delta = high - native
    n = len(rows)
    rng = np.random.default_rng(20261127)
    samples = delta[rng.integers(0, n, size=(10000, n))].mean(axis=1)
    return {"parents": n, "native_pct": 100 * native.mean(), "uniform118_pct": 100 * high.mean(),
            "uniform118_minus_native_pp": 100 * delta.mean(), "wins": int((delta > 0).sum()),
            "losses": int((delta < 0).sum()), "bootstrap95_pp": (100 * np.quantile(samples, [.025, .975])).tolist()}


def equal_phase(grid):
    y, x = (size // 2 % 4 for size in grid[1:])
    return y == x, min(y, 4-y) == min(x, 4-x)


def study(run):
    manifest, scores = BOXED / "manifest.json", BOXED / "analysis/scores.jsonl"
    boxed = {item["id"]: item for item in read(manifest)["items"] if item["role"] == "fresh"}
    with scores.open() as stream:
        assessed = {row["id"]: row for line in stream if (row := json.loads(line))["role"] == "fresh"}
    if boxed.keys() != assessed.keys() or len({item["parent"] for item in boxed.values()}) != 256:
        raise ValueError("Expected the 256 previously exposed original TextOCR-box parents")

    groups = {"all": list(assessed.values())}
    phase_roster = {axis: {change: [] for change in ("join", "split", "unchanged")} for axis in ("x", "y")}
    untouched_foil = {axis: {change: [] for change in effects} for axis, effects in phase_roster.items()}
    active = 0
    counts = Counter()
    for uid, row in assessed.items():
        item = boxed[uid]
        box = row["known_roi"]
        if box != item["known_roi"]:
            raise ValueError(f"Historical OCR box differs between the manifest and score row: {uid}")
        native, high = item["A_grid"], item["C_grid"]
        source = {"question": item["question"], "geometry": {HIGH: {"grid": high}}}
        stock_action, window_action = candidate(source)
        counts["geometry_eligible"] += eligible(high[1] // 2, high[2] // 2)
        counts["readout"] += stock_action == HIGH
        if window_action:
            active += 1
            equal_exact, equal_circular = equal_phase(high)
            counts["exact_equal_phase"] += equal_exact
            counts["shortest_equal_phase"] += equal_circular
        for axis, other, dim, other_dim in (("x", "y", 2, 1), ("y", "x", 1, 2)):
            a, c = crossed(box, native, axis), crossed(box, high, axis)
            groups.setdefault(f"native_{axis}_{'split' if a else 'contained'}", []).append(row)
            groups.setdefault(f"high_{axis}_{'split' if c else 'contained'}", []).append(row)
            if a != c:
                groups.setdefault(f"resize_{axis}_{'joins' if a else 'splits'}", []).append(row)
            if a and not crossed(box, native, axis, phase=56):
                groups.setdefault(f"native_{axis}_half_phase_joins", []).append(row)
            if c and not crossed(box, high, axis, phase=56):
                groups.setdefault(f"high_{axis}_half_phase_joins", []).append(row)
            if not c and crossed(box, high, axis, phase=56):
                groups.setdefault(f"high_{axis}_half_phase_splits", []).append(row)
            if window_action and not crossed(box, high, other):
                new = crossed(box, high, axis, phase=28 * (high[dim] // 2 % 4))
                change = "unchanged" if c == new else "join" if c else "split"
                phase_roster[axis][change].append(uid)
                if not crossed(box, high, other, phase=28 * (high[other_dim] // 2 % 4)):
                    untouched_foil[axis][change].append(uid)

    replay = {}
    for path in DEV_MANIFESTS:
        items = [item for item in read(path)["items"] if item["role"] == "dev"]
        if len({item["parent"] for item in items}) != 256:
            raise ValueError(f"Expected 256 previous development parents in {path}")
        policies = [candidate(item) for item in items]
        active_grids = [item["geometry"][HIGH]["grid"] for item, (_, action) in zip(items, policies, strict=True)
                        if action is not None]
        replay[path.parents[2].name] = {
            "parents": len(items), "readout": sum(action == HIGH for action, _ in policies),
            "candidate_active": len(active_grids),
            "candidate_exact_equal_phase": sum(equal_phase(grid)[0] for grid in active_grids),
            "candidate_shortest_equal_phase": sum(equal_phase(grid)[1] for grid in active_grids),
            "geometry_eligible": sum(eligible(*(side // 2 for side in item["geometry"][HIGH]["grid"][1:]))
                                     for item in items),
        }
    evidence = {
        "scope": "Old A/C requests changed source sampling and visual token count. Geometry groups are post-hoc, overlapping across axes and have no window-shift response. Their association cannot establish a shifted-window effect.",
        "sources_sha256": {str(path): sha(path) for path in (manifest, scores, *DEV_MANIFESTS)},
        "known_box_parents": len(boxed), "known_box_geometry_eligible": counts["geometry_eligible"],
        "known_box_readout": counts["readout"], "known_box_candidate_active": active,
        "known_box_exact_equal_phase": counts["exact_equal_phase"],
        "known_box_shortest_equal_phase": counts["shortest_equal_phase"],
        "historical_resize_groups": {key: prior_change(rows) for key, rows in sorted(groups.items())},
        "projected_exact_work_phase_groups": {
            axis: {change: {"count": len(ids), "ids": sorted(ids)} for change, ids in effects.items()}
            for axis, effects in phase_roster.items()
        },
        "projected_groups_with_orthogonal_foil_containment": {
            axis: {change: {"count": len(ids), "ids": sorted(ids)} for change, ids in effects.items()}
            for axis, effects in untouched_foil.items()
        },
        "previous_dev_geometry": replay,
    }
    destination = run / "historical_development_v2.json"
    if destination.exists():
        if read(destination) != evidence:
            raise ValueError(f"Preserving a different development artifact at {destination}")
    else:
        save(destination, evidence)
    print({"boxed": len(boxed), "active": active, "phase_counts": {
        axis: {change: len(ids) for change, ids in effects.items()} for axis, effects in phase_roster.items()},
           "previous_dev": replay}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    study(parser.parse_args().run_dir.resolve())
