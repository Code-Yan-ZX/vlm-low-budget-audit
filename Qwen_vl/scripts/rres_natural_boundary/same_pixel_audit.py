"""Explore the completed neutral same-pixel contrast across both natural cohorts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.rres_natural_readout.report import compare
from scripts.rres_repair.common import read, save, sha


METRIC = "lexical_exact"
BANDS = (0, 6, 9, 12, 24, 64)
SEED = 20261202


def analyze(policy, earlier, output):
    current_parents = policy / "analysis/policy_parents.json"
    prior_parents = earlier / "analysis/parents.json"
    current_manifest = policy / "data/manifest.json"
    old_manifest = earlier / "data/manifest.json"
    paths = (current_parents, prior_parents, current_manifest, old_manifest, policy / "readers.json")
    new = read(current_parents)
    prev = read(prior_parents)
    candidates = {item["id"]: item for item in read(current_manifest)["items"]}
    readers = {item["id"]: item for item in read(paths[-1])["rows"]}
    prior_candidates = read(old_manifest)["items"]
    if (read(policy / "status.json")["stage"] != "complete" or read(earlier / "status.json")["stage"] != "complete"
            or len(new) != 305 or len(prev) != 128 or {row["id"] for row in new} != candidates.keys()
            or readers.keys() != candidates.keys()
            or {row["parent"] for row in new} & {row["parent"] for row in prior_candidates}):
        raise ValueError("Expected both complete, parent-disjoint natural runs")

    banded, geometry, reader_cases = defaultdict(list), defaultdict(list), defaultdict(list)
    outcome = Counter()
    token_ratios = []
    for row in new:
        uid = row["id"]
        view = candidates[uid]["views"]
        ag, bg = view["native"]["grid"][1:], view["same_pixels"]["grid"][1:]
        token_ratios.append(np.prod(bg) / np.prod(ag))
        change = tuple(b - a for a, b in zip(ag, bg, strict=True))
        geometry["both_axes_increase" if min(change) > 0 else "other_grid_expansion"].append(row)
        height = row["glyph_height_native"]
        band = next(f"[{lo},{hi})" for lo, hi in zip(BANDS, BANDS[1:]) if lo <= height < hi)
        banded[band].append(row)
        reader = readers[uid]["views"]
        a, b, c = (bool(row["scores"][arm][METRIC]) for arm in ("A", "B0", "C0"))
        counts = tuple(sum(reader[arm][name]["exact"] for name in ("ppocr", "secondary"))
                       for arm in ("native", "same_pixels"))
        if counts == (2, 2):
            label = "both_readers_correct_on_both_rasters"
        elif counts == (0, 0):
            label = "both_readers_miss_on_both_rasters"
        elif counts[0] == counts[1]:
            label = "same_reader_correct_count"
        else:
            label = "increased_reader_count" if counts[1] > counts[0] else "decreased_reader_count"
        reader_cases[label].append(row)
        if not a:
            outcome[f"A_wrong__B_{int(b)}__C_{int(c)}"] += 1

    def contrasts(rows):
        return {"parents": len(rows), "same_pixels_minus_native": compare(rows, METRIC, "B0", "A"),
                "source_minus_same_pixels": compare(rows, METRIC, "C0", "B0")}

    def differences(rows, left, right):
        return np.asarray([int(row["scores"][left][METRIC]) - int(row["scores"][right][METRIC])
                           for row in rows if row["stratum"] == "small"])

    # The two natural cohorts have different recruitment and disjoint parents.
    # Resample them independently to characterize the observed contrast difference.
    fresh = differences(new, "B0", "A")
    old = differences(prev, "same_pixels", "native")
    rng = np.random.default_rng(SEED)
    fb = fresh[rng.integers(len(fresh), size=(20_000, len(fresh)))].mean(axis=1)
    ob = old[rng.integers(len(old), size=(20_000, len(old)))].mean(axis=1)
    result = {"scope": "Retrospective exploration of two completed frozen cohorts with different recruitment",
              "inputs_sha256": {str(path): sha(path) for path in paths}, "all": contrasts(new),
              "by_native_height": {name: contrasts(rows) for name, rows in sorted(banded.items())},
              "by_grid_change": {name: contrasts(rows) for name, rows in sorted(geometry.items())},
              "by_two_reader_change": {name: contrasts(rows) for name, rows in sorted(reader_cases.items())},
              "wrong_native_joint_repairs": dict(outcome),
              "actual_B_over_A_visual_k_p10_median_p90": np.quantile(token_ratios, [0.1, 0.5, 0.9]).tolist(),
              "small_cohort_same_pixels_effect": {"current_n": len(fresh), "previous_n": len(old),
                                                  "current_pp": float(fresh.mean()*100), "previous_pp": float(old.mean()*100),
                                                  "difference_pp": float((fresh.mean()-old.mean())*100),
                                                  "difference_ci95_pp": (100*np.quantile(fb-ob, [.025, .975])).tolist()}}
    save(output, result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--policy-run", type=Path, required=True)
    parser.add_argument("--earlier-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.policy_run.resolve(), args.earlier_run.resolve(), args.output.resolve())
    print(result["small_cohort_same_pixels_effect"], flush=True)
