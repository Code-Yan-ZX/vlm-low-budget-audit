"""Test whether a fixed nearest-prototype digit readout transfers across parents and fonts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.rres_repair.common import read, save, sha


STAGES = ("patch", "prem", "norm", "postm")
FIELDS = ("left", "right")
DIGITS = tuple("0123456789")


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Invalid nonzero region vector")
    return vector / length


def load(run):
    manifest = run / "data/manifest.json"
    paths = [manifest]
    families = []
    for item in read(manifest)["families"]:
        path = run / "features" / f"{item['id']}.npz"
        paths.append(path)
        with np.load(path, allow_pickle=False) as data:
            vectors = {stage: {(variant, field): unit(np.asarray(data[f"native__{variant}__{stage}__{field}"],
                                                                  dtype=np.float64).mean(axis=0))
                               for variant in item["variants"] for field in FIELDS} for stage in STAGES}
        families.append((item, vectors))
    return families, paths


def run(standard, hard, output):
    if output.exists():
        raise FileExistsError(f"Preserving earlier feature-readout evidence: {output}")
    support, support_paths = load(standard)
    queries, query_paths = load(hard)
    if len(support) != 24 or len(queries) != 12 or {item['id'] for item, _ in support} & {item['id'] for item, _ in queries}:
        raise ValueError("Expected fixed disjoint 24-support/12-query runs")
    rows = []
    for item, vectors in queries:
        font = item["synthetic"]["font"]
        height = item["synthetic"]["nominal_native_glyph_height_px"]
        for stage in STAGES:
            by_digit = defaultdict(list)
            for other, other_vectors in support:
                if other["synthetic"]["font"] == font:
                    continue
                local = defaultdict(list)
                for (variant, field), value in other_vectors[stage].items():
                    local[other["variants"][variant][field]].append(value)
                for digit, values in local.items():
                    by_digit[digit].append(unit(np.mean(values, axis=0)))
            supported = [digit for digit in DIGITS if by_digit[digit]]
            prototypes = np.stack([unit(np.mean(by_digit[digit], axis=0)) for digit in supported])
            for (variant, field), value in vectors[stage].items():
                gold = item["variants"][variant][field]
                prediction = supported[int(np.argmax(prototypes @ value))]
                rows.append({"id": item["id"], "height": height, "stage": stage, "variant": variant,
                             "field": field, "gold": gold, "prediction": prediction, "gold_supported": gold in supported})
    summary = {}
    for stage in STAGES:
        subset = [row for row in rows if row["stage"] == stage]
        summary[stage] = {"total": len(subset), "correct": sum(row["gold"] == row["prediction"] for row in subset),
                          "gold_supported": sum(row["gold_supported"] for row in subset),
                          "prediction_counts": dict(Counter(row["prediction"] for row in subset)),
                          "correct_by_height": {str(h): sum(row["gold"] == row["prediction"] for row in subset if row["height"] == h)
                                                for h in (2, 3, 4, 5)}}
    save(output, {"definition": "one fixed digit cosine classifier on L2-normalized mean ROI cell vectors; "
                               "equal per-parent prototypes from the standard panel; exclude query font; "
                               "unavailable digit prototypes abstain; unsupported gold still counts in denominator",
                  "source_files_sha256": {str(path): sha(path) for path in support_paths + query_paths},
                  "implementation_sha256": sha(__file__), "summary": summary, "rows": rows})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--hard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.standard.resolve(), args.hard.resolve(), args.output.resolve()), flush=True)
