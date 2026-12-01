"""Materialize the provenance and exact/perceptual exposure index on CPU."""
from argparse import ArgumentParser
from pathlib import Path

from scripts.rres_keep_where.data import (
    NearIndex, TEXT_SOURCE, history, raw_parent, val_and_train_rows,
)
from scripts.rres_repair.common import ROOT, read, sha
from scripts.rres_repair.prepare import save


RUN = ROOT / "Qwen_vl/outputs/rres_patch_alignment/run_20261127"
KEEP_WHERE = ROOT / "Qwen_vl/outputs/rres_keep_where/run_20261127"


def build_index(run):
    source = TEXT_SOURCE.parent
    train = val_and_train_rows(sorted(source.glob("train-*.parquet")), "train")
    val = val_and_train_rows(sorted(source.glob("validation-*.parquet")), "val")
    if len(train) != 34602 or len(val) != 5000:
        raise ValueError("Official TextVQA split membership changed")
    registry, legacy, near, parents, witnesses, audit = history(val, train)
    previous = KEEP_WHERE / "data/manifest.json"
    checked = read(KEEP_WHERE / "data/independent_identity_audit.json")
    if checked["manifest_sha256"] != sha(previous) or checked["status"] != "verified":
        raise ValueError("Previous exposure manifest was not independently verified")
    items = read(previous)["items"]
    if len(items) != 1568 or len({item["parent"] for item in items}) != 1568:
        raise ValueError("Expected 1,568 distinct parents in the immediately prior study")
    for item in items:
        reference = f"{previous}#{item['id']}"
        registry.add(item, reference)
        parent = raw_parent(item["source_image_id"])
        if not parent:
            raise ValueError(f"Unknown previous source parent {item['id']}")
        parents.add(parent)
        near.add(item["dhash64"], item["source_wh"], reference)
    for path in (previous, KEEP_WHERE / "data/independent_identity_audit.json", KEEP_WHERE / "freeze.json"):
        witnesses[str(path)] = sha(path)
    index = {
        "parents": sorted(parents),
        "encoded": sorted(set(registry.bytes) | legacy["bytes"]),
        "pixels": sorted(set(registry.pixels) | legacy["pixels"]),
        "near": [{"value": f"{value:016x}", "aspect_log": aspect, "witness": witness}
                 for (value, aspect), witness in sorted(near.records.items())],
        "audit": audit | {"keep_where_parents_excluded": len(items)},
        "witness_sha256": witnesses,
    }
    save(run / "data/exposure.json", index)
    print(f"Frozen exposure index with {len(parents)} parent keys and {len(near.records)} near references", flush=True)


def load_index(run):
    import math

    index = read(run / "data/exposure.json")
    near = NearIndex()
    for record in index["near"]:
        near.add(record["value"], [math.exp(record["aspect_log"]), 1.0], record["witness"])
    return set(index["parents"]), set(index["encoded"]), set(index["pixels"]), near


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    build_index(parser.parse_args().run_dir.resolve())
