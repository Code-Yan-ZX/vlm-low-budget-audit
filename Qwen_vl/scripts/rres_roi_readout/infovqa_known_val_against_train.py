"""Check all local, previously used InfoVQA VAL image identities against TRAIN 08–23."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from time import monotonic

import pyarrow.parquet as pq

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
VAL = ROOT / "cpu_infovqa_field_boundary_val_geometry_20261202"
TRAIN = ROOT / "cpu_infovqa_field_train_08_23_identity_pool_20261203"
OUT = ROOT / "cpu_infovqa_known_val_against_train_08_23_20261203"
HASH_KEYS = ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")


def val_inventory(shards):
    ledger, metadata = {}, {}
    rows = 0
    with ThreadPoolExecutor(max_workers=5) as pool:
        for path in shards:
            batches = pq.ParquetFile(path).iter_batches(
                batch_size=12, columns=["image", "image_url", "data_split"]
            )
            for batch in batches:
                new = {}
                for record in batch.to_pylist():
                    rows += 1
                    if record["data_split"] != "val":
                        raise ValueError(
                            f"Unexpected split in frozen validation file {path}"
                        )
                    image = record["image"]
                    name, data = image["path"], image["bytes"]
                    signature = sha256(data).hexdigest(), record["image_url"]
                    if name not in ledger:
                        new[name] = data
                    if ledger.setdefault(name, signature) != signature:
                        raise ValueError(
                            f"Inconsistent repeated image identity at {name}"
                        )
                for name, identity in zip(
                    new, pool.map(visual_identity, new.values()), strict=True
                ):
                    h, url = ledger[name]
                    if identity["image_sha256"] != h:
                        raise ValueError(
                            f"Decoded and encoded identities disagree at {name}"
                        )
                    metadata[name] = {
                        "source_image_id": name,
                        "image_url": url,
                        "identity": identity,
                    }
            print(
                f"{path.name} complete, {len(metadata)} distinct VAL images", flush=True
            )
    if (rows, len(metadata)) != (2801, 500):
        raise ValueError(
            "Expected the complete four-shard cached validation image inventory"
        )
    return metadata


def compare(train_rows, val):
    exact, url_to_name, near = defaultdict(set), defaultdict(set), NearIndex()
    for name, witness in val.items():
        identity = witness["identity"]
        for key in HASH_KEYS:
            exact[identity[key]].add(name)
        if witness["image_url"]:
            url_to_name[witness["image_url"]].add(name)
        near.add(identity["dhash64"], identity["image_size"], name)
    matches, train = {}, {}
    for row in train_rows:
        name = row["source_image_id"]
        if train.setdefault(name, row) != row:
            raise ValueError(
                f"Training image conflicts across source partitions: {name}"
            )
    if len(train) != 2879:
        raise ValueError(
            "Expected 2,879 unique TRAIN parents across the 2,881 registered rows"
        )
    for name, row in train.items():
        identity, url = row["identity"], row["image_url"]
        witnesses = {
            "same_name": [name] if name in val else [],
            "same_url": sorted(url_to_name[url]),
            "same_encoded_or_rgb": sorted(
                set().union(*(exact[identity[key]] for key in HASH_KEYS))
            ),
            "near_dhash_aspect_match": near.match(
                identity["dhash64"], identity["image_size"]
            ),
        }
        if any(witnesses.values()):
            matches[name] = witnesses
    return matches, len(train)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    started = monotonic()
    val_pin, train_pin = verify_freeze(VAL), verify_freeze(TRAIN)
    shards = sorted(
        Path(row["path"])
        for row in read(VAL / "freeze.json")["files"]
        if row["path"].endswith(".parquet")
    )
    if len(shards) != 4:
        raise ValueError("Expected exactly four previously cached validation shards")
    source = read(TRAIN / "report.json")
    val = val_inventory(shards)
    matches, train_parents = compare(source["rows"], val)
    OUT.mkdir(exist_ok=False)
    script = Path(copy2(__file__, OUT / Path(__file__).name))
    report = OUT / "report.json"
    save(
        report,
        {
            "scope": "Complete local earlier VAL image inventory against the TRAIN 08–23 image identity-only catalog.",
            "val_source_freeze_sha256": val_pin,
            "train_source_freeze_sha256": train_pin,
            "val_original_questions": 2801,
            "val_unique_images": 500,
            "train_inventory_rows": len(source["rows"]),
            "train_unique_parents": train_parents,
            "cross_split_match_count": len(matches),
            "cross_split_matches": matches,
            "val_images": list(val.values()),
            "elapsed_seconds": monotonic() - started,
            "image_downloads": 0,
            "model_response_reads": 0,
            "gpu_requests": 0,
        },
    )
    inputs = (
        script,
        report,
        VAL / "freeze.json",
        TRAIN / "freeze.json",
        TRAIN / "report.json",
        *shards,
    )
    save(OUT / "freeze.json", {"files": [pin(path) for path in inputs]})
    print(verify_freeze(OUT), matches, flush=True)


if __name__ == "__main__":
    main()
