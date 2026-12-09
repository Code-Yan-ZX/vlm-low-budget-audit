"""Fingerprint the whole preceding InfographicVQA TRAIN shard pool without QA."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUTPUT = supply.ROOT / "cpu_infovqa_field_train_08_15_identity_pool_20261203"


def fingerprint(shards, out):
    seen, metadata, count = {}, {}, Counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path in shards:
            questions = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=24, columns=["image", "image_url", "data_split"]):
                incoming = {}
                for row in batch.to_pylist():
                    questions += 1
                    if row["data_split"] != "train":
                        raise ValueError(f"Unexpected source split in {path}")
                    name, payload = row["image"]["path"], row["image"]["bytes"]
                    digest = sha256(payload).hexdigest()
                    if seen.setdefault(name, digest) != digest:
                        raise ValueError(f"Original image identity conflicts at {name}")
                    if name not in metadata:
                        incoming[name] = payload, row["image_url"]
                decoded = pool.map(visual_identity, (payload for payload, _ in incoming.values()))
                for (name, (_, url)), identity in zip(incoming.items(), decoded, strict=True):
                    if identity["image_sha256"] != seen[name]:
                        raise ValueError(f"Image decoder and encoded bytes differ at {name}")
                    metadata[name] = {"source_image_id": name, "image_url": url,
                                      "parent": "InfoVQA_TRAIN:image:" + name, "identity": identity}
            count[path.name] = questions
            print(f"Fingerprinted {path.name}, distinct prior parent count {len(metadata)}", flush=True)
    out.mkdir(exist_ok=False)
    source_file = Path(copy2(__file__, out / Path(__file__).name))
    report = out / "report.json"
    save(report, {"source_split": "TRAIN", "source_release": supply.dataset.REVISION,
                  "shards": list(count), "questions_by_shard": count, "source_questions": count.total(),
                  "parents": len(metadata), "model_outcomes_consulted": False, "model_requests": 0, "training": False,
                  "rows": list(metadata.values())})
    paths = {source_file, report, Path(supply.__file__), *shards}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(paths)]})
    print("Prior corpus identity freeze", verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=supply.INPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    shards, _ = supply.pin_shards(args.source.resolve(strict=True), range(8, 16))
    fingerprint(shards, args.out.resolve())
