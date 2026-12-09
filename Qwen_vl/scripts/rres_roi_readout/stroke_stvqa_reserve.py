"""Enumerate source-band confirmation candidates without reading new image bodies."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze


BUCKET = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
QUEUE = BUCKET / "cpu_stvqa_transfer_candidates_20261202/review_queue.json"
OUTPUT = BUCKET / "cpu_stroke_stvqa_reserve_20261202"
SALT = "stroke-source-band-stvqa-reserve-20261202"


def identity_receipts():
    for directory in sorted(BUCKET.glob("cpu_stvqa_*")):
        if directory == QUEUE.parent:
            continue
        for pattern in ("private_index.json", "manifest.json", "physical_audit.json"):
            yield from sorted(directory.rglob(pattern))


def main():
    manifest = QUEUE.with_name("manifest.json")
    source_freeze = verify_freeze(QUEUE.parent)
    queue = read(QUEUE)
    if queue["candidate_manifest_sha256"] != sha(manifest) or queue["candidate_freeze_sha256"] != source_freeze:
        raise ValueError("Archived strict queue does not match candidate metadata")
    eligible_ids = {key for ids in queue["all_ordered_eligible_ids_by_band"].values() for key in ids}
    receipts = list(identity_receipts())
    exposed = set()
    for path in receipts:
        data = read(path)
        rows = data.get("items", []) if isinstance(data, dict) else data
        exposed.update(row["parent"] for row in rows if isinstance(row, dict) and row.get("parent"))
    by_band = {name: [] for name in queue["all_ordered_eligible_ids_by_band"]}
    for row in read(manifest)["items"]:
        if row["id"] in eligible_ids and row["parent"] not in exposed:
            uid = sha256(f"{SALT}/{row['height_band']}/{row['parent']}".encode()).hexdigest()
            by_band[row["height_band"]].append({"id": row["id"], "parent": row["parent"], "rank_sha256": uid})
    for rows in by_band.values():
        rows.sort(key=lambda row: (row["rank_sha256"], row["id"]))
    counts = Counter(row["parent"] for rows in by_band.values() for row in rows)
    if not counts or set(counts.values()) != {1} or set(counts) & exposed:
        raise ValueError("Reserve is empty or has overlapping parent IDs")
    OUTPUT.mkdir(exist_ok=False)
    source = OUTPUT / Path(__file__).name
    copy2(__file__, source)
    census = OUTPUT / "report.json"
    report = {"scope": "Availability census only. No new images, QA outcomes, or model execution. Physical fingerprint and blind referent checks pending.",
              "known_exposure_parent_count": len(exposed), "source_metadata_freeze_sha256": source_freeze,
              "rank_salt": SALT, "eligible_parents_by_height_band": {key: len(value) for key, value in by_band.items()},
              "ordered_metadata_reserve": by_band}
    save(census, report)
    files = (source, census, manifest, QUEUE, QUEUE.parent / "freeze.json", *receipts)
    save(OUTPUT / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in files]})
    print(report["eligible_parents_by_height_band"], verify_freeze(OUTPUT))


if __name__ == "__main__":
    main()
