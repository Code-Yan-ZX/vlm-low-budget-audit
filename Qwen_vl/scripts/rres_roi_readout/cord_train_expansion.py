"""Fetch only the 18 remaining frozen CORD TRAIN rows by publisher ZIP range."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryFile
from zipfile import ZipFile

from PIL import Image
import requests

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import bind


QWEN = Path(__file__).resolve().parents[2]
BASE = QWEN / "outputs/rres_roi_readout"
FIRST = BASE / "cpu_cord_ranged_archive_access_20261202"
WIDE = BASE / "cpu_cord_field_competition_wide16_20261202"
SQUARE = BASE / "cpu_cord_field_competition_feasibility_20261202"
OUT = BASE / "cpu_cord_ranged_archive_expansion_20261202"
PROTOCOL = QWEN.parent / "docs/rres_cord_digit_swap_pilot_20261202.md"
MAX_BYTES = 72 * 1024 * 1024
FIRST_SHA = "f3fcee4e9400cc0be18d8ba8d46590307e770b1cdce13f6c9f0f76bcf90bd90a"
ROSTER_SHA = "a6febe780ded394a2638bf08422bd57867c7e6122368576d07add9eaa9fe600b"


def load_archive_code():
    source = FIRST / "access.py"
    spec = spec_from_file_location("cord_publisher_archive", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT
    module.PROOFS = OUT / "provenance"
    return module


def cached_catalog(archives):
    catalog = {}
    paths = []
    for archive, (_, size, offset, expected) in archives.items():
        path = FIRST / "provenance" / f"{archive}.central.bin"
        paths.append(path)
        with TemporaryFile() as sparse:
            sparse.truncate(size)
            sparse.seek(offset)
            sparse.write(path.read_bytes())
            sparse.flush()
            with ZipFile(sparse) as reader:
                entries = reader.infolist()
        if len(entries) != expected or {item.filename for item in entries} & catalog.keys():
            raise ValueError(f"Unexpected frozen ZIP directory for {archive}")
        for item in entries:
            catalog[item.filename] = {"archive": archive, "member": item.filename, "local_header": item.header_offset,
                                      "size": item.file_size, "compressed_size": item.compress_size,
                                      "method": item.compress_type, "crc32": f"{item.CRC:08x}"}
    return catalog, paths


def main():
    if verify_freeze(FIRST) != FIRST_SHA or verify_freeze(WIDE) != ROSTER_SHA:
        raise ValueError("The source or frozen CORD TRAIN roster has changed")
    verify_freeze(FIRST / "provenance")
    source_pin = verify_freeze(SQUARE)
    source = load_archive_code()
    roster = read(WIDE / "roster.json")
    ranked = roster["train_screen_materialization_queue_ids"]
    ids = ranked[6:24]
    if (len(ranked) != len(set(ranked)) or len(ids) != 18 or any(not key.startswith("train/") for key in ranked)
            or ranked[:6] != [row["id"] for row in read(FIRST / "manifest.json")["items"]]):
        raise ValueError("Expected exactly the untouched 18 TRAIN rows after the first six")
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "provenance").mkdir()
    copy2(PROTOCOL, OUT / "protocol.md")
    plan = OUT / "plan.json"
    save(plan, {"phase": "selected_before_all_CORD_model_outcomes", "ranked_candidate_ids": ids,
                "wide_roster_sha256": ROSTER_SHA, "first_intake_sha256": FIRST_SHA, "max_image_payload_bytes": MAX_BYTES,
                "protocol_sha256": sha(OUT / "protocol.md"), "opened_holdout_ids": 0})
    catalog, central_paths = cached_catalog(source.ARCHIVES)
    candidates = {row["id"]: row for row in roster["rows"]}
    projection = {row["file"]: row for row in read(SQUARE / "source.json")["receipts"]}

    def prove(key):
        try:
            return source.prove_item(candidates[key], projection, catalog), None
        except (ValueError, OSError, requests.RequestException) as error:
            return None, {"id": key, "source_identity_error": str(error)}

    with ThreadPoolExecutor(max_workers=6) as pool:
        receipts = list(pool.map(prove, ids))
    proofs = [row for row, _ in receipts if row is not None]
    errors = [error for _, error in receipts if error is not None]
    total = sum(row["png"]["compressed_size"] for row in proofs)
    check = OUT / "provenance/proof.json"
    save(check, {"stage": "identity_proof_before_pixels", "candidate_ids": ids, "items": proofs, "excluded": errors,
                 "planned_png_bytes": total, "download_spec": source.SOURCE_LINK,
                 "wide_roster_freeze_sha256": ROSTER_SHA, "square_source_freeze_sha256": source_pin})
    dependencies = [Path(__file__).resolve(), FIRST / "access.py", FIRST / "freeze.json",
                    FIRST / "provenance/freeze.json", WIDE / "freeze.json", SQUARE / "freeze.json", plan,
                    OUT / "protocol.md", *central_paths, *sorted((OUT / "provenance").glob("*.json"))]
    save(OUT / "provenance/freeze.json", {"files": [bind(path) for path in dependencies]})
    proof_digest = verify_freeze(OUT / "provenance")
    if total > MAX_BYTES:
        raise ValueError(f"Bounded plan exceeded: {total} projected PNG bytes")
    (OUT / "raw").mkdir()

    def download(proof):
        raster = proof["png"]
        try:
            payload, span = source.unpack_payload(raster, source.MAX_PNG_MEMBER)
            with Image.open(BytesIO(payload)) as image:
                wh = list(image.size)
                if image.format != "PNG" or wh != proof["published_wh"]:
                    raise ValueError("Author PNG geometry differs from the v2 metadata")
                image.verify()
            path = OUT / "raw" / Path(raster["member"]).name
            path.write_bytes(payload)
            return {"id": proof["id"], "raw_file": str(path.relative_to(OUT)), "raw_sha256": sha(path),
                    "raw_width_height": wh, "publisher_file": proof["publisher_file"],
                    "publisher_v2_row": proof["publisher_v2_row"], "annotation_sha256": proof["annotation_sha256"],
                    "crc32": raster["crc32"], "v0_archive_member": raster["member"],
                    "publisher_origin": {"author_v0_archive": raster["archive"], "png_payload_range": span,
                                         "v0_jpeg_or_png_header_verified": "PNG", "png_bytes": len(payload),
                                         "v2_and_v0_ocr_identity_proof": str(check.relative_to(OUT)),
                                         "bytewise_v2_payload_equivalence_tested": False}}, None
        except (ValueError, OSError, requests.RequestException) as error:
            return None, {"id": proof["id"], "image_identity_error": str(error)}

    with ThreadPoolExecutor(max_workers=6) as pool:
        acquired = list(pool.map(download, proofs))
    rows = [row for row, _ in acquired if row is not None]
    errors.extend(error for _, error in acquired if error is not None)
    manifest = OUT / "manifest.json"
    save(manifest, {"stage": "remaining_train_originals_verified", "candidate_ids": ids, "items": rows,
                    "excluded": errors, "all_rows_are_train": True, "holdout_rows_opened": 0, "gpu_requests": 0,
                    "proof_freeze_sha256": proof_digest, "wide_roster_freeze_sha256": ROSTER_SHA,
                    "compressed_source_image_bytes": sum(row["publisher_origin"]["png_payload_range"]["length"] for row in rows)})
    save(OUT / "freeze.json", {"files": [bind(path) for path in
         [*dependencies, manifest, OUT / "provenance/freeze.json", *(OUT / row["raw_file"] for row in rows)]]})
    print(f"Verified {len(rows)}/18 publisher TRAIN receipts. Freeze {verify_freeze(OUT)}", flush=True)


if __name__ == "__main__":
    main()
