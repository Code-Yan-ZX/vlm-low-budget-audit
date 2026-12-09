"""Freeze the first eight SlideVQA candidate pages and their independent CPU OCR."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from shutil import copy2
import hashlib

from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as prior
from scripts.rres_roi_readout import infovqa_field_ocr_strata as ocr
from scripts.rres_roi_readout import slidevqa_field_supply as supply
from scripts.rres_roi_readout.stroke_filter_prepare import pin


SOURCE = supply.OUTPUT
SOURCE_SHA = "f097cc5c937ff6678f29942707bb8923bd8e9a4eb3e1b836b4323ceac8b2e99d"
OUT = supply.ROOT / "outputs/rres_roi_readout/cpu_slidevqa_field_intake_20261203"
CATALOG = supply.ROOT.parent.parent / "EADP/Qwen_vl/outputs/context_substitution/run_20261116/data/history_registry.json"
IDENTITY_KEYS = ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")
LIMIT = 8


def metadata_identities(value):
    if isinstance(value, dict):
        if all(key in value for key in (*IDENTITY_KEYS, "dhash64", "image_size")):
            yield value
        for element in value.values():
            if isinstance(element, (dict, list)):
                yield from metadata_identities(element)
    elif isinstance(value, list):
        for element in value:
            if isinstance(element, (dict, list)):
                yield from metadata_identities(element)


def history(inventories):
    catalog = read(CATALOG)
    encoded, pixels = set(catalog["bytes"]), set(catalog["pixels"])
    near = NearIndex()
    refs, identity_files = set(), {}
    for entry in inventories:
        path = Path(entry["path"])
        if not path.is_file() or sha(path) != entry["sha256"]:
            continue
        found = False
        for row in metadata_identities(read(path)):
            encoded.add(row["image_sha256"])
            pixels.update(row[key] for key in IDENTITY_KEYS[1:])
            identity = (row["dhash64"], *row["image_size"])
            if identity not in refs:
                refs.add(identity)
                near.add(row["dhash64"], row["image_size"], str(path))
            found = True
        if found:
            identity_files[str(path)] = entry["sha256"]
    return encoded, pixels, near, len(refs), identity_files


def run(source, out):
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = prior.compat_file_digest
    if verify_freeze(source) != SOURCE_SHA or out.exists():
        raise ValueError("Expected the exact author-source metadata freeze and a new output directory")
    r = read(source / "report.json")
    exclude = {d["doc_id"] for d in r["source_archive_identity_hits"]}
    ranked = sorted((row for row in r["broad_same_slide_candidates"] if row["doc_id"] not in exclude),
                    key=lambda row: sha256(f"{row['doc_id']}/{row['page']}".encode()).hexdigest())[:LIMIT]
    out.mkdir(exist_ok=False)
    probes = supply.try_public_images(ranked, out)
    prior_probes = {(row["doc_id"], row["page"]): row for row in r["public_image_url_probes"]}
    encoded, pixels, near, near_count, fingerprints = history(r["archive_inventory_hashes"])
    detector, (reader_path, reader_deps) = locator.Locator(), ocr.model_files()
    recognizer = ocr.recognizer(reader_path)
    rows, assets = [], []
    for rank, (probe, candidate) in enumerate(zip(probes, ranked, strict=True), 1):
        row = {**candidate, "rank": rank, "acquisition": probe}
        rows.append(row)
        if "path" not in probe:
            continue
        path = Path(probe["path"])
        assets.append(path)
        raw = path.read_bytes()
        ident = visual_identity(raw)
        historic = prior_probes.get((probe["doc_id"], probe["page"]))
        if historic and "sha256" in historic and historic["sha256"] != ident["image_sha256"]:
            raise ValueError("A public slide raster changed between pilot and intake")
        matches = {"exact_encoded": ident["image_sha256"] in encoded,
                   "decoded_rgb": any(ident[key] in pixels for key in IDENTITY_KEYS[1:]),
                   "near_rgb_dhash": near.match(ident["dhash64"], ident["image_size"])}
        row.update(identity=ident, history=matches)
        if any(matches.values()):
            continue
        with Image.open(path) as src:
            words, _ = prior.detect_words(src.convert("RGB"), detector, recognizer)
        row["cpu_ocr"] = words
    saved, code = (out / name for name in ("intake.json", Path(__file__).name))
    save(saved, {"source_freeze_sha256": SOURCE_SHA, "source_commit": r["release_commit"],
                 "fixed_rank_count": len(rows), "history_registry": {"path": str(CATALOG), "sha256": sha(CATALOG)},
                 "history_fingerprint_counts": [len(encoded), len(pixels), near_count],
                 "fingerprint_input_receipts": fingerprints, "rows": rows, "gold_answer_fields_read": False,
                 "vlm_requests": 0, "scope": "Original slide-image identity and independent OCR before field adjudication."})
    copy2(__file__, code)
    files = {saved, code, source / "freeze.json", source / "report.json", CATALOG, *assets,
             Path(prior.__file__), Path(supply.__file__), *reader_deps, locator.MODEL_PATH}
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(files)]})
    print("SlideVQA first eight image attempts", dict(Counter(row["acquisition"].get("http_status") for row in rows)),
          "OCR pages", sum("cpu_ocr" in row for row in rows), "freeze", verify_freeze(out))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=SOURCE)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    run(args.source.resolve(strict=True), args.out.resolve())


if __name__ == "__main__":
    main()
