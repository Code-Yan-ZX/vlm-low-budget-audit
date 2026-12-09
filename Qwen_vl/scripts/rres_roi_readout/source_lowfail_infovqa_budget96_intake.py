"""Verify and materialize the frozen InfographicVQA parents for blind review."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from math import ceil, floor
from pathlib import Path
from shutil import copy2

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageOps

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_budget96_intake as stock
from scripts.rres_roi_readout import source_lowfail_infovqa_budget96_window as window
from scripts.rres_roi_readout.stroke_filter_prepare import rgb_sha


OUTPUT = window.OUTPUT.with_name("cpu_source_lowfail_infovqa_budget96_intake_20261202")
BATCH_SIZE = 12
COLUMNS = ["image", "ocr", "answers", "questionId", "image_url", "question", "data_split"]


def parquet_rows(path, indices):
    source = pq.ParquetFile(path)
    found = {}
    offset = 0
    for group in range(source.num_row_groups):
        end = offset + source.metadata.row_group(group).num_rows
        wanted = [index for index in indices if offset <= index < end]
        if wanted:
            table = source.read_row_group(group, columns=COLUMNS)
            found.update((index, table.slice(index - offset, 1).to_pylist()[0]) for index in wanted)
        offset = end
    if set(found) != set(indices):
        raise ValueError(f"Missing frozen rows in {path}")
    return found


def verify_row(item, row):
    image = row["image"]
    payload = image["bytes"]
    actual = (row["questionId"], image["path"], row["image_url"], row["question"], row["answers"],
              row["data_split"], sha256(payload).hexdigest())
    expected = (item["question_id"], item["source_image_id"], item["source_url"], item["question"],
                item["original_answer_aliases"], "train", item["source_encoded_sha256"])
    if actual != expected or item["answers"] != row["answers"]:
        raise ValueError(f"Pinned parquet identity changed at {item['id']}")
    size, words = window.word_annotations(payload, row["ocr"])
    targets = [word for word in words if word["normalized"] == item["answer_normalized"]]
    if (list(size) != item["source_wh"] or targets != [item["ocr_target_evidence"]]
            or targets[0]["bbox"] != item["ocr_bbox_xywh"]):
        raise ValueError(f"Pinned OCR geometry changed at {item['id']}")
    neighbor_ids = {word["id"] for word in item["layout"]["projected_neighbors"]}
    if not neighbor_ids <= {word["id"] for word in words}:
        raise ValueError(f"Pinned OCR neighbors changed at {item['id']}")
    relevant_words = [word for word in words if word["id"] in neighbor_ids or word in targets]
    return payload, relevant_words


def old_identities():
    # Load the inventories already bound by the frozen selection and the later ST-VQA physical catalog.
    info, _, pins, inherited = window.history()
    excluded, historical_pins, earlier, _ = stock.exposure()
    broad, receipts, fingerprints = stock.intake.prior.historical_registry(excluded)
    latest = stock.OUTPUT / "physical_audit.json"
    verify_freeze(latest.parent)
    earlier[latest] = read(latest)["attempts"]
    pins.update(historical_pins | {latest, latest.parent / "freeze.json"})
    for path, attempts in earlier.items():
        for row in attempts:
            identity = row.get("identity")
            if isinstance(identity, dict) and stock.IDENTITY_FIELDS <= identity.keys():
                broad.add(row["parent"], identity, f"{path}#{row['id']}")
        fingerprints[str(path)] = sha(path)
    pins.update(Path(path) for path in fingerprints)
    return info, broad, pins, {"InfographicVQA": inherited, "broader_prior_catalog": receipts,
                               "prior_physical_inventory_sha256": fingerprints}


def historical_match(item, identity, info, broad):
    witness = broad.near.match(identity["dhash64"], identity["image_size"])
    first = broad.reason(item["parent"], identity)
    second = info.reason({**identity, "parent_id": item["parent"], "source_image_id": item["source_image_id"],
                          "image_url": item["source_url"]})
    return {name: result for name, result in (("broader_prior_catalog", first), ("prior_InfographicVQA", second),
                                              ("broader_dhash_witness", witness)) if result}


def marked_view(source, bounds, box, max_size):
    view = ImageOps.contain(source.crop(bounds), max_size, Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = box
    pad = 4
    sx, sy = view.width / (bounds[2] - bounds[0]), view.height / (bounds[3] - bounds[1])
    marked = (floor((x0 - bounds[0]) * sx) - pad, floor((y0 - bounds[1]) * sy) - pad,
              ceil((x1 - bounds[0]) * sx) + pad, ceil((y1 - bounds[1]) * sy) + pad)
    ImageDraw.Draw(view).rectangle(marked, outline="#ec1159", width=3)
    return view


def export_case(out, review, item, payload, identity):
    candidate_id = "IV-" + sha256(f"InfographicVQA/referent/v1/{item['parent']}".encode()).hexdigest()[:12].upper()
    (out / "raw").mkdir(exist_ok=True)
    path = out / "raw" / f"{candidate_id}{identity['suffix']}"
    path.write_bytes(payload)
    with Image.open(BytesIO(payload)) as original:
        source = original.convert("RGB")
        orientation = original.getexif().get(274, 1)
    left, top, width, height = item["ocr_bbox_xywh"]
    right, bottom = left + width, top + height
    dx = max(width * 3, source.width * 0.16)
    dy = max(height * 5, source.height * 0.09)
    local = (max(0, floor(left - dx)), max(0, floor(top - dy)),
             min(source.width, ceil(right + dx)), min(source.height, ceil(bottom + dy)))
    box = (left, top, right, bottom)
    artifacts = {"full_image": ("full", (0, 0, *source.size), (1700, 2100)),
                 "detail_image": ("detail", local, (1350, 1250))}
    public = {}
    for key, (label, bounds, max_size) in artifacts.items():
        relative = Path("images") / f"{candidate_id}_{label}.jpg"
        marked_view(source, bounds, box, max_size).save(review / relative, quality=92, subsampling=0)
        public[key] = str(relative)
    raw = {"path": str(path), "sha256": sha(path), "wh": list(source.size),
           "rgb_sha256": rgb_sha(source), "exif_orientation": orientation}
    return {**item, "candidate_id": candidate_id, "blind_id": candidate_id, "raw": raw,
            "raw_rel": str(Path("../../raw") / path.name), "review_batch": review.name,
            "duplicate_status": "clear_in_checked_catalogs", "source_identity": identity, **public}


def public_batch(review, rows):
    stock.TOOLS.contact_sheets(review, rows)
    stimuli_path = review / "stimuli.json"
    stimuli = read(stimuli_path)
    lookup = {row["blind_id"]: row for row in rows}
    for row in stimuli["items"]:
        material = lookup[row["blind_id"]]
        row.update((key, material[key]) for key in ("candidate_id", "full_image", "detail_image"))
    save(stimuli_path, stimuli)
    paths = sorted(path for path in review.rglob("*") if path.is_file())
    save(review / "freeze.json", {"files": [stock.TOOLS.entry(path) for path in paths]})
    return {"batch": review.name, "prepared": len(rows), "stimuli_sha256": sha(stimuli_path),
            "review_freeze_sha256": verify_freeze(review)}


def materialize(in_dir, out):
    freeze_sha = verify_freeze(in_dir)
    manifest_path = in_dir / "window.json"
    manifest = read(manifest_path)
    items = manifest["items"]
    if (manifest["vlm_requests"] or manifest["training"] or len(items) != 76
            or len({row["parent"] for row in items}) != 76
            or [row["rank"] for row in items] != list(range(1, 77))):
        raise ValueError("The frozen 76-parent rank or exposure contract changed")
    out.mkdir(exist_ok=False)
    status(out, "historical_identity_check", attempted=0, prepared=0, vlm_requests=0)
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    info, broad, pins, catalogs = old_identities()
    rows_by_shard = defaultdict(list)
    for item in items:
        rows_by_shard[item["source_parquet"]].append(item["source_row"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetching = {shard: pool.submit(parquet_rows, shard, indices) for shard, indices in rows_by_shard.items()}
        source_rows = {shard: result.result() for shard, result in fetching.items()}
    selected = NearIndex()
    encoded, rgb = {}, {}
    attempts, prepared, batches = [], [], []
    for offset in range(0, len(items), BATCH_SIZE):
        review = out / "review" / f"batch_{offset // BATCH_SIZE + 1:02d}"
        (review / "images").mkdir(parents=True)
        batch = []
        for item in items[offset:offset + BATCH_SIZE]:
            row = source_rows[item["source_parquet"]][item["source_row"]]
            payload, relevant_words = verify_row(item, row)
            identity = visual_identity(payload)
            audit = {key: item[key] for key in ("id", "parent", "rank", "source_parquet", "source_row",
                                                "historical_fingerprint_scan_known", "strict_geometry_flag")}
            audit["identity"] = identity
            attempts.append(audit)
            if identity["image_size"] != item["source_wh"] or identity["image_sha256"] != item["source_encoded_sha256"]:
                raise ValueError(f"Source pixel decode changed at {item['id']}")
            if matches := historical_match(item, identity, info, broad):
                audit.update(duplicate_status="historical_duplicate", rejected="historical_duplicate", matches=matches)
                continue
            image_sha = identity["image_sha256"]
            pixel_shas = {identity[key] for key in ("pixel_sha256", "qwen_rgb_pixel_sha256")}
            pixel_matches = sorted({rgb[digest] for digest in pixel_shas if digest in rgb})
            near = selected.match(identity["dhash64"], identity["image_size"])
            if image_sha in encoded or pixel_matches or near:
                audit.update(duplicate_status="within_window_duplicate", rejected="within_window_duplicate",
                             matches={"encoded_rank": encoded.get(image_sha), "rgb_ranks": pixel_matches,
                                      "dhash_witness": near})
                continue
            encoded[image_sha] = item["rank"]
            for digest in pixel_shas:
                rgb[digest] = item["rank"]
            selected.add(identity["dhash64"], identity["image_size"], str(item["rank"]))
            material = export_case(out, review, {**item, "official_ocr_words": relevant_words}, payload, identity)
            audit.update(duplicate_status=material["duplicate_status"], blind_id=material["blind_id"])
            batch.append(material)
        batches.append(public_batch(review, batch))
        prepared.extend(batch)
        status(out, "staging_blind_review", attempted=len(attempts), prepared=len(prepared),
               review_batches=len(batches), vlm_requests=0)
        print(f"{review.name}: {len(batch)} candidates in {review / 'stimuli.json'}", flush=True)
    physical = out / "physical_audit.json"
    index = out / "private_index.json"
    save(physical, {"attempts": attempts, "rejections": Counter(row["rejected"] for row in attempts if "rejected" in row),
                    "window_freeze_sha256": freeze_sha, "window_sha256": sha(manifest_path), "catalogs": catalogs,
                    "batches": batches, "decoded_source_count": len(attempts), "vlm_requests": 0, "training": False})
    save(index, {"items": prepared, "attempted": len(attempts), "prepared": len(prepared),
                 "window_freeze_sha256": freeze_sha, "window_sha256": sha(manifest_path), "vlm_requests": 0,
                 "training": False, "blind_referent_review_status": "pending",
                 "known_older_automated_fingerprint_scan_count": sum(row["historical_fingerprint_scan_known"]
                                                                       for row in prepared)})
    pins.update({snapshot, in_dir / "freeze.json", manifest_path, in_dir / "exclusion_audit.json",
                 *(path for path in out.rglob("*") if path.is_file() and path.name != "status.json")})
    save(out / "freeze.json", {"files": [stock.TOOLS.entry(path) for path in sorted(pins)]})
    pin = verify_freeze(out)
    status(out, "complete", attempted=len(attempts), prepared=len(prepared), freeze_sha256=pin, vlm_requests=0)
    print(f"Verified {len(prepared)} of {len(attempts)} for blind review with intake SHA {pin}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--window", type=Path, default=window.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    materialize(args.window.resolve(), args.output.resolve())
