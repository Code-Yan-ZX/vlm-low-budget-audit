"""Materialize the seven previously withheld TRAIN parents for independent blind review."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_keep_where.data import visual_identity
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_crossed as crossed
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


SUPPLY = crossed.supply
INPUT = SUPPLY.ROOT / "cpu_infovqa_field_natural_holdout_intake_20261203"
OUTPUT = SUPPLY.ROOT / "cpu_infovqa_field_natural_holdout_reserve_intake_20261203"
INPUT_FREEZE = "6c45fb1de87d7d2c42a6cc90ce8771146c5264e62d7528d3c2c01953ee15b424"
INPUT_FILENAMES = {"manifest.json", "stage.json", "train_manifest.json", "window.json"}
HASH_FIELDS = ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")


def recent_input_audit(roster, identities, roots, primary_receipt):
    probes = {}
    for name, pair in roster.items():
        ident = identities[name]["identity"]
        parent = identities[name]["parent"]
        ids = [item["id"] for item in pair["items"]]
        ids.extend(("TF-" + SUPPLY.ranked(parent)[:12].upper(),
                    *("TQ-" + SUPPLY.ranked(item["id"])[:12].upper() for item in pair["items"])))
        probes[name] = [value.encode() for value in (name, parent, *ids, *(ident[key] for key in HASH_FIELDS))]
    checked = []
    for root in roots:
        for path in sorted(root.rglob("*.json")):
            if (path.name not in INPUT_FILENAMES or len(path.relative_to(root).parts) > 6
                    or {"analysis", "evaluation", "source_snapshot", "hf_cache", "research_archive"}.intersection(path.parts)
                    or (path != primary_receipt and path.stat().st_mtime_ns < primary_receipt.stat().st_mtime_ns)):
                continue
            payload = path.read_bytes()
            matches = [name for name, tokens in probes.items() if any(token in payload for token in tokens)]
            if matches:
                raise ValueError(f"Withheld identity referenced by project input inventory {path}: {matches}")
            checked.append({"path": str(path), "sha256": sha256(payload).hexdigest(), "size": len(payload)})
    if str(primary_receipt) not in {row["path"] for row in checked}:
        raise ValueError("Primary 24-parent panel inventory was not checked")
    return checked


def original_rows(roster):
    by_shard = defaultdict(set)
    for pair in roster.values():
        for item in pair["items"]:
            by_shard[item["source_parquet"]].add(item["source_row"])
    return {path: SUPPLY.intake.parquet_rows(Path(path), indices) for path, indices in by_shard.items()}


def bind_pair(name, pair, audited, rows):
    raster, words = None, None
    by_id = None
    for item in pair["items"]:
        row = rows[item["source_parquet"]][item["source_row"]]
        payload = row["image"]["bytes"]
        if raster is None:
            raster = payload
            size, words = SUPPLY.dataset.word_annotations(raster, row["ocr"])
            by_id = {word["id"]: word for word in words}
        if ((row["image"]["path"], row["data_split"], row["questionId"], row["question"], row["answers"], row["image_url"], payload)
                != (name, "train", item["question_id"], item["question"], item["answers"], item["source_url"], raster)
                or any(by_id[item[key]["id"]] != item[key] for key in ("label", "value"))):
            raise ValueError(f"Official source changed for {item['id']}")
    if visual_identity(raster) != audited or list(size) != audited["image_size"]:
        raise ValueError(f"The withheld physical identity changed for {name}")
    return raster, words


def prepare(source, out):
    digest = verify_freeze(source)
    if digest != INPUT_FREEZE or out.exists():
        raise ValueError("Expected the original immutable holdout or a new output directory")
    report_path, original_manifest = source / "report.json", source / "manifest.json"
    report, first = read(report_path), read(original_manifest)
    names = report["withheld_by_limit"]
    scanned = {row["source_image_id"]: row for row in report["identity_audit"]}
    if (len(names) != len(set(names)) or len(names) != 7 or report["model_outcomes_used"] or report["vlm_requests"]
            or any(scanned[name]["known_duplicate_witnesses"] for name in names)
            or set(names) & {row["source_image_id"] for row in first["pairs"]}):
        raise ValueError("Withheld roster differs from the prespecified unmaterialized remainder")
    roster = {name: report["all_geometry_pairs"][name][0] for name in names}
    roots = (SUPPLY.ROOT.parent, SUPPLY.dataset.INNOVATION, SUPPLY.dataset.OLD)
    checked = recent_input_audit(roster, scanned, roots, original_manifest)
    rows = original_rows(roster)
    bound = {name: bind_pair(name, pair, scanned[name]["identity"], rows) for name, pair in roster.items()}
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    snap = Path(copy2(__file__, out / Path(__file__).name))
    items, pairs, review_packets = [], [], []
    for offset in range(0, len(names), crossed.PARENTS_PER_BATCH):
        batch = out / "review" / f"batch_{offset // crossed.PARENTS_PER_BATCH + 1:02d}"
        (batch / "images").mkdir(parents=True)
        public = []
        for name in names[offset:offset + crossed.PARENTS_PER_BATCH]:
            pair, audited = roster[name], scanned[name]
            parent, identity = audited["parent"], audited["identity"]
            chart_id = "RF-" + SUPPLY.ranked("reserve/" + parent)[:12].upper()
            payload, words = bound[name]
            raw_path = out / "raw" / (chart_id + identity["suffix"])
            raw_path.write_bytes(payload)
            with Image.open(BytesIO(payload)) as image:
                source_rgb = image.convert("RGB")
                orientation = image.getexif().get(274, 1)
            raw = {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(source_rgb.size),
                   "rgb_sha256": rgb_sha(source_rgb), "dhash64": identity["dhash64"], "exif_orientation": orientation}
            plain = Path("images") / f"{chart_id}_chart.jpg"
            overview = crossed.val.chart_view(source_rgb, (0, 0, *source_rgb.size), (), (1600, 1800))
            overview.save(batch / plain, quality=92, subsampling=0)
            blind_ids, question_ids = [], []
            for item in pair["items"]:
                blind_id = "RQ-" + SUPPLY.ranked("reserve/" + item["id"])[:12].upper()
                material = {**item, "parent": parent, "raw": raw, "source_wh": list(source_rgb.size),
                            "source_image_id": name, "source_encoded_sha256": identity["image_sha256"],
                            "original_answer_aliases": item["answers"], "official_ocr_words": words, "blind_id": blind_id,
                            "blind_parent_id": chart_id, "source_identity": identity, "review_batch": batch.name,
                            "source_model_exposure": "clear_in_checked_project_catalogs"}
                items.append(material)
                public.append(crossed.val.stimulus(source_rgb, batch, material, str(plain)))
                blind_ids.append(blind_id)
                question_ids.append(item["id"])
            pair_id = "RP-" + SUPPLY.ranked("reserve/" + "/".join(question_ids))[:12].upper()
            pairs.append({"blind_pair_id": pair_id, "blind_parent_id": chart_id, "blind_ids": blind_ids,
                          "source_image_id": name, "original_question_pair": question_ids,
                          "shared_roi_if_available": pair["shared_roi_if_available"],
                          "preferred_layout_architectures": pair.get("preferred_layout_architectures", []),
                          "preferred_two_roi_source_boxes": pair.get("preferred_two_roi_source_boxes")})
        save(batch / "stimuli.json", {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [pin(path) for path in sorted(batch.rglob("*")) if path.is_file()]})
        review_packets.append({"batch": batch.name, "questions": len(public), "freeze_sha256": verify_freeze(batch)})
    pair_index = out / "review" / "pair_index.json"
    save(pair_index, {"pairs": [{key: row[key] for key in ("blind_pair_id", "blind_parent_id", "blind_ids")} for row in pairs]})
    common = {key: report[key] for key in ("source_repository", "source_release", "source_split", "source_model_exposure",
                                           "model_outcomes_used", "training", "vlm_requests")}
    save(out / "manifest.json", {**common, "items": items, "pairs": pairs, "review_packets": review_packets,
                                 "review_pair_index": str(pair_index), "source_intake_freeze_sha256": digest})
    save(out / "report.json", {**common, "source_intake_freeze_sha256": digest, "fixed_original_order": names,
                               "source_shards": sorted(rows), "inherited_physical_audit": [scanned[name] for name in names],
                               "recent_input_inventories": checked, "recent_input_identity_matches": 0,
                               "qwen3_qwen25_geometry_pairs": sum(len(row["preferred_layout_architectures"]) == 2 for row in pairs),
                               "crossed_only_pairs": sum(not row["preferred_layout_architectures"] for row in pairs),
                               "preregistered_before_primary_answers": "parent order and primary geometry only",
                               "stage": "blind referent admission pending"})
    pins = {source / "freeze.json", report_path, original_manifest, snap, Path(crossed.val.__file__), *map(Path, rows)}
    pins.update(path for path in out.rglob("*") if path.is_file())
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)] + checked})
    frozen = verify_freeze(out)
    status(out, "complete", freeze_sha256=frozen, prepared=len(items), model_requests=0)
    print(f"Frozen {len(pairs)} withheld parents, {len(items)} original questions, {len(checked)} checked input inventories: {frozen}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    options = parser.parse_args()
    prepare(options.source.resolve(strict=True), options.out.resolve())
