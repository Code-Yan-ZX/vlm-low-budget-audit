"""Materialize frozen TRAIN label/value contrasts with crossed authentic questions."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import combinations
from pathlib import Path
from shutil import copy2
import sys

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import UPSTREAM, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout import source_lowfail_infovqa_field_val_intake as val
from scripts.rres_roi_readout.stroke_filter_prepare import box_from_xywh, pin, project_box, rgb_sha
from scripts.rres_roi_readout.stroke_ring_grid_prepare import lattice_closure


OUTPUT = supply.ROOT / "cpu_infovqa_field_train_crossed_intake_20261202"
PARENTS_PER_BATCH = 4
MATERIALIZE_LIMIT = 24


def clean_layout(target, label, words, frame):
    geometry = supply.base.native_closures(target, label, frame)
    if geometry is None:
        return None
    source, fit, origin = (geometry[key] for key in ("source_box", "fit_wh", "origin_xy"))
    cells = set().union(*(supply.cells(geometry[key]) for key in ("value_closure_xyxy", "label_closure_xyxy")))
    for word in words:
        if word["id"] in (target["id"], label["id"]) or not supply.base.VALUE.fullmatch(word["normalized"]):
            continue
        x0, y0, x1, y1 = project_box(box_from_xywh(word["bbox"]), source, fit, origin)
        bounds = [max(origin[0], int(x0)), max(origin[1], int(y0)),
                  min(origin[0] + fit[0], int(x1 + .999)), min(origin[1] + fit[1], int(y1 + .999))]
        if bounds[0] < bounds[2] and bounds[1] < bounds[3] and cells & supply.cells(lattice_closure(bounds, 28)):
            return None
    return geometry


def roster(questions, wordsets, smart_resize, renderer):
    result = {}
    for parent, group in questions.items():
        if len(group) < 2:
            continue
        frame, words = wordsets[parent]
        eligible = []
        for row in group:
            query = set(supply.WORD.findall(supply.dataset.normalize(row["question"])))
            options = [(label, layout) for label in row["label_options"]
                       if (layout := clean_layout(row["value"], label, words, frame)) is not None]
            if options:
                eligible.append((row, query, options))
        pairs = []
        for (a, a_query, a_options), (b, b_query, b_options) in combinations(eligible, 2):
            if a["value"]["normalized"].replace(",", "") == b["value"]["normalized"].replace(",", ""):
                continue
            left = [(word, layout) for word, layout in a_options if word["normalized"] not in b_query]
            right = [(word, layout) for word, layout in b_options if word["normalized"] not in a_query]
            if not left or not right:
                continue
            choices = [min(options, key=lambda row: (row[1]["source_center_distance"], row[0]["id"]))
                       for options in (left, right)]
            items = []
            for row, (label, layout) in zip((a, b), choices, strict=True):
                geom = supply.dataset.geometry(frame, row["value"]["bbox"], smart_resize, renderer)
                if geom is None:
                    break
                items.append({key: value for key, value in row.items() if key != "label_options"}
                             | {"label": label, "layout": layout, "geometry": geom})
            if len(items) != 2:
                continue
            shared = supply.union_layout([word for item in items for word in (item["value"], item["label"])],
                                         words, frame)
            pairs.append({"items": items, "shared_roi_if_available": shared})
        if pairs:
            result[parent] = sorted(pairs, key=lambda pair: supply.ranked("/".join(item["id"] for item in pair["items"])))
    return result


def prefer_eight_token_pairs(available, wordsets, renderer):
    from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as two_roi

    qualifications = {}
    for parent, pairs in available.items():
        frame, words = wordsets[parent]
        alternatives = {}
        chosen = None
        for architectures in (tuple(two_roi.PATCHES), ("qwen3",)):
            for pair in pairs:
                pair_options = []
                for item in pair["items"]:
                    key = item["id"], item["label"]["id"], architectures
                    if key not in alternatives:
                        alternatives[key] = two_roi.options(item, words, frame, architectures, renderer)
                    pair_options.append(alternatives[key])
                if selected := two_roi.choose_pair(*pair_options):
                    chosen = pair
                    pair["preferred_layout_architectures"] = list(architectures)
                    pair["preferred_two_roi_source_boxes"] = [entry.source for entry in selected]
                    break
            if chosen is not None:
                break
        if chosen is None:
            qualifications[parent] = "crossed"
        else:
            qualifications[parent] = "qwen3_qwen25" if len(chosen["preferred_layout_architectures"]) == 2 else "qwen3"
            available[parent] = [chosen, *(entry for entry in pairs if entry is not chosen)]
    return qualifications, Path(two_roi.__file__)


def materialize(source, out, shard_start, shard_stop, limit, *, previous=None, prefer_two_roi=False):
    shards, release = supply.pin_shards(source, range(shard_start, shard_stop))
    if out.exists():
        raise FileExistsError(out)
    info, broad, pins, inherited = supply.intake.old_identities()
    prior_names, prior_hashes, prior_near, val_pins = supply.prior_val()
    pins.update(val_pins)
    old = supply.INFOVQA_TRAIN_EXPOSURE / "physical_audit.json"
    verify_freeze(old.parent)
    pins.update({old, old.parent / "freeze.json"})
    for identity in read(old)["attempts"]:
        broad.add(identity["parent"], identity["identity"], str(old))
        prior_names.add(identity["parent"].rsplit(":", 1)[-1])
    previous_size, previous_pin = 0, None
    if previous:
        previous_pin = verify_freeze(previous)
        report = previous / "report.json"
        previous_pool = read(report)
        if (previous_pool["source_split"] != "TRAIN" or previous_pool["source_release"] != supply.dataset.REVISION
                or previous_pool["model_outcomes_consulted"] or previous_pool["model_requests"]):
            raise ValueError("Expected an audited prior TRAIN pool of source identities")
        for prior in previous_pool["rows"]:
            identity = prior["identity"]
            broad.add(prior["parent"], identity, str(report))
            prior_names.add(prior["source_image_id"])
            info.byte.add(identity["image_sha256"])
            if prior["image_url"]:
                info.urls.add(prior["image_url"])
        previous_size = len(previous_pool["rows"])
        pins.update({report, previous / "freeze.json"})
    questions, payloads, words, counts = supply.scan(shards, prior_names, info)
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    renderer = supply.dataset.stock.TOOLS.frozen_renderer()
    available = roster(questions, words, smart_resize, renderer)
    counts["crossed_crop_candidate_parents"] = len(available)
    counts["crossed_crop_candidate_pairs"] = sum(map(len, available.values()))
    counts["one_joint_roi_candidate_parents"] = sum(any(pair["shared_roi_if_available"] is not None for pair in pairs)
                                                     for pairs in available.values())
    print(f"Optical census {dict(counts)}", flush=True)
    if prefer_two_roi:
        qualified, geometry_source = prefer_eight_token_pairs(available, words, renderer)
        pins.add(geometry_source)
        for geometry_kind in ("qwen3_qwen25", "qwen3", "crossed"):
            counts[f"priority_{geometry_kind}_parents"] = sum(value == geometry_kind for value in qualified.values())
        print(f"Priority 8+8 geometry census {dict(counts)}", flush=True)
    else:
        qualified = dict.fromkeys(available, "crossed")
    out.mkdir(exist_ok=False)
    (out / "raw").mkdir()
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    within, local_hashes = NearIndex(), {}
    priority = {quality: index for index, quality in enumerate(("qwen3_qwen25", "qwen3", "crossed"))}
    ordered = sorted(available, key=lambda parent: (priority[qualified[parent]], supply.ranked(parent)))
    withheld, selected, audit = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        decodes = pool.map(visual_identity, (payloads[name] for name in ordered))
        for name, identity in zip(ordered, decodes, strict=True):
            checks = []
            hashes = {identity[key] for key in ("image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256")}
            if identity["image_size"] != list(words[name][0]):
                raise ValueError(f"Decoded geometry disagrees with registered header on {name}")
            parent = "InfoVQA_TRAIN:image:" + name
            if (exact := sorted({prior_hashes[digest] for digest in hashes & prior_hashes.keys()})):
                checks.append(("val_exact", exact))
            if (near := prior_near.match(identity["dhash64"], identity["image_size"])):
                checks.append(("val_dhash", near))
            probe = {"parent": parent, "source_url": available[name][0]["items"][0]["source_url"], "source_image_id": name}
            if (history := supply.intake.historical_match(probe, identity, info, broad)):
                checks.append(("project_history", history))
            if (exact := sorted({local_hashes[digest] for digest in hashes & local_hashes.keys()})):
                checks.append(("within_exact", exact))
            if (near := within.match(identity["dhash64"], identity["image_size"])):
                checks.append(("within_dhash", near))
            audit.append({"parent": parent, "source_image_id": name, "known_duplicate_witnesses": checks,
                          "identity": identity})
            if checks:
                continue
            within.add(identity["dhash64"], identity["image_size"], parent)
            local_hashes.update(dict.fromkeys(hashes, parent))
            if len(selected) == limit:
                withheld.append(name)
            else:
                selected.append((name, identity))
    counts["admissible_identity_checked_parents"] = len(selected) + len(withheld)
    counts["staged_parents"] = len(selected)
    prepared, pairs, review_packets = [], [], []
    for offset in range(0, len(selected), PARENTS_PER_BATCH):
        batch = out / "review" / f"batch_{offset // PARENTS_PER_BATCH + 1:02d}"
        (batch / "images").mkdir(parents=True)
        public = []
        for name, identity in selected[offset:offset + PARENTS_PER_BATCH]:
            parent = "InfoVQA_TRAIN:image:" + name
            uid = "TF-" + supply.ranked(parent)[:12].upper()
            raw_path = out / "raw" / (uid + identity["suffix"])
            raw_path.write_bytes(payloads[name])
            with Image.open(BytesIO(payloads[name])) as image:
                source_rgb = image.convert("RGB")
                orientation = image.getexif().get(274, 1)
            raw = {"path": str(raw_path), "sha256": sha(raw_path), "wh": list(source_rgb.size),
                   "rgb_sha256": rgb_sha(source_rgb), "dhash64": identity["dhash64"], "exif_orientation": orientation}
            plain = Path("images") / f"{uid}_chart.jpg"
            val.chart_view(source_rgb, (0, 0, *source_rgb.size), (), (1600, 1800)).save(batch / plain,
                                                                                   quality=92, subsampling=0)
            # One deterministic primary pair per image. Alternatives stay in the private geometry report.
            pair = available[name][0]
            blind_ids, original_ids = [], []
            for item in pair["items"]:
                blind = "TQ-" + supply.ranked(item["id"])[:12].upper()
                material = {**item, "parent": parent, "raw": raw, "source_wh": list(source_rgb.size),
                            "source_image_id": name, "source_encoded_sha256": identity["image_sha256"],
                            "original_answer_aliases": item["answers"], "official_ocr_words": words[name][1],
                            "blind_id": blind, "blind_parent_id": uid, "source_identity": identity,
                            "review_batch": batch.name, "source_model_exposure": "clear_in_checked_project_catalogs"}
                prepared.append(material)
                public.append(val.stimulus(source_rgb, batch, material, str(plain)))
                blind_ids.append(blind)
                original_ids.append(item["id"])
            pair_id = "TP-" + supply.ranked("/".join(original_ids))[:12].upper()
            pairs.append({"blind_pair_id": pair_id, "blind_parent_id": uid, "blind_ids": blind_ids,
                          "source_image_id": name, "original_question_pair": original_ids,
                          "shared_roi_if_available": pair["shared_roi_if_available"],
                          **({"preferred_layout_architectures": pair.get("preferred_layout_architectures", []),
                              "preferred_two_roi_source_boxes": pair.get("preferred_two_roi_source_boxes")}
                             if prefer_two_roi else {})})
        stimuli = batch / "stimuli.json"
        save(stimuli, {"items": public, "vlm_requests": 0, "model_outcomes_read": False})
        save(batch / "freeze.json", {"files": [pin(path) for path in sorted(batch.rglob("*")) if path.is_file()]})
        review_packets.append({"batch": batch.name, "questions": len(public), "freeze_sha256": verify_freeze(batch)})
        status(out, "building_review_packets", prepared=len(prepared), model_requests=0)
        print(f"Frozen {stimuli} with {len(public)} rows", flush=True)
    pair_index = out / "review" / "pair_index.json"
    save(pair_index, {"pairs": [{key: row[key] for key in ("blind_pair_id", "blind_parent_id", "blind_ids")}
                              for row in pairs]})
    common = {"source_model_exposure": "clear_in_checked_project_catalogs", "seed": supply.SALT,
              "source_repository": "lmms-lab-encoder/DocVQA", "source_release": supply.dataset.REVISION,
              "source_split": "TRAIN", "independent_confirmation": True, "model_outcomes_used": False,
              "training": False, "vlm_requests": 0}
    save(out / "manifest.json", {**common, "items": prepared, "pairs": pairs, "review_packets": review_packets,
                                 "review_pair_index": str(pair_index)})
    ranking = ("Predefined common-architecture 8+8, Qwen3-only 8+8, then crossed; fixed SHA parent rank within tiers"
               if prefer_two_roi else "Fixed SHA order per parent, first geometry-passing original pair per parent")
    save(out / "report.json", {**common, "counts": counts, "identity_audit": audit, "withheld_by_limit": withheld,
                               "source_shards": list(range(shard_start, shard_stop)), "prior_catalog": inherited,
                               "previous_pool_parents": previous_size, "previous_pool_sha256": previous_pin,
                               "ranking": ranking,
                               "contrast": "Two original questions cross the same local receptor and arms; per-field native value-label groups are disjoint",
                               "all_geometry_pairs": available, "status": "referent review pending"})
    pins.update({*shards, release, snapshot, Path(val.__file__), Path(supply.__file__), Path(supply.base.__file__),
                 Path(supply.dataset.__file__), Path(supply.intake.__file__), supply.dataset.stock.TOOLS.RENDERER})
    pins.update(path for path in out.rglob("*") if path.is_file() and path.name != "status.json")
    save(out / "freeze.json", {"files": [pin(path) for path in sorted(pins)]})
    digest = verify_freeze(out)
    status(out, "complete", freeze_sha256=digest, prepared=len(prepared), model_requests=0)
    print(f"TRAIN cohort frozen: {len(pairs)} parents, {len(prepared)} original questions, {digest}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=supply.INPUT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--shard-start", type=int, default=8)
    parser.add_argument("--shard-stop", type=int, default=16)
    parser.add_argument("--limit", type=int, default=MATERIALIZE_LIMIT)
    parser.add_argument("--previous-index", type=Path)
    parser.add_argument("--prefer-two-roi", action="store_true")
    args = parser.parse_args()
    previous = args.previous_index.resolve(strict=True) if args.previous_index else None
    materialize(args.source.resolve(strict=True), args.out.resolve(), args.shard_start, args.shard_stop, args.limit,
                previous=previous, prefer_two_roi=args.prefer_two_roi)
