"""Register and acquire a validation-only 32-app ScreenQA source trial."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import hashlib
from io import BytesIO
from pathlib import Path
from shutil import copy2

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import screenqa_native_connected_reserve_source as stock
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT, BASE = stock.ROOT, stock.old
REG = ROOT / "cpu_screenqa_validation32_prereg_20261203"
ACQUIRED = ROOT / "cpu_screenqa_validation32_acquired_20261203"
SEED = "screenqa-original-validation32-distinct-app-native-100k-20261203-v1"
QUOTA = {"horizontal": 10, "mixed": 11, "vertical": 11}
STRATA = tuple(QUOTA)
RESERVE_SHA = "2d4fdbdc741eb2ac7a07c62af2d68cf1664a0334bd4ba5ce27ccf3d47639579c"


def rank(*parts):
    return sha256("/".join((SEED, *(str(x) for x in parts))).encode()).hexdigest()


def stratum(pair, frame):
    a, b = (entry["human_bbox_xyxy"] for entry in pair)
    dx, dy = (abs(a[i] + a[i + 2] - b[i] - b[i + 2]) / (2 * frame[i]) for i in (0, 1))
    return ("vertical" if dx <= .10 else "horizontal" if dy <= .04 else "mixed"), dx, dy


def metadata(split="validation"):
    index = BASE.OUT / f"official/answers_and_bboxes_{split}.json"
    aliases = BASE.OUT / f"official/short_answers_{split}.json"
    original = read(index)
    by_id = {(r["image_id"], r["question"]): r for r in original}
    short = {(r["image_id"], r["question"]): r["ground_truth"] for r in read(aliases)}
    offsets = {}
    for idx, row in enumerate(original):
        offsets.setdefault(row["image_id"], idx)
    return index, aliases, by_id, short, offsets


def freeze_roster(out):
    if (verify_freeze(stock.SUPPLY), verify_freeze(BASE.OUT), verify_freeze(stock.OUT)) != (
            stock.SUPPLY_SHA, stock.OLD_SHA, RESERVE_SHA):
        raise ValueError("Existing author data and optical registries do not match the pinned source")
    pool = stock.SUPPLY / "report.json"
    initial = read(pool)["candidate_pairs"]
    first = {row["app_package"] for row in initial if row["previous_optical_screen"]}
    second = {row["app_package"] for row in read(stock.OUT / "report.json")["pages"]}
    index, aliases, authors, _, _ = metadata()
    candidates = []
    for entry in initial:
        if entry["split"] != "validation" or entry["app_package"] in first | second:
            continue
        sid, pair = entry["screen_id"], entry["pair"]
        row = authors[sid, pair[0]["question"]]
        layout, dx, dy = stratum(pair, (row["image_width"], row["image_height"]))
        candidates.append({**entry, "target_spatial_stratum": layout, "center_dx_fraction": dx, "center_dy_fraction": dy,
                           "seed_rank": rank(layout, entry["app_package"], sid, *(f["question"] for f in pair))})
    chosen, apps = [], set()
    for kind in STRATA:
        unique = {}
        for row in sorted((r for r in candidates if r["target_spatial_stratum"] == kind), key=lambda r: r["seed_rank"]):
            app = row["app_package"]
            if app not in apps:
                unique.setdefault(app, row)
        if len(unique) < QUOTA[kind]:
            raise ValueError(f"Insufficient previously untouched {kind} app packages")
        slots = list(unique.values())[:QUOTA[kind]]
        chosen.extend(slots)
        apps.update(row["app_package"] for row in slots)
    if len(chosen) != 32 or len(apps) != 32 or {r["split"] for r in chosen} != {"validation"}:
        raise ValueError("Expected a 32-app validation-only cohort")
    prereg = {"scope": "Bounded outcome-free feasibility pilot. The original test split supplies no rows or calibration.",
              "seed": SEED, "rank": "SHA256 of the fixed salt, spatial stratum, app package, numeric screen ID and both unchanged questions.",
              "target_strata": QUOTA,
              "layout": "Original numeric-box centers normalized by the source dimensions. Vertical if dx<=0.10, otherwise horizontal if dy<=0.04, otherwise mixed.",
              "app_deduplication": "One screen and original pair per package; exclude all packages from prior two acquisition pilots. "
                                   "Draw horizontal then mixed then vertical so lower-supply strata fill first.",
              "source_rules": "Each pinned mirror row must match the two exact original question strings and image path. Both rows must supply "
                              "the same encoded JPEG and original author image dimensions. Exclude project or within-draw exact/approximate visual matches. "
                              "Keep the selected denominator if acquisition or geometry fails.",
              "source_eligibility": "Both author numeral regions, optionally tightened to an overlapping confident native OCR span, must transcribe exactly. "
                                    "Exclude either value recognized again at any disjoint source location, including weak exact-value evidence; "
                                    "blind full-screen visual repeat inspection is still required.",
              "role_rule": "From the full and overlapping native strip OCR, choose the highest ranked confident independent printed line with an exact "
                           "question-exclusive nonnumeric role phrase near the corresponding number, excluding a line that includes another printed numeral. "
                           "Rank source spatial proximity and lexical specificity before optical measurement; one registered role per field.",
              "layout_rules": "72 whole-screen visual tokens and 14 per original contiguous local crop. Keep both source digits fixed across low, true label, "
                              "and same-support signed-patch dose sham. Both numeric OCR probes exact in all arms; the role must be exact on true only. "
                              "No extra detected numeral inside either crop. Do not substitute another screen or question after selection.",
              "pilot_threshold_to_extend": 4, "candidate_pairs_before_draw": len(candidates),
              "candidate_app_packages_before_draw": len({r['app_package'] for r in candidates}),
              "previous_source_freeze_sha256": RESERVE_SHA, "source_supply_sha256": stock.SUPPLY_SHA,
              "selected": chosen, "question_model_outcomes_are_a_selection_input": False, "model_requests": 0}
    out.mkdir(exist_ok=False)
    report = out / "protocol_and_roster.json"
    save(report, prereg)
    deps = {report, pool, stock.SUPPLY / "freeze.json", BASE.OUT / "freeze.json", stock.OUT / "freeze.json",
            stock.OUT / "report.json", index, aliases, Path(copy2(__file__, out / Path(__file__).name))}
    save(out / "freeze.json", {"files": [pin(f) for f in sorted(deps)]})
    print("Validation ScreenQA prereg", QUOTA, verify_freeze(out), flush=True)


def acquire(reg, out, split="validation", additional_identity_reports=()):
    pin_reg = verify_freeze(reg)
    if not hasattr(hashlib, "file_digest"):
        hashlib.file_digest = BASE.locator_tools.compat_file_digest
    spec = read(reg / "protocol_and_roster.json")
    index, aliases, authors, short, offsets = metadata(split)
    tasks, rows = [], {}
    source_rejections = {}
    for item in spec["selected"]:
        sid = item["screen_id"]
        rows[sid] = item
        try:
            fields = [BASE.official_number(authors[sid, f["question"]], short[sid, f["question"]]) for f in item["pair"]]
        except (KeyError, ValueError) as failure:
            source_rejections[sid] = {
                "parent": f"ScreenQA_{split}:RICO:{sid}", "screen_id": sid, "split": split,
                "target_spatial_stratum": item["target_spatial_stratum"], "app_package": item["app_package"],
                "registered_pair": item["pair"], "source_receipt": {"author_numeric_annotation_rejected": str(failure)},
            }
            continue
        tasks.append((split, sid, offsets[sid], fields))
    with ThreadPoolExecutor(10) as pool:
        loaded = list(pool.map(stock.index_and_fetch, tasks))
    print(f"{split} ScreenQA raw mirror", sum(payload is not None for _, payload, _ in loaded), "/", len(tasks), flush=True)
    detector = BASE.locator.Locator()
    model, model_deps = BASE.locator_tools.ocr.model_files()
    reader = BASE.locator_tools.ocr.recognizer(model)
    scope, broad, history_deps, historical = BASE.locator_tools.supply.intake.old_identities()
    previous = [(BASE.OUT, "decoded_identity"), (stock.OUT, "identity"), *additional_identity_reports]
    for folder, identifier in previous:
        for row in read(folder / "report.json")["pages"]:
            if ident := row.get(identifier):
                broad.add(row["parent"], ident, str(folder / "report.json"))
    out.mkdir(exist_ok=False)
    assets = out / "raw"
    assets.mkdir()
    near, evidence = NearIndex(), dict(source_rejections)
    counts = Counter(registered_app_packages=len(rows), author_numeric_annotation_rejected=len(source_rejections))
    for (split, sid, _, fields), payload, proof in loaded:
        parent = f"ScreenQA_{split}:RICO:{sid}"
        entry = rows[sid]
        row = {"screen_id": sid, "parent": parent, "split": split, "source_receipt": proof,
               "target_spatial_stratum": entry["target_spatial_stratum"], "app_package": entry["app_package"],
               "registered_pair": fields}
        evidence[sid] = row
        if payload is None:
            counts["source_unavailable_or_mismatch"] += 1
            continue
        counts["matching_source_screens_fetched"] += 1
        identity = visual_identity(payload)
        prior = BASE.locator_tools.supply.intake.historical_match(
            {"parent": parent, "source_url": "", "source_image_id": f"RICO/{sid}.jpg"}, identity, scope, broad)
        overlap = near.match(identity["dhash64"], identity["image_size"])
        row.update(known_project_identity_match=prior, duplicate_within_reserve=overlap, identity=identity)
        if prior or overlap:
            counts["source_identity_exclusions"] += 1
            continue
        dimensions = fields[0]["shape"]
        if dimensions != fields[1]["shape"] or identity["image_size"] != dimensions:
            counts["native_dimension_exclusions"] += 1
            continue
        near.add(identity["dhash64"], identity["image_size"], parent)
        raw = assets / f"{sid}.jpg"
        raw.write_bytes(payload)
        with Image.open(BytesIO(payload)) as encoded:
            image = encoded.convert("RGB")
        row["source_file"] = {"path": str(raw), "sha256": sha256(payload).hexdigest(), "wh": list(image.size), "rgb_sha256": rgb_sha(image)}
        row["full_recognized_words"], row["full_detection"], row["tiled_native_detection"] = stock.tiled_evidence(image, detector, reader)
        for f in fields:
            f["source_independent_ocr"] = BASE.locator_tools.ocr.witness.transcribe(*reader, image.crop(f["registered_bbox_xyxy"]))
        counts["native_rasters_screened"] += 1
        if counts["native_rasters_screened"] % 8 == 0:
            print(f"{split} ScreenQA independent OCR", counts["native_rasters_screened"], flush=True)
    report = out / "report.json"
    save(report, {"counts": counts, "pages": [evidence[sid] for sid in rows], "preregistered_roster_sha256": pin_reg, "historical_catalog": historical,
                  "outcomes_consulted": False, "vlm_requests": 0})
    deps = {report, index, aliases, reg / "freeze.json", reg / "protocol_and_roster.json", Path(stock.__file__),
            Path(detector.metadata["model_path"]), *model_deps, *history_deps, *assets.glob("*.jpg"),
            Path(copy2(__file__, out / Path(__file__).name))}
    deps.update(folder / "report.json" for folder, _ in previous)
    save(out / "freeze.json", {"files": [pin(f) for f in sorted(deps)]})
    print(f"{split} ScreenQA acquisition", dict(counts), verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--roster", type=Path, default=REG)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-roster", action="store_true")
    modes.add_argument("--acquire", action="store_true")
    opts = cli.parse_args()
    if opts.freeze_roster:
        freeze_roster((opts.out or REG).resolve())
    else:
        acquire(opts.roster.resolve(strict=True), (opts.out or ACQUIRED).resolve())
