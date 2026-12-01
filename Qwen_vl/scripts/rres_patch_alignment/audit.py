"""Independent audit of raster ancestry, native requests, and paired field accuracy."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np
from PIL import Image


NATIVE = ("center_a", "patch_14", "center_b", "merge_28")
PHASES = (*NATIVE, "upsample")
EDITED = "edited_field"
OFFSETS = dict(zip(NATIVE, (-7, 0, 7, 14)))
FIXED_CAP = 16
FAMILY_SEED = 20261127
DRAW_COUNT = 20_000
EPS = 1e-9
IS_SHA = re.compile(r"[0-9a-f]{64}").fullmatch


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    file_hash = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            file_hash.update(chunk)
    return file_hash.hexdigest()


def rgb_digest(array):
    return sha256(array.tobytes()).hexdigest()


def load_view(view):
    path = Path(view["image_path"])
    check(path.is_absolute() and digest(path) == view["image_sha256"], f"Image bytes differ: {path}")
    with Image.open(path) as image:
        check(image.format == "PNG" and image.mode == "RGB", f"Expected RGB PNG: {path}")
        pixels = np.asarray(image).copy()
    check(list(pixels.shape[1::-1]) == view["wh"] and rgb_digest(pixels) == view["rgb_sha256"],
          f"Decoded raster differs: {path}")
    return pixels


def canvas(view):
    width, height = view["wh"]
    check(width >= 28 and height >= 28 and width % 28 == height % 28 == 0,
          f"Unexpected Qwen grid: {view['wh']}")
    budget, grid = (height // 28) * (width // 28), [[1, height // 14, width // 14]]
    check(view.get("grid", grid[0]) == grid[0] and view.get("visual_tokens", budget) == budget,
          f"Recorded canvas metadata differs: {view}")
    return grid, budget


def normalized(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    compact = " ".join(folded.split())
    return compact.rstrip(".!?").rstrip()


def group_edits(items, targets):
    family, natural = defaultdict(list), []
    for uid, item in items.items():
        if item["cohort"] == "natural":
            natural.append(uid)
        else:
            check(item["cohort"] == EDITED, f"Unexpected cohort for {uid}")
            family[item["parent"]].append(uid)
    check(bool(family), "No edited families in the frozen roster")
    for parent, pair in family.items():
        check(len(pair) == 2 and len({items[i]["variant"] for i in pair}) == 2,
              f"Expected two distinct versions for {parent}")
        p, q = pair
        check(all(items[p][key] == items[q][key] for key in ("question", "prompt", "dataset")),
              f"Edited pair did not preserve the shared question interface: {parent}")
        left, right = (normalized(targets[uid]["exact_answer"]) for uid in pair)
        check(len(left) == len(right) and sum(a != b for a, b in zip(left, right)) == 1,
              f"Ground truth does not differ by exactly one character: {parent}")
    check(len({items[uid]["parent"] for uid in natural}) == len(natural),
          "Multiple natural questions share a parent on the paired panel")
    return family, natural


def get_roster(run):
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    targets = read(run / "data/targets_private.json")["targets"]
    check(len(items) == len(manifest["items"]) and items.keys() == targets.keys(),
          "Manifest IDs or targets differ")
    return manifest, items, targets


def bounds(mask):
    yy, xx = mask.nonzero()
    check(len(xx) > 0, "Expected a nonempty altered pixel region")
    return [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]


def encloses(outer, inner):
    return outer[0] <= inner[0] < inner[2] <= outer[2] and outer[1] <= inner[1] < inner[3] <= outer[3]


def moved(box, dx, dy):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def straddles(box, axis, size):
    return (box[axis + 2] - 1) // size - box[axis] // size


def visual_window(box):
    return [box[0] // 112, box[1] // 112] if all(straddles(box, axis, 112) == 0 for axis in (0, 1)) else None


def shifted(raster, xy):
    return np.roll(raster, shift=tuple(reversed(xy)), axis=(0, 1))


def stock_pixels(item, wh):
    path = Path(item["source_image_path"])
    check(path.is_absolute() and digest(path) == item["source_image_sha256"], f"Original bytes differ: {path}")
    with Image.open(path) as source:
        check(source.mode == "RGB" and list(source.size) == item["source_wh"], f"Source mode or dimensions differ: {path}")
        return np.asarray(source.resize(wh, Image.Resampling.BICUBIC)).copy()


def audit_views(item, expected_ink, field, stock):
    uid, phase, views = item["id"], item["phase"], item["views"]
    expected = set(PHASES) if item["cohort"] == EDITED else {*PHASES, "stock_native"}
    check(set(views) == expected, f"Unexpected raster arm contract for {uid}")
    for view in views.values():
        canvas(view)
    check(len({tuple(views[arm]["wh"]) for arm in NATIVE}) == 1, f"Fixed canvases differ for {uid}")
    dx, dy = phase["translations_xy"]["center_a"]
    center = load_view(views["center_a"])
    unshifted = shifted(center, (-dx, -dy))
    bigger = load_view(views["upsample"])
    height, width = center.shape[:2]
    check(bigger.shape[:2] == (2 * height, 2 * width) and np.array_equal(
        bigger, np.asarray(Image.fromarray(center).resize((2 * width, 2 * height), Image.Resampling.BICUBIC))),
        f"Upsample was not reconstructed solely from center A for {uid}")
    check(views["upsample"]["visual_tokens"] == views["center_a"]["visual_tokens"] * 4,
          f"Upsample budget does not match +2× each axis for {uid}")
    k, sign = {"x": 0, "y": 1}[phase["axis"]], phase["sign"]
    check(sign in (-1, 1) and phase["guard_px"] == 28, f"Invalid phase axis/sign or guard for {uid}")
    placements = phase["translations_xy"]
    rim = phase["guard_px"]
    check(placements.keys() == OFFSETS.keys() and all(type(v) is int and abs(v) <= rim
                                                    for values in placements.values() for v in values),
          f"Invalid integer shifts for {uid}")
    frame_rim = np.ones((height, width), bool)
    frame_rim[rim:-rim, rim:-rim] = False
    border = np.rint(np.median(stock[frame_rim], axis=0)).astype(np.uint8)
    check(border.tolist() == phase["border_rgb"] and np.all(unshifted[frame_rim] == border)
          and rgb_digest(stock) == phase["stock_native_rgb_sha256"], f"Rim or stock RGB witness mismatch for {uid}")
    stock_guard = stock.copy()
    stock_guard[frame_rim] = border
    if item["cohort"] == EDITED:
        x0, y0, x1, y1 = field
        field_mask = np.zeros((height, width), bool)
        field_mask[y0:y1, x0:x1] = True
        check(np.array_equal(stock_guard[~field_mask], unshifted[~field_mask]),
              f"The inpainted edition changed the guarded photo outside its field for {uid}")
    else:
        check(np.array_equal(stock_guard, unshifted) and np.array_equal(stock, load_view(views["stock_native"])),
              f"Natural raster ancestry does not recover stock and guarded versions for {uid}")

    fixed_window = None
    for arm in NATIVE:
        offset = placements[arm]
        check(offset[k] - placements["patch_14"][k] == sign * OFFSETS[arm]
              and offset[1 - k] == placements["patch_14"][1 - k], f"Relative phase geometry differs for {uid}/{arm}")
        observed = center if arm == "center_a" else load_view(views[arm])
        check(np.array_equal(observed, shifted(unshifted, offset)), f"Raster not an exact integer roll for {uid}/{arm}")
        box = moved(expected_ink, *offset)
        halo = (field[0] - 3, field[1] - 3, field[2] + 3, field[3] + 3)
        context = moved(halo, *offset)
        check(encloses((0, 0, width, height), context) and encloses(context, box)
              and np.all(np.asarray([halo[0], halo[1]]) >= rim)
              and halo[2] <= width - rim and halo[3] <= height - rim,
              f"Field or glyph crossed the source guard/canvas for {uid}/{arm}")
        check(box == phase["ink_box_xyxy"][arm] and context == phase["field_box_xyxy"][arm],
              f"Declared glyph/field region does not match the raster placement for {uid}/{arm}")
        seam = {"patch14": straddles(box, k, 14), "merge28": straddles(box, k, 28)}
        check(seam == phase["grid_straddles_moving_axis"][arm]
              == {"patch14": int(arm in ("patch_14", "merge_28")), "merge28": int(arm == "merge_28")},
              f"Expected phase strata do not hold for {uid}/{arm}")
        if item["cohort"] == EDITED:
            check(straddles(box, 1 - k, 14) == 0, f"Edited glyph straddles the perpendicular patch for {uid}/{arm}")
        window = visual_window(context)
        check(window == phase["window_112"]["context"][arm] and window is not None
              and visual_window(box) == phase["window_112"]["ink"][arm]
              and phase["window_112"]["same_window_all_arms"], f"112px window confinement differs for {uid}/{arm}")
        check(fixed_window is None or fixed_window == window, f"Context changed window across phases for {uid}")
        fixed_window = window
    patch = phase["ink_box_xyxy"]["patch_14"]
    midpoint = (patch[k] + patch[k + 2]) // 2
    check(midpoint % 28 == 14 and patch[k] < midpoint < patch[k + 2], f"Patch boundary is not centered for {uid}")
    return unshifted


def audit_rasters(manifest, items, targets, families, natural):
    strata = {EDITED: Counter(), "natural": Counter()}
    source_hashes, phase_hashes = set(), set()
    total_changed = []
    for group in [*families.values(), *((uid,) for uid in natural)]:
        group = sorted(group, key=lambda uid: items[uid]["variant"])
        item = items[group[0]]
        cohort, phase = item["cohort"], item["phase"]
        strata[cohort][f"{phase['axis']}/{phase['sign']}"] += 1
        source_hash = item["source_image_sha256"]
        check(source_hash not in source_hashes, f"Exact source bytes shared across parents for {group[0]}")
        source_hashes.add(source_hash)
        wh = tuple(item["views"]["center_a"]["wh"])
        raw = stock_pixels(item, wh)
        if cohort == EDITED:
            left, right = group
            peer = items[right]
            check(item["variant"] == "a" and peer["variant"] == "b" and phase == peer["phase"]
                  and all(item[key] == peer[key] for key in ("source_image_path", "source_image_sha256", "source_wh")),
                  f"Edited pair metadata differs beyond variant and rendered pixels for {group}")
            edit = phase["edit"]
            field = edit["field_box_native_xyxy"]
            declared_change = edit["changed_rgb_box_native_xyxy"]
            ink_boxes = [*edit["visible_ink_boxes_native_xyxy"].values(), declared_change]
            ink = [min(box[0] for box in ink_boxes), min(box[1] for box in ink_boxes),
                   max(box[2] for box in ink_boxes), max(box[3] for box in ink_boxes)]
            a, b = (audit_views(items[uid], ink, field, raw) for uid in group)
            delta = np.any(a != b, axis=2)
            change = bounds(delta)
            old, new = (targets[uid]["exact_answer"] for uid in group)
            digit, = (i for i, values in enumerate(zip(old, new)) if values[0] != values[1])
            x0, y0, x1, y1 = field
            left_edge, right_edge = (round(x0 + i * (x1 - x0) / len(old)) for i in (digit, digit + 1))
            check(change == declared_change and int(delta.sum()) == edit["changed_rgb_pixels"] >= 12
                  and edit["edited_character_index"] == digit and encloses((left_edge, y0, right_edge, y1), change)
                  and encloses(field, ink) and all(0 < pixels for pixels in edit["visible_ink_pixels"].values())
                  and targets[left]["source_answer"] == targets[right]["source_answer"] == old,
                  f"Actual edited pixel difference does not match the declared character cell for {group}")
            moving_axis = 0 if phase["axis"] == "x" else 1
            for arm in NATIVE:
                mask = shifted(delta, phase["translations_xy"][arm])
                rgb_change_box = bounds(mask)
                check(rgb_change_box == moved(change, *phase["translations_xy"][arm])
                      and straddles(rgb_change_box, moving_axis, 14) == int(arm in ("patch_14", "merge_28"))
                      and straddles(rgb_change_box, moving_axis, 28) == int(arm == "merge_28"),
                      f"Actual changed pixels do not exhibit the registered grid crossing for {group}/{arm}")
            total_changed.append(int(delta.sum()))
        else:
            translation = phase["translations_xy"]["patch_14"]
            field = moved(phase["ink_box_xyxy"]["patch_14"], -translation[0], -translation[1])
            audit_views(item, field, field, raw)
            reference(item)
        phase_hashes.update(view["rgb_sha256"] for uid in group for view in items[uid]["views"].values())
    for cohort, counts in manifest["counts"].items():
        check(strata[cohort] == Counter(counts["strata"]) and sum(strata[cohort].values()) == counts["families"],
              f"Recounted independent family roster differs for {cohort}")
    return {"decoded_rasters": sum(len(item["views"]) for item in items.values()),
            "distinct_rgb_sha256": len(phase_hashes), "source_photos_verified": len(source_hashes),
            "edited_families": len(families), "natural_families": len(natural),
            "strata": {name: dict(counts) for name, counts in strata.items()},
            "edited_changed_rgb_pixels": {"min": min(total_changed), "max": max(total_changed),
                                          "median": float(np.median(total_changed))}}


def reference(item):
    stock = item.get("stock_reference")
    if stock:
        path = Path(stock["image_path"])
        check(digest(path) == stock["image_sha256"], f"Stock source bytes differ: {path}")
        return "_stock_reference", stock["arm"]
    return "_decoded_reference", "native" if "native" in item["views"] else sorted(set(NATIVE) & item["views"].keys())[0]


def ledger_roster(manifest, items, stage):
    expected = {("qa", uid, arm, 0, stage["natural_cap"]) for uid, item in items.items()
                for arm in item["views"]}
    for uid in manifest["gates"]:
        expected.update(("gate", uid, arm, 0, FIXED_CAP)
                        for arm in (*items[uid]["views"], reference(items[uid])[0]))
    for arm in stage["timing_arms"]:
        uids = [uid for uid in manifest["timing"] if arm in items[uid]["views"]]
        if uids:
            expected.add(("warmup", uids[0], arm, 0, FIXED_CAP))
            expected.update(("timing", uid, arm, repeat, FIXED_CAP)
                            for uid, repeat in product(uids, range(stage["timing_repeats"])))
    return expected


def load_ledger(run, expected, freeze_sha, items):
    ledger = run / "requests.sqlite"
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "SQLite integrity check failed")
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        attempt_states = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        check(metadata["freeze_sha256"] == freeze_sha and "started" not in attempt_states,
              "Ledger freeze digest disagrees or unfinished attempt remains")
        attempts = {}
        for *key, payload in db.execute("SELECT kind,id,arm,repeat,cap,payload_json FROM attempts WHERE status='qualified'"):
            check(tuple(key) not in attempts, f"Multiple qualified attempts for {key}")
            attempts[tuple(key)] = payload
        records = {}
        for record_id, kind, uid, dataset, parent, arm, repeat, cap, payload in db.execute(
                "SELECT record_id,kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records"):
            key = (kind, uid, arm, repeat, cap)
            check(key not in records and key in expected and attempts.get(key) == payload,
                  f"Unexpected, duplicate, or unmatched qualified record {key}")
            item, row = items[uid], json.loads(payload)
            check((dataset, parent) == (item["dataset"], item["parent"]) == (row["dataset"], row["parent"])
                  and (row["kind"], row["id"], row["arm"], row["repeat"]) == (kind, uid, arm, repeat)
                  and item["prompt"] == row["prompt"], f"Ledger identity disagrees for {key}")
            raster_arm = reference(item)[1] if arm.startswith("_") else arm
            view = item["views"][raster_arm]
            grid, k = canvas(view)
            check(row["raster_arm"] == raster_arm and row["rgb_sha256"] == view["rgb_sha256"]
                  and row["image_wh"] == view["wh"] and row["actual_keep_tokens"] == row["initial_visual_tokens"] == k
                  and row["image_grid_thw"] == grid and row["pixel_values_shape"][0] == 4 * k
                  and row["vision_calls"] == 1 and row["status"] == "complete"
                  and not row["deadline_exceeded_on_return"] and row["runtime_integrity"]
                  and all(row["runtime_integrity"].values()) and IS_SHA(row["input_ids_sha256"])
                  and row["force_length"] == (kind != "qa") and isinstance(row["text"], str)
                  and 0 < len(row["output_token_ids"]) == row["generated_tokens"] <= cap,
                  f"Incompatible one-encode raster, visual or language interface for {key}")
            if arm != "_stock_reference":
                check(row["source_image_size"] == view["wh"], f"Source canvas mismatch for {key}")
            if kind != "qa":
                check(row["generated_tokens"] == FIXED_CAP and not row["resource"]["resource_competed"]
                      and 0 < row["first_token_seconds"] <= row["elapsed_seconds"],
                      f"Unqualified fixed-length observation for {key}")
            if kind == "gate":
                check(row["first_logits_finite"] and IS_SHA(row["first_logits_sha256"])
                      and IS_SHA(row["embeddings_sha256"]), f"Missing GPU gate hashes for {key}")
            row["record_id"] = record_id
            records[key] = row
    counts = dict(Counter(key[0] for key in records))
    check(records.keys() == attempts.keys() == expected and counts == metadata["expected_counts"],
          "Ledger key coverage differs from independent request roster")
    return records, counts, attempt_states


def audit_gates(run, manifest, items, records):
    result = read(run / "gpu_gates.json")
    visuals = ("input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime")
    identity = (*visuals, "first_logits_sha256", "embeddings_sha256", "output_token_ids", "text", "rgb_sha256")
    rebuilt = {}
    for uid in manifest["gates"]:
        item = items[uid]
        ref, control = reference(item)
        gate_rows = {arm: records["gate", uid, arm, 0, FIXED_CAP] for arm in (*item["views"], ref)}
        baseline, duplicate = gate_rows[control], gate_rows[ref]
        peers = [row for arm, row in gate_rows.items() if arm not in {"upsample", "question_uniform118"}]
        rebuilt[uid] = {
            "identity_exact": all(baseline[key] == duplicate[key] for key in identity),
            "same_visual_and_language_interface": all(row[key] == baseline[key] for row in peers for key in visuals),
            "one_vision_encode": all(row["vision_calls"] == 1 for row in gate_rows.values()),
            "all_finite": all(row["first_logits_finite"] for row in gate_rows.values()),
            "raster_differences_reach_visual_encoder": all(row["rgb_sha256"] == baseline["rgb_sha256"]
                                                          or row["embeddings_sha256"] != baseline["embeddings_sha256"]
                                                          for row in peers),
        }
        check(all(rebuilt[uid].values()), f"GPU gate failed when rebuilt from rows: {uid}")
    check(rebuilt == result, "GPU gate receipt differs from recomputation")
    return rebuilt


def leave_one_out(prediction, target, clean):
    votes = [clean(value) for value in target["answers"]]
    prediction = clean(prediction)
    check(len(votes) == 10, "TextVQA requires all original ten votes")
    occurrences = votes.count(prediction)
    return sum(min(1, (occurrences - int(vote == prediction)) / 3) for vote in votes) / 10


def compare(left, right):
    delta = np.subtract(left, right, dtype=float)
    n = len(delta)
    draws = np.random.default_rng(FAMILY_SEED).integers(n, size=(DRAW_COUNT, n))
    interval = np.percentile(delta[draws].mean(axis=1) * 100, [2.5, 97.5]).tolist()
    positives, negatives = int(np.sum(delta > EPS)), int(np.sum(delta < -EPS))
    return {"n": n, "left_pct": float(np.mean(left) * 100), "right_pct": float(np.mean(right) * 100),
            "delta_pp": float(delta.mean() * 100), "ci95_pp": interval, "gain": positives,
            "loss": negatives, "ties": n - positives - negatives}


def comparisons(vectors):
    a, b, patch, merge, bigger = (np.asarray(vectors[name], dtype=float)
                                  for name in ("center_a", "center_b", "patch_14", "merge_28", "upsample"))
    centers = (a + b) / 2
    return {"center_mean_minus_patch_14": compare(centers, patch), "center_a_minus_patch_14": compare(a, patch),
            "center_b_minus_patch_14": compare(b, patch), "center_b_minus_center_a": compare(b, a),
            "center_mean_minus_merge_28": compare(centers, merge), "patch_14_minus_merge_28": compare(patch, merge),
            "upsample_minus_center_a": compare(bigger, a)}


def equivalent(expected, reported, label="report"):
    if isinstance(expected, dict):
        check(isinstance(reported, dict) and expected.keys() == reported.keys(), f"Fields differ at {label}")
        for key, value in expected.items():
            equivalent(value, reported[key], f"{label}.{key}")
    elif isinstance(expected, (tuple, list)):
        check(isinstance(reported, list) and len(expected) == len(reported), f"List shape differs at {label}")
        for i, (a, b) in enumerate(zip(expected, reported)):
            equivalent(a, b, f"{label}[{i}]")
    elif isinstance(expected, (float, np.floating)):
        check(math.isclose(expected, reported, rel_tol=1e-12, abs_tol=1e-10), f"Statistics differ at {label}")
    else:
        check(expected == reported, f"Values differ at {label}")


def score_ledger(run, items, targets, records, families, natural, stage):
    if natural:
        from scripts.hawk_full.analyze_full import OfficialMetrics

        native_clean = OfficialMetrics().namespace["process_answer"]
    else:
        native_clean = None
    scores = {}
    for (kind, uid, arm, _, _), row in records.items():
        if kind != "qa":
            continue
        target = targets[uid]
        if items[uid]["cohort"] == EDITED:
            score = normalized(row["text"]) == normalized(target["exact_answer"])
        else:
            score = leave_one_out(row["text"], target, native_clean)
        target_for_report = target["exact_answer" if items[uid]["cohort"] == EDITED else "answers"]
        scores[uid, arm] = {"id": uid, "arm": arm, "parent": items[uid]["parent"], "score": score,
                            "text": row["text"], "target": target_for_report, "record_id": row["record_id"],
                            "visual_tokens": row["actual_keep_tokens"]}
    published_rows = read(run / "analysis/scores.json")
    published = {(row["id"], row["arm"]): row for row in published_rows}
    check(len(published_rows) == len(published), "Duplicate reported score identities")
    equivalent(scores, published, "individual_scores")
    accuracy = {arm: [all(scores[uid, arm]["score"] for uid in pair) for pair in families.values()]
                for arm in PHASES}
    axis_members = defaultdict(list)
    for index, pair in enumerate(families.values()):
        phase = items[pair[0]]["phase"]
        axis_members[f"{phase['axis']}/{phase['sign']:+d}"].append(index)
    centers = (np.asarray(accuracy["center_a"], float) + np.asarray(accuracy["center_b"], float)) / 2
    internal = np.asarray(accuracy["patch_14"], float)
    summary = {
        "n": len(families), "comparisons": comparisons(accuracy),
        "both_correct": {arm: sum(values) for arm, values in accuracy.items()},
        "single_version_correct": {arm: sum(scores[uid, arm]["score"] for pair in families.values() for uid in pair)
                                   for arm in PHASES},
        "same_answer_in_both_versions": {arm: sum(normalized(scores[a, arm]["text"]) == normalized(scores[b, arm]["text"])
                                                for a, b in families.values()) for arm in PHASES},
        "primary_by_axis_and_sign": {key: compare(centers[ix], internal[ix]) for key, ix in axis_members.items()},
        "both_centers_correct": sum(a and b for a, b in zip(accuracy["center_a"], accuracy["center_b"])),
    }
    tests = summary["comparisons"]
    primary = tests["center_mean_minus_patch_14"]
    qualified = primary["delta_pp"] >= 5 and primary["ci95_pp"][0] > 0 and all(
        tests[f"center_{side}_minus_patch_14"]["delta_pp"] > 0 for side in "ab")
    transfer = None
    if natural:
        natural_vectors = {arm: [scores[uid, arm]["score"] for uid in natural] for arm in PHASES}
        common_arms = set.intersection(*(set(items[uid]["views"]) for uid in natural))
        transfer = {"n": len(natural), "comparisons": comparisons(natural_vectors),
                    "score_pct": {arm: float(100 * np.mean([scores[uid, arm]["score"] for uid in natural]))
                                  for arm in common_arms}}
        for arm in ("center_a", "question_uniform118"):
            if all((uid, arm) in scores and (uid, "stock_native") in scores for uid in natural):
                transfer["comparisons"][f"{arm}_minus_stock_native"] = compare(
                    [scores[uid, arm]["score"] for uid in natural], [scores[uid, "stock_native"]["score"] for uid in natural])
    times = {}
    for arm in stage["timing_arms"]:
        requests = [row for (kind, _, action, _, _), row in records.items() if kind == "timing" and action == arm]
        if requests:
            wall = np.array([row["elapsed_seconds"] * 1000 for row in requests])
            times[arm] = {"n": len(requests), "elapsed_mean_ms": float(wall.mean()),
                          "elapsed_p95_ms": float(np.percentile(wall, 95)),
                          "first_mean_ms": 1000 * sum(row["first_token_seconds"] for row in requests) / len(requests),
                          "mean_visual_tokens": sum(row["actual_keep_tokens"] for row in requests) / len(requests)}
    flags = dict.fromkeys(("empty", "truncated", "resource_competed"), 0)
    for (kind, *_), row in records.items():
        if kind == "qa":
            flags["empty"] += int(not row["text"].strip())
            flags["truncated"] += int(row["truncated"])
            flags["resource_competed"] += int(row["resource"]["resource_competed"])
    return {"edited": summary, "natural": transfer, "qualified": qualified, "timing": times, "flags": flags}, len(scores)


def verify_frozen_inputs(run):
    freeze_path = run / "freeze.json"
    freeze = read(freeze_path)
    check(digest(Path(freeze["reference_freeze"])) == freeze["reference_freeze_sha256"],
          "Reference freeze identity differs")
    seen = set()
    for entry in freeze["files"]:
        path = Path(entry["path"])
        check(path not in seen and path.stat().st_size == entry["size"], f"Frozen manifest duplicates or byte size differs: {path}")
        if entry.get("verified_weight_stat"):
            check(path.stat().st_mtime_ns == entry["mtime_ns"], f"Cached checkpoint weight witness differs: {path}")
        else:
            check(digest(path) == entry["sha256"], f"Frozen file digest differs: {path}")
        seen.add(path)
    return digest(freeze_path), len(seen)


def execute(run, raster_only=False):
    manifest, items, targets = get_roster(run)
    families, natural = group_edits(items, targets)
    result = {"status": "verified", "raster_ancestry": audit_rasters(manifest, items, targets, families, natural)}
    if raster_only:
        return result
    status = read(run / "status.json")
    stage = read(run / "stage.json")
    check(status["stage"] == "inference_complete", "Inference has not reached the terminal success state")
    freeze_sha, freeze_count = verify_frozen_inputs(run)
    records, counts, attempts = load_ledger(run, ledger_roster(manifest, items, stage), freeze_sha, items)
    check(counts == status["counts"] == stage["expected_counts"], "Execution counters disagree")
    gates = audit_gates(run, manifest, items, records)
    quality, score_count = score_ledger(run, items, targets, records, families, natural, stage)
    rebuilt = {**quality, "ledger_counts": counts, "attempts": attempts, "freeze_sha256": freeze_sha}
    report = read(run / "analysis/report.json")
    equivalent(rebuilt, {key: report[key] for key in rebuilt})
    return result | {"freeze_sha256": freeze_sha, "frozen_dependencies": freeze_count,
                     "ledger_counts": counts, "attempts": attempts,
                     "qualified_requests_with_one_visual_encode": len(records), "gpu_gate_items_verified": len(gates),
                     "official_or_exact_qa_scores_verified": score_count, "recomputed_report": rebuilt}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--raster-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = execute(run, raster_only=args.raster_only)
    default = "independent_raster_audit.json" if args.raster_only else "independent_audit.json"
    target = args.output if args.output else run / default
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(target)


if __name__ == "__main__":
    main()
