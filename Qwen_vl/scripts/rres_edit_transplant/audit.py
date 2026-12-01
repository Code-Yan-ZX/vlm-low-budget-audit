"""Independently verify raster, vision-intervention provenance and paired outcomes."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import sqlite3
import struct

import numpy as np
from PIL import Image

from scripts.rres_patch_alignment.audit import (
    IS_SHA, bounds, canvas, check, digest, encloses, equivalent, load_view, moved,
    normalized, read, rgb_digest, verify_frozen_inputs,
)


SALT = "rres-edit-transplant-20261127"
VIEWS = ("center_a", "upsample")
CLEAN = ("low_clean", "high_clean")
TRANSPLANTS = ("low_target", "high_target", "high_coarse", "high_offtarget")
ARMS = (*CLEAN, *TRANSPLANTS)
SELF = ("low_self", "high_self")
COMPARISONS = (("high_target", "high_coarse"), ("high_target", "high_offtarget"),
               ("high_target", "low_target"), ("high_clean", "low_clean"))


def rank(tag, identity):
    return sha256(f"{SALT}/{tag}/{identity}".encode()).digest()


def group(items):
    result = defaultdict(dict)
    for uid, item in items.items():
        key, side = (item["cohort"], item["parent"]), item["variant"]
        check(side not in result[key], f"Duplicate side {uid}")
        result[key][side] = uid
    check(Counter(cohort for cohort, _ in result) == {"prior": 48, "fresh": 48}
          and len({parent for _, parent in result}) == 96
          and all(set(pair) == {"a", "b"} for pair in result.values()),
          "Panel does not include 48 distinct A/B families per cohort")
    return result


def box_size(box):
    return box[2] - box[0], box[3] - box[1]


def verify_boxes(item, raster_shape, measured):
    """Bound the actual low and dense pixel edits by the same merge cells."""
    height, width = raster_shape[:2]
    ncol, nrow = width // 28, height // 28
    phase = item["phase"]
    ink = phase["ink_box_xyxy"]["center_a"]
    dense = measured["upsample"]
    contact = (ink, measured["center_a"], [dense[0] // 2, dense[1] // 2, -(-dense[2] // 2), -(-dense[3] // 2)])
    lo_x, lo_y = (min(box[i] for box in contact) for i in (0, 1))
    hi_x, hi_y = (max(box[i] for box in contact) for i in (2, 3))
    with_halo = [max(0, lo_x // 28 - 1), max(0, lo_y // 28 - 1),
                 min(ncol, -(-hi_x // 28) + 1), min(nrow, -(-hi_y // 28) + 1)]
    low, high = item["token_boxes_low"], item["token_boxes_high"]
    t, o = low["target"], low["offtarget"]
    w, h = box_size(t)
    check(set(low) == set(high) == {"target", "offtarget"} and t == with_halo
          and all(encloses((0, 0, ncol, nrow), box) for box in low.values())
          and high == {name: [2 * value for value in box] for name, box in low.items()}
          and w > 0 and h > 0 and (w, h) == box_size(o), f"Wrong ROI geometry for {item['id']}")

    def separation(x, y):
        return x + w < t[0] or y + h < t[1] or x > t[2] or y > t[3]

    choices = [(x, y) for x, y in product(range(ncol-w+1), range(nrow-h+1)) if separation(x, y)]
    expected_x, expected_y = min(choices, key=lambda p: (
        abs(p[0]-t[0])+abs(p[1]-t[1]), rank("offtarget", f"{item['parent']}/{p[0]}/{p[1]}")))
    check(o == [expected_x, expected_y, expected_x+w, expected_y+h], f"Off-target selection differs for {item['id']}")
    for name, table in zip(VIEWS, (low, high)):
        check(encloses([p*28 for p in table["target"]], measured[name]),
              f"Changed pixel escapes registered merge tokens: {item['id']}/{name}")


def source_witness(item):
    path = Path(item["source_image_path"])
    check(path.is_absolute() and digest(path) == item["source_image_sha256"], f"Raw photo bytes changed: {path}")
    with Image.open(path) as image:
        check(image.mode == "RGB" and list(image.size) == item["source_wh"], f"Source RGB geometry changed: {path}")
        source_sha = sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()
        check(source_sha == item["source_pixel_sha256"], f"Raw photo RGB digest changed: {path}")
        gray = np.array(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        dhash = int.from_bytes(np.packbits((gray[:, :-1] > gray[:, 1:]).flatten()).tobytes(), "big")
        check(format(dhash, "016x") == item["source_dhash64"], f"Perceptual witness differs: {path}")
        wh = item["views"]["center_a"]["wh"]
        stock = np.asarray(image.resize(wh, Image.Resampling.BICUBIC)).copy()
    return stock, (dhash, math.log(item["source_wh"][0] / item["source_wh"][1]))


def check_pair(pair, targets, previous):
    a, b = pair
    family = a["parent"]
    check(all(a[k] == b[k] for k in ("parent", "cohort", "dataset", "prompt", "question", "source_image_path",
                                     "source_image_sha256", "source_pixel_sha256", "source_wh", "phase",
                                     "token_boxes_low", "token_boxes_high")), f"Sibling metadata disagrees: {family}")
    gold = [normalized(targets[item["id"]]["exact_answer"]) for item in pair]
    edits = [(i, x, y) for i, (x, y) in enumerate(zip(*gold, strict=True)) if x != y]
    check(len(edits) == 1 and all(c in "0123456789" for c in edits[0][1:]), f"Not one edited digit in {family}")
    measured, pixels, bitmap = {}, {}, {}
    for item in pair:
        check(tuple(item["views"]) == VIEWS, f"Unexpected source views in {item['id']}")
        bitmaps = {name: load_view(view) for name, view in item["views"].items()}
        for view in item["views"].values():
            canvas(view)
        low, high = item["views"]["center_a"], item["views"]["upsample"]
        width, height = low["wh"]
        check(high["wh"] == [2*width, 2*height] and high["visual_tokens"] == low["visual_tokens"] * 4
              and np.array_equal(np.asarray(Image.fromarray(bitmaps["center_a"]).resize((2*width, 2*height),
                                                   Image.Resampling.BICUBIC)), bitmaps["upsample"]),
              f"Dense raster is not 2× bicubic from the actual thumbnail in {item['id']}")
        bitmap[item["variant"]] = bitmaps
    for name in VIEWS:
        rgb_a, rgb_b = (bitmap[side][name] for side in "ab")
        check(rgb_a.shape == rgb_b.shape, f"Sibling raster dimensions differ in {family}/{name}")
        mask = np.any(rgb_a != rgb_b, axis=2)
        measured[name], pixels[name] = bounds(mask), int(mask.sum())
    phase = a["phase"]
    check(measured == phase["changed_rgb_box_xyxy"] and pixels == phase["changed_rgb_pixels"]
          and measured["upsample"] == phase["ink_box_xyxy"]["upsample"]
          and encloses(phase["field_box_xyxy"]["center_a"], measured["center_a"]),
          f"Measured color edits differ from manifest for {family}")

    stock, perceptual = source_witness(a)
    rim = phase["guard_px"]
    check(rim == 28, f"Wrong external guard for {family}")
    edge = np.ones(stock.shape[:2], dtype=bool)
    edge[rim:-rim, rim:-rim] = False
    median = np.rint(np.median(stock[edge], axis=0)).astype(np.uint8)
    check(median.tolist() == phase["border_rgb"], f"Guard color different from photo rim for {family}")
    stock_sha = rgb_digest(stock)
    stock[edge] = median
    item_phase = previous[a["id"]]["phase"] if a["cohort"] == "prior" else phase
    check(stock_sha == item_phase["stock_native_rgb_sha256"], f"Stock replay RGB differs for {family}")
    dx, dy = item_phase["translations_xy"]["center_a"]
    edit = item_phase["edit"]
    field = edit["field_box_native_xyxy"]
    shifted_field = moved(field, dx, dy)
    position = edits[0][0]
    x0, y0, x1, y1 = field
    left, right = [round(x0 + i * (x1 - x0) / len(gold[0])) for i in (position, position+1)]
    char_box = moved([left, y0, right, y1], dx, dy)
    check(edit["edited_character_index"] == position and encloses(char_box, measured["center_a"])
          and pixels["center_a"] == edit["changed_rgb_pixels"]
          and moved(edit["changed_rgb_box_native_xyxy"], dx, dy) == measured["center_a"],
          f"Actual thumbnail edit is not confined to its one-digit cell for {family}")
    x0, y0, x1, y1 = shifted_field
    shared = np.ones(stock.shape[:2], bool)
    shared[y0:y1, x0:x1] = False
    guarded_native = np.roll(stock, (dy, dx), axis=(0, 1))
    check(all(np.array_equal(guarded_native[shared], views["center_a"][shared]) for views in bitmap.values()),
          f"Sibling rasters depart from guarded stock outside the edited field for {family}")
    for item in pair:
        verify_boxes(item, stock.shape, measured)
    return perceptual, pixels


def audit_inputs(run, manifest, items, targets, families):
    prep = read(run / "data/preparation_audit.json")
    previous_run = run.parents[1] / "rres_patch_alignment/run_20261127"
    witnesses = prep["source_files_sha256"]
    for path, expected in witnesses.items():
        check(digest(Path(path)) == expected, f"Input provenance digest changed: {path}")
    check(prep["selection_salt"] == SALT and manifest["counts"] == prep["counts"] == {"prior": 48, "fresh": 48},
          "Source panel counts or salt differ")
    expected_gates = [min((item["id"] for item in items.values() if item["cohort"] == cohort and item["variant"] == "a"),
                          key=lambda uid: rank("gate", uid)) for cohort in ("prior", "fresh")]
    check(manifest["gates"] == expected_gates, "Gate images differ from the hashed source panel")
    previous_list = read(previous_run / "data/manifest.json")["items"]
    previous = {item["id"]: item for item in previous_list}
    previous_targets = read(previous_run / "data/targets_private.json")["targets"]
    old_parents = {item["source_image_id"] for item in previous_list}
    edited = {item["parent"] for item in previous_list if item["cohort"] == "edited_field"}
    check(len(edited) == 128 and len(old_parents) == prep["previous_source_parents_excluded_from_fresh"] == 192,
          "Old cohort differs from 128 edited / 192 source parents")
    chosen = {parent for cohort, parent in families if cohort == "prior"}
    check(chosen == set(sorted(edited, key=lambda parent: rank("prior", parent))[:48]),
          "Prior cohort does not exactly match the frozen answer-independent hash roster")
    exposure = read(previous_run / "data/exposure.json")
    history_parent = set(exposure["parents"]) | old_parents
    history_encoded = set(exposure["encoded"]) | {item["source_image_sha256"] for item in previous_list}
    history_pixels = set(exposure["pixels"]) | {item["source_pixel_sha256"] for item in previous_list}
    history_near = [(int(entry["value"], 16), entry["aspect_log"]) for entry in exposure["near"]]
    history_near.extend((int(item["source_dhash64"], 16), math.log(item["source_wh"][0]/item["source_wh"][1]))
                        for item in previous_list)
    fresh_keys, source_ids, fresh_bytes, fresh_pixels = [], set(), set(), set()
    differences = {arm: [] for arm in VIEWS}
    for (cohort, parent), pair in families.items():
        slots = [items[pair[side]] for side in "ab"]
        if cohort == "prior":
            for item in slots:
                uid = item["id"]
                old = previous[uid]
                check(all(item[k] == old[k] for k in ("source_image_id", "source_image_sha256", "prompt", "variant", "parent"))
                      and item["views"] == {arm: old["views"][arm] for arm in VIEWS}
                      and targets[uid] == previous_targets[uid]
                      and item["phase"]["ink_box_xyxy"]["center_a"] == old["phase"]["ink_box_xyxy"]["center_a"],
                      f"Previously exposed stimulus changed: {uid}")
        else:
            first = slots[0]
            for field, registry in (("source_image_id", history_parent | source_ids),
                                    ("source_image_sha256", history_encoded | fresh_bytes),
                                    ("source_pixel_sha256", history_pixels | fresh_pixels)):
                check(first[field] not in registry, f"Historical or fresh exact {field} overlap for {parent}")
            source_ids.add(first["source_image_id"])
            fresh_bytes.add(first["source_image_sha256"])
            fresh_pixels.add(first["source_pixel_sha256"])
        key, pixels = check_pair(slots, targets, previous)
        if cohort == "fresh":
            fresh_keys.append(key)
        for name in VIEWS:
            differences[name].append(pixels[name])

    def too_close(left, right):
        return abs(left[1]-right[1]) <= math.log(1.03) and (left[0] ^ right[0]).bit_count() <= 3

    check(not any(too_close(fresh, old) for fresh, old in product(fresh_keys, history_near))
          and not any(too_close(a, b) for a, b in combinations(fresh_keys, 2)), "Fresh dHash/aspect neighbor found")
    check(len(fresh_keys) == 48, "Fresh provenance count differs")
    return {"decoded_rasters": len(items)*2, "source_parents": len(families),
            "cohorts": {"prior": 48, "fresh": 48}, "prior_source_reference_verified": True,
            "fresh_history_exact_overlap": 0, "fresh_near_overlap": 0,
            "changed_rgb_pixels": {arm: {"minimum": min(values), "maximum": max(values),
                                        "median": float(np.median(values))} for arm, values in differences.items()}}


def scale_of(arm):
    return "low" if arm.startswith("low_") else "high"


def load_ledger(run, items, families, stage, identity):
    expected = {("qa", uid, arm, 0, stage["natural_cap"]) for uid in items for arm in ARMS}
    all_gate_parents = set(stage["gate_parents"])
    expected.update(("gate", uid, arm, 0, 16) for (_, parent), pair in families.items() if parent in all_gate_parents
                    for uid in pair.values() for arm in (*ARMS, *SELF))
    records = {}
    path = (run / "requests.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(path, uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "Raw ledger integrity check failed")
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"] == identity and metadata["expected_counts"] == stage["expected_counts"],
              "Ledger has a different frozen identity or request plan")
        tries = dict(db.execute("SELECT status,count(*) FROM attempts GROUP BY status"))
        check("started" not in tries, "Ledger has an unfinished attempt")
        accepted = {}
        for *key, payload in db.execute("SELECT kind,id,arm,repeat,cap,payload_json FROM attempts WHERE status='qualified'"):
            check(tuple(key) not in accepted, f"Duplicate qualified attempt {key}")
            accepted[tuple(key)] = payload
        for rid, kind, uid, dataset, parent, arm, repeat, cap, body in db.execute(
                "SELECT record_id,kind,id,dataset,parent,arm,repeat,cap,payload_json FROM records"):
            key = (kind, uid, arm, repeat, cap)
            check(key in expected and key not in records and accepted.get(key) == body,
                  f"Unexpected or unmatched accepted request {key}")
            item, row = items[uid], json.loads(body)
            scale = scale_of(arm)
            view_name = "center_a" if scale == "low" else "upsample"
            view = item["views"][view_name]
            grid, tokens = canvas(view)
            check((row["kind"], row["id"], row["arm"], row["repeat"]) == (kind, uid, arm, repeat)
                  and (dataset, parent) == (row["dataset"], row["parent"]) == (item["dataset"], item["parent"])
                  and (row["cohort"], row["variant_id"], row["prompt"]) == (item["cohort"], item["variant"], item["prompt"])
                  and 0 < len(row["output_token_ids"]) == row["generated_tokens"] <= cap and isinstance(row["text"], str)
                  and row["status"] == "complete" and not row["deadline_exceeded_on_return"]
                  and row["resolution"] == scale and row["source_view"] == view_name
                  and row["image_wh"] == row["source_image_size"] == view["wh"]
                  and row["rgb_sha256"] == view["rgb_sha256"] and row["image_grid_thw"] == grid
                  and row["vision_calls"] == 1 and row["actual_keep_tokens"] == row["initial_visual_tokens"] == tokens
                  and row["visual_shape"] == [tokens, 3584] and row["pixel_values_shape"][0] == 4*tokens
                  and row["force_length"] == (kind == "gate") and row["runtime_integrity"]
                  and all(row["runtime_integrity"].values()) and IS_SHA(row["input_ids_sha256"])
                  and IS_SHA(row["native_visual_sha256"]) and IS_SHA(row["sent_visual_sha256"]),
                  f"Incorrect native request identity or grid for {key}")
            if kind == "gate":
                check(row["generated_tokens"] == 16 and row["first_logits_finite"] and row["language_region_exact"]
                      and IS_SHA(row["first_logits_sha256"]) and not row["resource"]["resource_competed"],
                      f"Invalid real-GPU gate row {key}")
            records[key] = row | {"record_id": rid}
    counts = dict(Counter(key[0] for key in records))
    check(records.keys() == accepted.keys() == expected and counts == stage["expected_counts"],
          "Ledger keys do not match the independently constructed completed request roster")
    return records, counts, tries


def receipt(row):
    return {"id": row["id"], "variant": row["variant_id"], "scale": row["resolution"], "arm": row["arm"],
            "kind": row["kind"], "record_id": row["record_id"], "rgb_sha256": row["rgb_sha256"],
            "visual_sha256": row["native_visual_sha256"]}


def verify_trace(rows, side, arm, items):
    row = rows[side][arm]
    item = items[row["id"]]
    opposite = "b" if side == "a" else "a"
    scale = scale_of(arm)
    sibling = side if arm in SELF else opposite
    native = rows[side][f"{scale}_clean"]
    donor = rows[sibling][f"{scale}_clean"]
    detail = row["transplant"]
    box_type = "offtarget" if arm == "high_offtarget" else "target"
    box = item[f"token_boxes_{scale}"][box_type]
    width = row["image_wh"][0] // 28
    indices = [x + y*width for y, x in product(range(box[1], box[3]), range(box[0], box[2]))]
    check((detail["arm"], detail["scale"], detail["region"]) == (arm, scale, box_type)
          and detail["box_xyxy"] == box and detail["indices"] == indices
          and row["donor_variant_id"] == sibling and detail["cached_donor"] == receipt(donor)
          and detail["raw_receiver_clean"] == receipt(native)
          and row["native_visual_sha256"] == native["native_visual_sha256"] == detail["raw_receiver_sha256"]
          and all(row[key] == native[key] for key in ("input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens"))
          and row["record_id"] > max(native["record_id"], donor["record_id"])
          and detail["region_unchanged"] and detail["region_replacement_exact"]
          and all(IS_SHA(detail[k]) for k in ("region_source_sha256", "region_desired_sha256", "region_after_sha256"))
          and detail["region_desired_sha256"] == detail["region_after_sha256"],
          f"Wrong regional edit, clean cache or donor digest in {row['id']}/{arm}")
    changed = detail["region_source_sha256"] != detail["region_after_sha256"]
    observed = detail["realized_region_delta_rms"]
    check(changed == (row["native_visual_sha256"] != row["sent_visual_sha256"]) == (observed > 0)
          and math.isfinite(observed) and observed >= 0, f"Regional digest and RMS disagree in {row['id']}/{arm}")
    if arm != "high_coarse":
        check(detail["coarse_low_sources"] is None and detail["coarse_mapped_low_indices"] is None
              and detail["mapped_low_raw_delta_rms"] is None and detail["coarse_scale_factor"] is None
              and detail["coarse_float_delta_rms"] is None and not detail["coarse_rms_degenerate"],
              f"Unexpected coarse metadata in {row['id']}/{arm}")
    return detail


def near_equal(a, b):
    return math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-8)


def summarize_receipts(run, families, items, records, stage):
    ratio = {name: [] for name in ("high_coarse", "high_offtarget")}
    degenerate = 0
    gates = {}
    checks_count = 0
    for kind, prefix in (("qa", ARMS), ("gate", (*ARMS, *SELF))):
        cap = stage["natural_cap"] if kind == "qa" else 16
        for (_, parent), pair in families.items():
            if kind == "gate" and parent not in stage["gate_parents"]:
                continue
            rows = {side: {arm: records[kind, uid, arm, 0, cap] for arm in prefix} for side, uid in pair.items()}
            recipient_gate = {}
            for side, uid in pair.items():
                for clean in CLEAN:
                    row = rows[side][clean]
                    check(row["donor_variant_id"] is None and row["transplant"] is None
                          and row["native_visual_sha256"] == row["sent_visual_sha256"],
                          f"Clean row unexpectedly intervened: {uid}/{clean}")
                traces = {arm: verify_trace(rows, side, arm, items) for arm in prefix if arm not in CLEAN}
                checks_count += len(traces)
                opposite = "b" if side == "a" else "a"
                for arm in ("low_target", "high_target", "high_offtarget"):
                    sibling_trace = rows[opposite][arm]["transplant"]
                    check(traces[arm]["region_desired_sha256"] == sibling_trace["region_source_sha256"]
                          and traces[arm]["region_source_sha256"] == sibling_trace["region_desired_sha256"]
                          and near_equal(traces[arm]["realized_region_delta_rms"], sibling_trace["realized_region_delta_rms"]),
                          f"Opposite directions do not cross-link exact sibling regions: {uid}/{arm}")
                matched, genuine = traces["high_coarse"], traces["high_target"]
                high_width = rows[side]["high_clean"]["image_wh"][0] // 28
                low_width = high_width // 2
                parent_ids = [low_width*(index // high_width // 2) + (index % high_width) // 2
                              for index in matched["indices"]]
                own_low, donor_low = rows[side]["low_clean"], rows[opposite]["low_clean"]
                scale = matched["high_target_delta_rms"]
                low_rms = matched["mapped_low_raw_delta_rms"]
                expected_factor = scale / low_rms if low_rms else 0.
                check(len(parent_ids) == 4*len(traces["low_target"]["indices"])
                      and Counter(parent_ids) == {index: 4 for index in traces["low_target"]["indices"]}
                      and matched["coarse_mapped_low_indices"] == parent_ids
                      and matched["coarse_low_sources"] == {"receiver": receipt(own_low), "donor": receipt(donor_low)}
                      and matched["region_source_sha256"] == genuine["region_source_sha256"]
                      and near_equal(scale, genuine["realized_region_delta_rms"])
                      and near_equal(low_rms, traces["low_target"]["realized_region_delta_rms"])
                      and near_equal(expected_factor, matched["coarse_scale_factor"])
                      and near_equal(matched["coarse_float_delta_rms"], scale if low_rms else 0.)
                      and matched["coarse_rms_degenerate"] == (scale == 0 or low_rms == 0),
                      f"Coarse 2×2 embedding map, provenance or RMS does not reproduce in {uid}")
                for arm in ratio:
                    d = traces[arm]
                    expected_ratio = d["realized_region_delta_rms"] / scale if scale else None
                    actual_ratio = d["realized_to_high_target_rms_ratio"]
                    check(near_equal(d["high_target_delta_rms"], scale) and (
                        actual_ratio is None if expected_ratio is None else near_equal(actual_ratio, expected_ratio)),
                        f"Realized activation dose summary disagrees in {uid}/{arm}")
                    if kind == "qa" and actual_ratio is not None:
                        ratio[arm].append(actual_ratio)
                if kind == "qa":
                    degenerate += int(matched["coarse_rms_degenerate"])
                else:
                    replay_fields = ("input_ids_sha256", "rendered_prompt", "image_grid_thw", "actual_keep_tokens", "runtime",
                                     "first_logits_sha256", "output_token_ids", "text")
                    gate_checks = {}
                    for label in ("low", "high"):
                        clean, self_row = rows[side][f"{label}_clean"], rows[side][f"{label}_self"]
                        gate_checks[f"{label}_stock_self_identity"] = (all(clean[key] == self_row[key] for key in replay_fields)
                                                                       and self_row["native_visual_sha256"] == self_row["sent_visual_sha256"])
                    for arm, d in traces.items():
                        gate_checks[f"{arm}_exact_region"] = d["region_unchanged"] and d["region_replacement_exact"]
                    gate_checks["every_language_input_matches_hook"] = all(r["language_region_exact"] for r in rows[side].values())
                    gate_checks["every_request_one_visual_encode"] = all(r["vision_calls"] == 1 for r in rows[side].values())
                    check(all(gate_checks.values()), f"Identity gate did not pass for {uid}")
                    recipient_gate[side] = gate_checks
            if kind == "gate":
                gates[parent] = recipient_gate
    check(gates == read(run / "gpu_gates.json"), "Gate receipt differs from qualified rows")
    ratio_stats = {arm: {"n": len(values), "min": min(values), "median": float(np.median(values)), "max": max(values)}
                   for arm, values in ratio.items() if values}
    return {"intervention_traces_cross_checked": checks_count, "gate_families": len(gates),
            "coarse_degenerate_qa": degenerate, "realized_over_high_target_RMS": ratio_stats,
            "coarse_delivered_RMS_more_than_2pct_off": sum(abs(value-1.) > .02 for value in ratio["high_coarse"]),
            "digest_scope": "Re-linked cache, source, delivered, and sibling region digests and recorded norm arithmetic; raw visual embedding tensors are not published."}


def compare(a, b):
    changes = np.subtract(a, b, dtype=float)
    n = len(changes)
    rng = np.random.default_rng(20261127)
    averaged = changes[rng.integers(n, size=(20_000, n))].mean(axis=1)
    gains, losses = int(np.sum(changes > 0)), int(np.sum(changes < 0))
    return {"n": n, "left_pct": 100 * float(np.mean(a)), "right_pct": 100 * float(np.mean(b)),
            "delta_pp": 100 * float(changes.mean()), "ci95_pp": np.percentile(averaged*100, [2.5, 97.5]).tolist(),
            "gain": gains, "loss": losses, "ties": n-gains-losses}


def audit_scoring(run, records, families, targets, stage):
    recomputed = defaultdict(list)
    cap = stage["natural_cap"]
    for (cohort, parent), slots in families.items():
        ids = [slots[side] for side in "ab"]
        answers = [normalized(targets[uid]["exact_answer"]) for uid in ids]
        versions = {name: [normalized(records["qa", uid, name, 0, cap]["text"]) for uid in ids] for name in ARMS}
        clean = {name: versions[name] == answers for name in CLEAN}
        switches = {}
        for name in TRANSPLANTS:
            reference = f"{scale_of(name)}_clean"
            observed = versions[name]
            swapped_a = observed[0] == answers[1] and observed[0] != versions[reference][0]
            swapped_b = observed[1] == answers[0] and observed[1] != versions[reference][1]
            switches[name] = {"a_to_b": swapped_a, "b_to_a": swapped_b, "both": swapped_a and swapped_b,
                              "strict": clean[reference] and swapped_a and swapped_b}
        recomputed[cohort].append({"parent": parent, "ids": ids, "target": answers, "predictions": versions,
                                   "clean": clean, "switched": switches})
    equivalent(recomputed, read(run / "analysis/families.json"), "per_family_outcomes")
    summaries = {}
    for cohort, output in recomputed.items():
        pair_success = {name: [family["clean"][name] for family in output] for name in CLEAN}
        pair_success.update({name: [family["switched"][name]["strict"] for family in output] for name in TRANSPLANTS})
        summaries[cohort] = {
            "families": len(output), "clean_both_correct": {name: sum(pair_success[name]) for name in CLEAN},
            "clean_both_scales_correct": sum(all(x) for x in zip(*(pair_success[name] for name in CLEAN))),
            "switched": {name: {metric: sum(family["switched"][name][metric] for family in output)
                                 for metric in ("a_to_b", "b_to_a", "both", "strict")} for name in TRANSPLANTS},
            "comparisons": {f"{a}_minus_{b}": compare(pair_success[a], pair_success[b]) for a, b in COMPARISONS},
        }
    fresh = summaries["fresh"]["comparisons"]
    source = fresh["high_target_minus_high_coarse"]
    locality = fresh["high_target_minus_high_offtarget"]
    passed = source["delta_pp"] >= 10 and source["ci95_pp"][0] > 0 and locality["ci95_pp"][0] > 0
    qa = [row for (kind, *_), row in records.items() if kind == "qa"]
    return {"qualified": passed, "cohorts": summaries, "empty": sum(not row["text"].strip() for row in qa),
            "truncated": sum(row["truncated"] for row in qa)}


def execute(run, raster_only):
    manifest = read(run / "data/manifest.json")
    items = {item["id"]: item for item in manifest["items"]}
    targets = read(run / "data/targets_private.json")["targets"]
    check(len(items) == len(manifest["items"]) == 192 and targets.keys() == items.keys(),
          "Frozen prepared panel or target roster differs")
    families = group(items)
    output = {"status": "verified", "raster_ancestry": audit_inputs(run, manifest, items, targets, families)}
    if raster_only:
        return output
    status = read(run / "status.json")
    check(status["stage"] == "inference_complete", "A raw QA audit requires terminal inference success")
    stage = read(run / "stage.json")
    check(stage["gate_parents"] == [items[uid]["parent"] for uid in manifest["gates"]],
          "The execution plan does not use the independently rebuilt gate families")
    identity, dependencies = verify_frozen_inputs(run)
    records, counts, attempts = load_ledger(run, items, families, stage, identity)
    check(counts == status["counts"], "Terminal status does not match the raw ledger")
    trace = summarize_receipts(run, families, items, records, stage)
    summary = audit_scoring(run, records, families, targets, stage)
    report = read(run / "analysis/report.json")
    rebuilt = {**summary, "freeze_sha256": identity, "ledger_counts": counts, "attempts": attempts}
    equivalent(rebuilt, {key: report[key] for key in rebuilt}, "study_report")
    return {**output, "frozen_dependencies": dependencies, "manifest_sha256": digest(run / "data/manifest.json"),
            "audit_source_sha256": digest(Path(__file__).resolve()),
            "qualified_requests_one_encode": len(records), "rms_and_embedding_trace": trace,
            "qa_observed_compute_competition": sum(row["resource"]["resource_competed"]
                                                   for (kind, *_), row in records.items() if kind == "qa"),
            "recomputed_report": rebuilt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--raster-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    receipt_name = "independent_raster_audit.json" if args.raster_only else "independent_audit.json"
    path = args.output or run / receipt_name
    verified = execute(run, args.raster_only)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(verified, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(path)
