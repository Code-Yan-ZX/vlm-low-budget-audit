"""Independent row-transport data, pixel ancestry, and deployment audit."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image

from scripts.rres_counterfactual_train.audit import (
    ASPECT_TOLERANCE, FIXED_CAP, IS_SHA, NATURAL_CAP, bootstrap_matches, check, digest,
    equivalent, expected_geometry, history_registry, near, original_image, qa_comparison,
    read, request_order, verify_frozen_inputs,
)


SALT = "rres-row-transport-20261127"
COUNTS = {"dev": 256, "test": 512}
BASELINE, POLICY = "question_uniform118", "row_transport"
STOCK, HIGH, ACTIVE = "rres20", "uniform118", "row_native"
SHIFTED, LOW, EXPLICIT = "row_shifted", "row_low_pixels", "row_explicit"
ARMS = (BASELINE, POLICY)
DIAGNOSTICS = (SHIFTED, LOW)
GATE_ARMS = (STOCK, HIGH, BASELINE, POLICY, EXPLICIT)
REPLAY_FIELDS = ("text", "output_token_ids", "actual_keep_tokens", "image_grid_thw", "input_ids_sha256")
IDENTITY_FIELDS = (*REPLAY_FIELDS, "rgb_sha256", "first_logits_sha256", "embeddings_sha256", "runtime")
BINS = 32


def rank(kind, value):
    return sha256(f"{SALT}/{kind}/{value}".encode()).digest()


def official_test(items, targets, paths, verify_source_bytes):
    import pyarrow.parquet as parquet

    sources = defaultdict(dict)
    for item in items:
        sources[item["source_parquet"]][item["source_row"]] = item
    check(len(paths) == 20 and sources.keys() <= paths.keys(), "Unpinned official source shard in test panel")
    catalog = defaultdict(list)
    seen = set()
    for name, expected in paths.items():
        if verify_source_bytes:
            check(digest(Path(name)) == expected, f"Official source shard digest changed: {name}")
        reader = parquet.ParquetFile(name)
        rows = reader.read(columns=["image_id", "question_id", "question", "answers", "image_width",
                                    "image_height", "set_name"])
        for parent, qid in zip(rows["image_id"].to_pylist(), rows["question_id"].to_pylist(), strict=True):
            catalog[parent].append(qid)
        lookup = sources[name]
        if not lookup:
            continue
        positions = sorted(lookup)
        for verified, position in zip(rows.take(positions).to_pylist(), positions, strict=True):
            item = lookup[position]
            uid = item["id"]
            check(verified["set_name"] == "train" and uid == f"TextVQA_TRAIN_{verified['question_id']}"
                  and verified["image_id"] == item["source_image_id"] and verified["question"] == item["question"]
                  and [verified["image_width"], verified["image_height"]] == item["original_wh"]
                  and len(verified["answers"]) == 10 and targets[uid] == {"answers": verified["answers"]},
                  f"Natural question, image annotation, or ten votes differ: {uid}")
            seen.add(uid)
        if verify_source_bytes:
            start = 0
            for index in range(reader.num_row_groups):
                end = start + reader.metadata.row_group(index).num_rows
                group = [position for position in positions if start <= position < end]
                if group:
                    images = reader.read_row_group(index, columns=["image"])["image"]
                    for position in group:
                        raw = images[position-start].as_py()["bytes"]
                        check(sha256(raw).hexdigest() == lookup[position]["source_image_sha256"],
                              f"Copied test source bytes differ from official payload: {name}/{position}")
                start = end
    check(len(catalog) == 21953 and sum(map(len, catalog.values())) == 34602 and seen == targets.keys(),
          "Official TextVQA TRAIN or withdrawn test label inventory differs")
    for item in items:
        parent = item["source_image_id"]
        qid = min(catalog[parent], key=lambda key: rank("question", f"{parent}/{key}"))
        check(item["id"] == f"TextVQA_TRAIN_{qid}", f"Actual question is not the frozen hash choice: {parent}")


def audit_data(run, verify_source_bytes=False):
    data = run / "data"
    manifest_path = data / "manifest.json"
    manifest = read(manifest_path)
    prep = read(data / "preparation_audit.json")
    counts = dict(Counter(item["role"] for item in manifest["items"]))
    check(counts == prep["selected_counts"] == manifest["counts"] == COUNTS and prep["selection_salt"] == SALT
          and len({item["id"] for item in manifest["items"]}) == sum(COUNTS.values())
          and len({item["parent"] for item in manifest["items"]}) == sum(COUNTS.values()),
          "Frozen study sizes or successful deduplication changed")
    outputs = run.parents[1]
    previous = outputs / "rres_effect_distill/run_20261127"
    earlier = outputs / "rres_counterfactual_train/run_20261127"
    prev_manifest = previous / "data/manifest.json"
    prev_freeze = previous / "freeze.json"
    prev_status = previous / "status.json"
    source = {str(path): digest(path) for path in (prev_manifest, prev_freeze, prev_status)}
    freeze_entries = {entry["path"]: entry["sha256"] for entry in read(prev_freeze)["files"]}
    check(source == prep["source_files_sha256"] and freeze_entries[str(prev_manifest)] == source[str(prev_manifest)]
          and read(prev_status)["stage"] == "inference_complete", "Exposed panel did not come from the frozen completed study")
    audit = read(previous / "analysis/independent_audit.json")
    check(audit["status"] == "verified" and audit["freeze_sha256"] == source[str(prev_freeze)]
          and audit["manifest_sha256"] == source[str(prev_manifest)] and audit["official_shard_and_photo_bytes_verified"],
          "Previous source study lacks its verified natural pixel provenance")
    prior_rows = read(prev_manifest)["items"]
    dev = sorted((item for item in prior_rows if item["role"] == "test_natural"),
                 key=lambda item: rank("development_parent", item["parent"]))[:256]
    lower = manifest["items"][:256]
    check(lower == [item | {"role": "dev"} for item in dev], "Exposed dev sample rows differ from the predetermined subset")
    test = manifest["items"][256:]
    check(all(item["role"] == "test" for item in test)
          and test == sorted(test, key=lambda item: rank("test_parent", item["source_image_id"])),
          "Fresh test panel violates its frozen parent hash order")
    gates = [item["id"] for item in sorted(lower, key=lambda item: rank("gate", item["parent"]))[:4]]
    timing = [item["id"] for item in sorted(test, key=lambda item: rank("timing", item["parent"]))[:32]]
    check(manifest["gates"] == gates and manifest["timing"] == timing, "Gate or timing roster does not replay")

    historical_ids, byte_hashes, rgb_hashes, history, recorded = history_registry(run)
    for path, expected in prep["historical_rosters"].items():
        expected_path = Path(path)
        check(digest(expected_path) == expected["sha256"] and recorded[expected_path.parents[2].name] == expected["parents"],
              f"Earlier exposure roster differs: {expected_path}")
    previous_n = {}
    for old in (previous, earlier):
        old_rows = read(old / "data/manifest.json")["items"]
        parents = {item["source_image_id"]: item for item in old_rows}
        check(len(parents) == 950, f"Earlier parent roster incomplete: {old}")
        previous_n[old.parents[0].name] = len(parents)
        for key, item in parents.items():
            historical_ids.add(key)
            byte_hashes.add(item["source_image_sha256"])
            rgb_hashes.add(item["source_pixel_sha256"])
            width, height = item["original_wh"]
            history.append((int(item["source_dhash64"], 16), math.log(width/height)))
    history.sort(key=lambda row: row[1])
    aspects = [row[1] for row in history]
    accepted_bytes, accepted_rgbs, accepted_near = set(), set(), []
    for item in test:
        _, rgb_hash, key = original_image(item)
        identifier = item["source_image_id"]
        source_sha = item["source_image_sha256"]
        check(identifier not in historical_ids and source_sha not in byte_hashes and source_sha not in accepted_bytes
              and rgb_hash not in rgb_hashes and rgb_hash not in accepted_rgbs,
              f"Fresh test parent duplicates a source, encoded file or decoded RGB: {identifier}")
        lo, hi = bisect_left(aspects, key[1]-ASPECT_TOLERANCE), bisect_right(aspects, key[1]+ASPECT_TOLERANCE)
        check(not any(near(key, older) for older in history[lo:hi]), f"Perceptual test parent already exposed: {identifier}")
        accepted_bytes.add(source_sha)
        accepted_rgbs.add(rgb_hash)
        accepted_near.append(key)
        check(item["dataset"] == "TextVQA_TRAIN" and item["parent"] == f"TextVQA:image:{identifier}"
              and item["variant"] == "base" and item["native_kind"] == "stock"
              and item["image_path"] == item["source_image_path"] and item["image_sha256"] == source_sha
              and item["source_wh"] == item["original_wh"] and item["geometry"] == expected_geometry(item["source_wh"])
              and item["prompt"] == item["question"]+"\nAnswer the question using a single word or phrase.",
              f"Fresh stock source, prompt or +18 geometry does not match: {identifier}")
    check(not any(near(a, b) for a, b in combinations(accepted_near, 2)), "Near duplicate within final test panel")
    pins = read(previous / "data/preparation_audit.json")["official_train_shards_sha256"]
    targets = read(data / "test_targets_private.json")["targets"]
    check(pins == prep["official_train_shards_sha256"] and targets.keys() == {item["id"] for item in test},
          "Official files or private test label roster differs from the frozen study")
    official_test(test, targets, pins, verify_source_bytes)
    return {"status": "verified", "manifest_sha256": digest(manifest_path), "audit_source_sha256": digest(Path(__file__)),
            "roles": counts, "fresh_test_distinct_parents": len(accepted_near), "exact_and_perceptual_overlap": 0,
            "earlier_historical_rosters": recorded, "preceding_parent_registries": previous_n,
            "exposed_development_exact_reuse": len(lower), "gates": len(gates), "independent_timing_parents": len(timing),
            "official_train_source_shards": len(pins), "official_parquet_and_source_photo_bytes_verified": verify_source_bytes}


@lru_cache(maxsize=8)
def source_rgb(path):
    with Image.open(path) as source:
        check(source.mode == "RGB", f"Unexpected original mode in row-transport roster: {path}")
        return source.convert("RGB")


def delivered_wh(item, action):
    grid = item["geometry"][HIGH if action == HIGH else STOCK]["grid"]
    return grid[2]*14, grid[1]*14


def image_sha(image):
    return sha256(image.tobytes()).hexdigest()


def source_preview(source):
    scale = min(1., 192/max(source.size))
    dimensions = tuple(max(1, round(side*scale/32))*32 for side in source.size)
    return source.resize(dimensions, Image.Resampling.BOX)


def density_from_components(components, preview_size, low_height):
    """Recreate frozen support and threshold decisions from actual detector spans."""
    pw, ph = preview_size
    support = np.zeros(BINS, dtype=np.float64)
    accepted = []
    for x0, y0, x1, y1, confidence in components:
        width, height = x1-x0, y1-y0
        px = height*low_height/ph
        if width/height < 2 or width/pw > .85 or not 5 <= px <= 16:
            continue
        y0_bin = max(0, math.floor((y0-.35*height)*BINS/ph))
        y1_bin = min(BINS, math.ceil((y1+.35*height)*BINS/ph))
        weight = confidence*(17-px)/12
        support[y0_bin:y1_bin] = np.maximum(support[y0_bin:y1_bin], weight)
        accepted.append({"box": [x0,y0,x1,y1], "native_height_px": px, "confidence": confidence,
                         "bins": [y0_bin,y1_bin], "weight": weight})
    evidence = {"accepted_spans": accepted, "coverage": float(np.count_nonzero(support)/BINS),
                "band_weights": support.tolist()}
    if not accepted:
        return None, evidence | {"reason": "no_small_horizontal_text"}
    if evidence["coverage"] > .55:
        return None, evidence | {"reason": "insufficient_low_text_rows"}
    padded = np.r_[support[0], support, support[-1]]
    raw = 1.+.125*(padded[:-2]+2*padded[1:-1]+padded[2:])
    low, high = 0., 1.
    for _ in range(48):
        candidate = (low+high)/2
        if np.clip(raw*candidate,.85,1.25).mean() < 1:
            low = candidate
        else:
            high = candidate
    density = np.clip(raw*((low+high)/2), .85, 1.25)
    density /= density.mean()
    gain = float(np.dot(support, density-1)/support.sum())
    reason = "eligible_small_horizontal_text" if gain >= .10 else "small_predicted_vertical_gain"
    return (density if gain >= .10 else None), evidence | {"reason": reason, "content_weighted_slope_gain": gain}


def control_density(density, support):
    support = np.asarray(support)
    rotations = {shift: np.r_[density[-shift:], density[:-shift]] for shift in range(1, BINS)}
    shift, shifted = min(rotations.items(), key=lambda item: (float(np.dot(item[1],support)),abs(item[0]-16),item[0]))
    check(np.array_equal(np.sort(shifted),np.sort(density)), "Shifted density dose changed")
    return shifted, {"row_shift_bins": shift, "boosted_band_overlap": float(np.mean(shifted[support>0] > 1.+1e-9)),
                     "shifted_content_weighted_slope_gain": float(np.average(shifted-1,weights=support))}


def project(source, size, density):
    """Replay the full-width bicubic mapping and verify the actual rounded slopes."""
    values = np.asarray(density, dtype=np.float64)
    width, height = size
    check(values.shape == (BINS,) and np.isfinite(values).all() and np.min(values) >= .85-1e-11
          and np.max(values) <= 1.25+1e-11 and math.isclose(float(values.mean()),1,abs_tol=1e-12),
          "Requested density violates configured slopes or native canvas")
    if np.all(values == 1):
        return source.resize(size, Image.Resampling.BICUBIC), (1.,1.)
    projected_edges = np.cumsum(np.r_[0.,values], dtype=np.float64)*height/BINS
    projected_edges[-1] = height
    rows = sorted({0,height,*map(int,np.rint(projected_edges))})
    points = np.interp(rows,projected_edges,np.arange(BINS+1,dtype=np.float64)/BINS)
    width, height = size
    result = Image.new("RGB",size)
    slopes = []
    for left,right,y0,y1 in zip(rows[:-1],rows[1:],points[:-1],points[1:],strict=True):
        check(right > left and y1 > y0, "Rounded row transport cropped or duplicated vertical support")
        slopes.append((right-left)/(height*(y1-y0)))
        block = source.resize((width,right-left),Image.Resampling.BICUBIC,
                              box=(0.,float(y0*source.height),float(source.width),float(y1*source.height)))
        result.paste(block,(0,left))
    check(rows[0] == 0 and rows[-1] == height and points[0] == 0 and points[-1] == 1
          and min(slopes) >= .85-1e-10 and max(slopes) <= 1.25+1e-10,
          "Realized native-height warp did not preserve all vertical support within slope bounds")
    return result, (min(slopes),max(slopes))


class Pixels:
    """Rerun only the pinned CPU word detector, reconstruct all geometry separately."""

    def __init__(self, run):
        from scripts.rres_auto_roi import locator

        self.locator = locator
        self.detector = locator.Locator()
        snap = run / "snapshot/Qwen_vl/scripts/rres_auto_roi/locator.py"
        if snap.exists():
            check(digest(Path(locator.__file__)) == digest(snap), "Live detector dependencies differ from the frozen worker")
        self.plans = {}
        self.declared = {}
        self.extrema = []
        self.control_overlap = {}

    def plan(self,item):
        uid = item["id"]
        if uid in self.plans:
            return self.plans[uid]
        source = source_rgb(item["source_image_path"])
        thumb = source_preview(source)
        im = np.asarray(thumb,dtype=np.float32)/255.
        packed = np.ascontiguousarray(((im[...,::-1]-self.locator._MEAN)/self.locator._STD).transpose(2,0,1)[None])
        prediction, = self.detector.session.run(None,{self.detector.input_name:packed})
        probabilities = prediction[0,0]
        check(prediction.shape == (1,1,thumb.height,thumb.width) and np.isfinite(probabilities).all(),
              f"Independent word detector returned malformed probabilities: {uid}")
        mask = (probabilities>.30).astype(np.uint8)
        _, labels, stats, _ = self.detector.cv2.connectedComponentsWithStats(mask,connectivity=8)
        summed = np.bincount(labels.ravel(),weights=probabilities.ravel(),minlength=len(stats))
        candidates = []
        for offset,(x,y,w,h,area) in enumerate(stats[1:],1):
            x,y,w,h,area = map(int,(x,y,w,h,area))
            probability = float(summed[offset]/area)
            if min(w,h)>=3 and area>=15 and w*h<=thumb.width*thumb.height*.24 and probability>=.60:
                candidates.append((probability,area/(w*h),[x,y,x+w,y+h]))
        candidates.sort(key=lambda entry:(-entry[0],-entry[1],entry[2]))
        components = [(*box,confidence) for confidence,_,box in candidates[:64]]
        density,evidence = density_from_components(components,thumb.size,delivered_wh(item,STOCK)[1])
        evidence.update(preview_wh=list(thumb.size),detected_components=len(components),detector_calls=1)
        self.plans[uid] = (density,evidence)
        return self.plans[uid]

    def replay(self,item,arm,row):
        uid = item["id"]
        source = source_rgb(item["source_image_path"])
        view = row["view"]
        trigger = self.locator.question_hints(item["question"])["text_readout"] if arm in ARMS else None
        check(row["text_readout"] is trigger, f"Question route differs from frozen rule: {uid}/{arm}")
        density = None
        if arm in (STOCK,HIGH):
            action = arm
        elif arm == BASELINE:
            action = HIGH if trigger else STOCK
        elif arm == POLICY and trigger is False:
            action = STOCK
            check(view["reason"] == "question_rule_native" and view["detector_calls"] == 0,
                  f"Policy processed a non-readout image with OCR: {uid}")
        elif arm == POLICY:
            density, expected = self.plan(item)
            action = ACTIVE if density is not None else HIGH
            equivalent(expected,{key:view[key] for key in expected},f"independent CPU OCR support {uid}")
            check(("density" in view) == (density is not None), f"Rendered non-qualifying band support: {uid}")
        else:
            branch = self.locator.question_hints(item["question"])["text_readout"]
            check(view["detector_calls"] == 0, f"Explicit or control request recomputed detector: {uid}/{arm}")
            if branch:
                density,evidence = self.plan(item)
                action = ACTIVE if density is not None else HIGH
            else:
                action = STOCK
            if arm in DIAGNOSTICS:
                check(density is not None, f"A non-activated policy ran a mechanism control: {uid}/{arm}")
            if arm == SHIFTED:
                original = self.declared[uid]
                density,shift = control_density(original["density"],original["band_weights"])
                equivalent(shift,{key:view[key] for key in shift},f"same-dose shifted support {uid}")
                self.control_overlap[uid] = shift["boosted_band_overlap"]
            elif arm == LOW:
                source = source.resize(delivered_wh(item,STOCK),Image.Resampling.BICUBIC)
                check(view["source_rgb_sha256"] == image_sha(source), f"Control did not start from original native thumbnail: {uid}")
        check(row["action"] == action, f"Native/fallback/activation decision differs: {uid}/{arm}")
        wh = delivered_wh(item,action)
        if density is None:
            image = source.resize(wh,Image.Resampling.BICUBIC)
        else:
            recorded = np.asarray(view["density"],dtype=np.float64)
            check(recorded.shape == density.shape and np.allclose(recorded,density,rtol=1e-12,atol=1e-12),
                  f"Realized density differs from frozen independent threshold allocation: {uid}/{arm}")
            if arm == POLICY:
                remembered = self.declared.setdefault(uid,{"density":recorded,"band_weights":view["band_weights"]})
                check(np.array_equal(remembered["density"],recorded) and remembered["band_weights"] == view["band_weights"],
                      f"Repeated view did not use the same density: {uid}")
            image, extrema = project(source,wh,recorded)
            self.extrema.append(extrema)
        check(image_sha(image) == row["rgb_sha256"], f"Raw image → delivered raster bytes do not replay: {uid}/{arm}")
        selection = view["selection_ms"]
        check(math.isfinite(selection) and 0 <= selection <= row["elapsed_ms"] and (arm in ARMS or selection == 0),
              f"Invalid charged front-end wall time: {uid}/{arm}")
        if arm == POLICY and trigger:
            check(view["plan_ms"] > 0 and view["resample_ms"] > 0
                  and view["plan_ms"]+view["resample_ms"] <= selection,
                  f"Charged end-to-end time missed CPU detection or rendering: {uid}")
        return action


def record_identity(key,item,row,pixels):
    kind,uid,arm,repeat,cap = key
    check((row["kind"],row["id"],row["arm"],row["repeat"]) == key[:4]
          and (row["dataset"],row["parent"],row["role"],row["image_path"],row["prompt"]) ==
          (item["dataset"],item["parent"],item["role"],item["image_path"],item["prompt"]),
          f"Raw inference identity differs from frozen source: {key}")
    action = pixels.replay(item,arm,row)
    geometry = item["geometry"][HIGH if action == HIGH else STOCK]
    forced = kind in {"gate","timing","warmup"}
    check(row["status"] == "complete" and not row["deadline_exceeded_on_return"] and not row["budget_interrupted"]
          and row["runtime_integrity"] and all(row["runtime_integrity"].values())
          and row["vision_calls"] == 1 and row["image_grid_thw"] == [geometry["grid"]]
          and row["initial_visual_tokens"] == row["actual_keep_tokens"] == geometry["tokens"]
          and row["pixel_values_shape"][0] == 4*geometry["tokens"]
          and row["source_image_size"] == item["source_wh"] and row["image_wh"] == list(delivered_wh(item,action))
          and row["min_pixels"] == row["max_pixels"] == geometry["pixels"]
          and row["keep_ratio"] == 1 and not row["pruning"]["applied"] and row["pruning"]["removed_visual_tokens"] == 0
          and IS_SHA(row["input_ids_sha256"]), f"Actual single encode or native vision interface differs: {key}")
    check(row["force_length"] == forced and row["gate_mode"] == (kind=="gate")
          and 0 < row["generated_tokens"] == len(row["output_token_ids"]) <= cap and cap == (FIXED_CAP if forced else NATURAL_CAP)
          and row["truncated"] == (not forced and row["cap_reached"] and not row["stopped_on_eos"])
          and 0 < row["first_token_seconds"] <= row["elapsed_seconds"] and math.isfinite(row["elapsed_ms"])
          and math.isclose(row["elapsed_ms"],1000*row["elapsed_seconds"],abs_tol=1e-8),
          f"Decode or measured request timing is invalid: {key}")
    if forced:
        check(row["generated_tokens"] == cap and row["resource"]["resource_competed"] is False,
              f"Fixed generation timing ran under competition or changed length: {key}")
    if kind == "gate":
        check(row["first_logits_finite"] is True
              and all(IS_SHA(row[field]) for field in ("first_logits_sha256","embeddings_sha256")),
              f"Needed identity witness missing: {key}")


def execution_gates(manifest,stage,items,question_hints):
    gates = list(manifest["gates"])
    active = stage["active_gate"]
    if active not in gates:
        prior = next(uid for uid in reversed(gates) if not question_hints(items[uid]["question"])["text_readout"])
        gates[gates.index(prior)] = active
    check(len(set(gates)) == 4 and all(items[uid]["role"]=="dev" for uid in gates),
          "Frozen geometry gate is not an exposed source parent")
    return gates


def requests_roster(manifest,stage,active,gates):
    timing = manifest["timing"]
    dev,test = ([item["id"] for item in manifest["items"] if item["role"] == role] for role in ("dev","test"))
    order = {
        "gate":[("gate",uid,arm,0,FIXED_CAP) for uid in gates for arm in GATE_ARMS],
        "historical_replay":[("historical_replay",uid,BASELINE,0,NATURAL_CAP) for uid in gates],
        "dev_qa":[("dev_qa",uid,POLICY,0,NATURAL_CAP) for uid in request_order(dev,"row-transport/dev")],
        "warmup":[("warmup",timing[0],arm,0,FIXED_CAP) for arm in ARMS],
        "timing":[("timing",uid,arm,repeat,FIXED_CAP) for repeat in range(stage["timing_repeats"])
                  for uid in request_order(timing,f"row-transport/time/{repeat}")
                  for arm in request_order(ARMS,f"row-transport/time/{repeat}/{uid}")],
        "qa":[("qa",uid,arm,0,NATURAL_CAP) for uid in request_order(test,"row-transport/test")
              for arm in request_order(ARMS,f"row-transport/test/{uid}")],
    }
    fixed = request_order(dev,"row-transport/diagnostic")[:stage["diagnostic_cap"]]
    eligible = [uid for uid in fixed if uid in active]
    if eligible:
        order["diagnostic_qa"] = [("diagnostic_qa",uid,arm,0,NATURAL_CAP) for uid in eligible
                                  for arm in request_order(DIAGNOSTICS,f"row-transport/diagnostic/{uid}")]
    return order,{"frozen_candidates":fixed,"active_ids":eligible,"controls":list(DIAGNOSTICS)}


def audit_ledger(run,manifest,items,stage,status,freeze_sha):
    database = (run/"requests.sqlite").as_uri()+"?mode=ro"
    pixels = Pixels(run)
    witness = sha256()
    records, payloads = {},{}
    order = defaultdict(list)
    with closing(sqlite3.connect(database,uri=True)) as connection:
        check(connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Raw SQLite request ledger is damaged")
        metadata = {key:json.loads(value) for key,value in connection.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"] == freeze_sha and math.isfinite(metadata["deadline_unix"]), "Raw journal and run freeze differ")
        cursor = connection.execute("SELECT record_id,kind,id,arm,repeat,cap,payload_json,dataset,parent FROM records ORDER BY record_id")
        for rid,kind,uid,arm,repeat,cap,body,dataset,parent in cursor:
            key = (kind,uid,arm,repeat,cap)
            row = json.loads(body)
            item = items[uid]
            check(key not in records and (dataset,parent)==(item["dataset"],item["parent"]), f"Ledger contains a duplicate or wrong parent: {key}")
            record_identity(key,item,row,pixels)
            records[key] = row|{"record_id":rid}
            payloads[key] = body
            order[kind].append(key)
        active = {uid for (kind,uid,_,_,_),row in records.items() if kind=="dev_qa" and row["action"]==ACTIVE}
        gates = execution_gates(manifest,stage,items,pixels.locator.question_hints)
        check(gates == read(run/"cpu_preflight.json")["gate_roster"], "Actual gate roster differs from CPU preflight")
        expected,diagnostic = requests_roster(manifest,stage,active,gates)
        counts = {kind:len(group) for kind,group in order.items()}
        check(order == expected and counts == status["counts"]
              and {kind:counts[kind] for kind in stage["expected_counts"]} == stage["expected_counts"]
              and diagnostic == read(run/"diagnostic_roster.json"),
              "Actual ordered raw request roster or answer-independent diagnostic activation differs")
        attempts = Counter()
        qualified = set()
        for kind,uid,arm,repeat,cap,state,body,start,end in connection.execute(
            "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"
        ):
            key = (kind,uid,arm,repeat,cap)
            check(key in payloads and end is not None and 0 < start <= end and state not in {"started","returned_unvalidated"},
                  f"Unknown or incomplete raw attempt: {key}")
            attempts[state] += 1
            if state == "qualified":
                check(key not in qualified and body == payloads[key], f"Promoted row does not match raw attempt bytes: {key}")
                qualified.add(key)
        check(qualified == payloads.keys(), "A qualified record is missing its matching raw attempt")
    for key in sorted(payloads):
        witness.update((payloads[key]+"\n").encode())
    return records,counts,dict(attempts),witness.hexdigest(),pixels


def exposed_references(run,items):
    data = run/"data"
    exported = read(data/"dev_references.json")
    labels = read(data/"dev_targets_private.json")["targets"]
    refs = exported["items"]
    previous = run.parents[1]/"rres_effect_distill/run_20261127"
    paths = [data/"manifest.json",previous/"data/test_targets_private.json",previous/"analysis/scores.json",
             previous/"requests.sqlite"]
    snapshot = run/"snapshot"
    transport = snapshot/"Qwen_vl/scripts/rres_row_transport/transport.py"
    navigation = snapshot/"navigation/rres_row_transport_prereg_20261127.md"
    provenance = exported["provenance"]
    hashes = {Path(key).name:value for key,value in provenance.items()}
    original_protocol = hashes[navigation.name]
    snapshot_protocol = digest(navigation)
    if original_protocol != snapshot_protocol:
        sections = navigation.read_bytes().split(b"\n\n")
        inserted = [i for i,entry in enumerate(sections)
                    if entry.startswith("输入检测器的预览最长边 192 像素。".encode())]
        check(len(inserted)==1 and sha256(b"\n\n".join(sections[:inserted[0]]+sections[inserted[0]+1:])).hexdigest()==original_protocol,
              "The post-export protocol change exceeded the source-only preflight paragraph")
    check(all(provenance[str(path)] == digest(path) for path in paths)
          and hashes[transport.name] == digest(transport), "Exposed references were not sealed against the exact transported rule")
    dev = {uid for uid,item in items.items() if item["role"]=="dev"}
    check(refs.keys() == labels.keys() == dev and all(row.keys()=={STOCK,BASELINE} for row in refs.values()),
          "Development source references are incomplete or contain fresh test IDs")
    old_labels = read(previous/"data/test_targets_private.json")["targets"]
    check(labels == {uid:old_labels[uid] for uid in dev}, "Prior ten-vote exposed targets changed")
    prove = { (row["id"],row["arm"]):row for row in read(previous/"analysis/scores.json")
              if row["id"] in dev and row["arm"] in (STOCK,BASELINE)}
    visited = set()
    raw = (previous/"requests.sqlite").as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(raw,uri=True)) as connection:
        for uid,arm,rid,body in connection.execute(
            "SELECT id,arm,record_id,payload_json FROM records WHERE kind='qa' AND arm IN ('rres20','question_uniform118')"
        ):
            if uid not in dev:
                continue
            request = json.loads(body)
            reference = refs[uid][arm]
            source = prove[uid,arm]
            check(reference == {key:request[key] for key in reference.keys()-{"record_id","score"}} |
                  {"record_id":rid,"score":source["score"]}
                  and source["record_id"] == rid and source["text"] == request["text"]
                  and request["image_path"] == items[uid]["image_path"] and request["prompt"] == items[uid]["prompt"]
                  and request["vision_calls"] == 1, f"Exposed same-image reference is not the actual prior raw answer: {uid}/{arm}")
            visited.add((uid,arm))
    check(visited == {(uid,arm) for uid in dev for arm in (STOCK,BASELINE)}, "An expected development reference was absent")
    return refs,labels,{"transport_rule_sha256":hashes[transport.name],"development_export_protocol_sha256":original_protocol,
                        "execution_protocol_sha256":snapshot_protocol,
                        "added_source_only_preflight_paragraph_verified":original_protocol!=snapshot_protocol}


def fallback_identity(policy,baseline):
    if policy["action"] != ACTIVE:
        check(all(policy[key]==baseline[key] for key in (*REPLAY_FIELDS,"rgb_sha256")),
              f"Fallback changed actual answer tokens or raster: {policy['id']}")
        return True
    return False


def audit_gates(run,gates,stage,records,refs):
    saved = read(run/"gpu_gates.json")
    check(saved.keys() == set(gates), "Interface gate roster incomplete")
    active_gates = 0
    for uid in gates:
        variants = {arm:records["gate",uid,arm,0,FIXED_CAP] for arm in GATE_ARMS}
        strong = variants[BASELINE]
        policy = variants[POLICY]
        prev = refs[uid][BASELINE]
        replay = records["historical_replay",uid,BASELINE,0,NATURAL_CAP]
        checks = {"question_rule_exact":all(strong[key]==variants[strong["action"]][key] for key in IDENTITY_FIELDS),
                  "historical_natural_replay_exact":all(replay[key]==prev[key] for key in REPLAY_FIELDS),
                  "candidate_explicit_replay_exact":all(policy[key]==variants[EXPLICIT][key] for key in IDENTITY_FIELDS),
                  "all_one_visual_encode":all(row["vision_calls"]==1 for row in variants.values())}
        if uid == stage["active_gate"]:
            checks["cpu_qualified_active_policy"] = policy["action"] == ACTIVE
        if policy["action"] == ACTIVE:
            active_gates += 1
            checks["active_candidate_same_native_grid"] = all(
                policy[key]==variants[STOCK][key] for key in ("input_ids_sha256","image_grid_thw","actual_keep_tokens"))
            checks["active_candidate_routes_distinct_rgb"] = policy["rgb_sha256"] != variants[STOCK]["rgb_sha256"]
        else:
            checks["candidate_fallback_exact"] = all(policy[key]==variants[policy["action"]][key] for key in IDENTITY_FIELDS)
        check(all(checks.values()) and saved[uid]=={"checks":checks,"selected_action":policy["action"]},
              f"GPU gate does not replay exactly: {uid}")
    return {"passed":True,"four_source_gates":len(saved),"activated_native_geometry_gates":active_gates}


def deployment_scores(run, manifest, items, records, refs, targets, tape_sha, counts, attempts):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normalize = OfficialMetrics().namespace["process_answer"]
    groups = {role:[uid for uid,item in items.items() if item["role"]==role] for role in ("dev","test")}
    check(all(set(groups[role]) == targets[role].keys() for role in groups), "Private labels cross image roles")
    normalized = {uid:[normalize(vote) for vote in target["answers"]] for private in targets.values()
                  for uid,target in private.items()}

    def score(uid, text):
        votes = normalized[uid]
        answer = normalize(text)
        agreement = votes.count(answer)
        return sum(min(1,(agreement-(vote==answer))/3) for vote in votes)/len(votes)

    published = read(run/"analysis/scores.json")
    rows = {(row["id"],row["arm"]):row for row in published}
    check(len(rows) == len(published) == sum(counts.get(kind,0) for kind in ("qa","dev_qa","diagnostic_qa")),
          "Formal exposed/test/diagnostic scores are incomplete or repeated")
    scores = {}
    qa = []
    for key,row in records.items():
        kind,uid,arm,_,_ = key
        if kind not in {"qa","dev_qa","diagnostic_qa"}:
            continue
        if kind == "qa":
            qa.append(row)
        value = score(uid,row["text"])
        scores[uid,arm] = value
        equivalent({"id":uid,"parent":items[uid]["parent"],"role":items[uid]["role"],"arm":arm,"score":value,
                    "text":row["text"],"action":row["action"],"record_id":row["record_id"]},
                   rows[uid,arm],f"Independent official ten-vote score {uid}/{arm}")
    fallback = Counter()
    for uid in groups["dev"]:
        old = refs[uid][BASELINE]
        value = score(uid,old["text"])
        equivalent(value,old["score"],f"Exact previous dev baseline consensus {uid}")
        scores[uid,BASELINE] = value
        fallback["dev"] += fallback_identity(records["dev_qa",uid,POLICY,0,NATURAL_CAP],old)
    for uid in groups["test"]:
        fallback["test"] += fallback_identity(records["qa",uid,POLICY,0,NATURAL_CAP],records["qa",uid,BASELINE,0,NATURAL_CAP])
    for uid in manifest["timing"]:
        for repeat in range(2):
            fallback["timing"] += fallback_identity(records["timing",uid,POLICY,repeat,FIXED_CAP],
                                                     records["timing",uid,BASELINE,repeat,FIXED_CAP])
    comparisons = {role:qa_comparison([scores[uid,POLICY] for uid in ids],[scores[uid,BASELINE] for uid in ids])
                   for role,ids in groups.items()}
    action_counts = {role:dict(Counter(records["qa" if role=="test" else "dev_qa",uid,POLICY,0,NATURAL_CAP]["action"]
                                      for uid in ids)) for role,ids in groups.items()}
    diag_ids = read(run/"diagnostic_roster.json")["active_ids"]
    comparisons_diag = {arm:qa_comparison([scores[uid,POLICY] for uid in diag_ids],[scores[uid,arm] for uid in diag_ids])
                        for arm in DIAGNOSTICS} if diag_ids else {}
    wall,front,summaries = {},{},{}
    for arm in ARMS:
        grouped = [[records["timing",uid,arm,repeat,FIXED_CAP] for repeat in range(2)] for uid in manifest["timing"]]
        fixed = [row for pair in grouped for row in pair]
        values = [row["elapsed_ms"] for row in fixed]
        wall[arm] = np.array([np.mean([row["elapsed_ms"] for row in pair]) for pair in grouped])
        front[arm] = {"mean_ms":float(np.mean([row["view"]["selection_ms"] for row in fixed])),
                      "max_ms":float(max(row["view"]["selection_ms"] for row in fixed)),
                      "timed_action_counts":dict(Counter(row["action"] for row in fixed))}
        summaries[arm] = {"n":len(fixed),"mean_ms":float(np.mean(values)),"p95_ms":float(np.quantile(values,.95)),
                          "first_mean_ms":float(1000*np.mean([row["first_token_seconds"] for row in fixed])),
                          "mean_visual_tokens":float(np.mean([row["actual_keep_tokens"] for row in fixed]))}
    choose = bootstrap_matches(wall[POLICY])
    ratios = wall[POLICY][choose].mean(axis=1)/wall[BASELINE][choose].mean(axis=1)
    latency = {"ratio":float(wall[POLICY].mean()/wall[BASELINE].mean()),"ci95":np.quantile(ratios,[.025,.975]).tolist()}
    primary = comparisons["test"]
    result = {"freeze_sha256":tape_sha,"counts":counts,"attempts":attempts,"quality":comparisons,
              "diagnostic_quality":comparisons_diag,"timing":summaries,"latency_ratio":latency,
              "actions":action_counts,"qualified":primary["delta_pp"]>0 and primary["ci95_pp"][0]>0 and latency["ci95"][1]<=1.03,
              "empty":sum(not row["text"].strip() for row in qa),"truncated":sum(row["truncated"] for row in qa),
              "qa_competition":sum(row["resource"]["resource_competed"] for row in qa)}
    formal = read(run/"analysis/report.json")
    equivalent(result,{key:formal[key] for key in result},"Official independent deployed score and actual paired latency")
    return result|{"exact_fallback_replays":dict(fallback),"measured_front_end":front}


def full_audit(run):
    status = read(run/"status.json")
    check(status["stage"]=="inference_complete", "Wait for complete physical QA and timing before scoring")
    stage = read(run/"stage.json")
    check(0 < status["elapsed_post_load_s"] <= stage["seconds"], "Worker exceeded the frozen post-load bound")
    data = audit_data(run,verify_source_bytes=True)
    freeze_sha,files = verify_frozen_inputs(run)
    manifest = read(run/"data/manifest.json")
    items = {item["id"]:item for item in manifest["items"]}
    refs,dev,provenance = exposed_references(run,items)
    test = read(run/"data/test_targets_private.json")["targets"]
    records,counts,attempts,payload_sha,pixels = audit_ledger(run,manifest,items,stage,status,freeze_sha)
    gates = audit_gates(run,execution_gates(manifest,stage,items,pixels.locator.question_hints),stage,records,refs)
    results = deployment_scores(run,manifest,items,records,refs,{"dev":dev,"test":test},freeze_sha,counts,attempts)
    overlap = list(pixels.control_overlap.values())
    transport = {"rerun_unique_cpu_detector_requests":len(pixels.plans),
                 "verified_warped_rasters":len(pixels.extrema),
                 "realized_minimum_slope":min(value[0] for value in pixels.extrema),
                 "realized_maximum_slope":max(value[1] for value in pixels.extrema),
                 "sham_supported_bin_overlap":{"n":len(overlap),"nonzero":sum(value>0 for value in overlap),
                                               "mean":float(np.mean(overlap)) if overlap else None,
                                               "maximum":max(overlap) if overlap else None}}
    return data|{"freeze_sha256":freeze_sha,"frozen_files_verified":files,"gates":gates,
                 "exposed_reference_provenance":provenance,
                 "qualified_request_payload_sha256":payload_sha,"actual_one_vision_encode_count":len(records),
                 "exact_same_source_delivered_rgb_count":len(records),"geometry":transport,"results":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-bytes", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    result = full_audit(run) if args.full else audit_data(run, args.source_bytes)
    folder = run / "analysis"
    folder.mkdir(exist_ok=True)
    path = folder / ("independent_audit.json" if args.full else "independent_data_audit.json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
