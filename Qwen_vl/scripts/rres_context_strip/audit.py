"""Independently audit packed context/detail inference and natural evaluation."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from contextlib import closing
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image

from scripts.rres_counterfactual_train.audit import (
    ASPECT_TOLERANCE, FIXED_CAP, IS_SHA, NATURAL_CAP, bootstrap_matches, check, digest, equivalent,
    expected_geometry, history_registry, near, original_image, qa_comparison, read, request_order, verify_frozen_inputs,
)
from scripts.rres_row_transport.audit import (
    BASELINE, HIGH, IDENTITY_FIELDS, REPLAY_FIELDS, STOCK, execution_gates,
    image_sha, official_test, rank as shared_test_rank, source_preview, source_rgb,
)


SALT = "rres-context-strip-20261127"
COUNTS = {"dev": 256, "test": 512}
POLICY, ACTIVE, EXPLICIT = "context_strip", "strip_active", "strip_explicit"
LOW, SHIFT = "strip_low_pixels", "strip_shifted"
ARMS = (BASELINE, POLICY)
DIAGNOSTICS = (LOW, SHIFT)
GATES = (STOCK, HIGH, BASELINE, POLICY, EXPLICIT)


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest()


def audit_data(run, verify_source_bytes=False):
    data = run/"data"
    manifest_path = data/"manifest.json"
    manifest = read(manifest_path)
    prep = read(data/"preparation_audit.json")
    records = manifest["items"]
    counts = dict(Counter(item["role"] for item in records))
    check(counts == COUNTS == manifest["counts"] == prep["selected_counts"]
          and prep["selection_salt"] == SALT and prep["fresh_selection_salt"] == "rres-row-transport-20261127"
          and len({item["id"] for item in records}) == len({item["parent"] for item in records}) == 768,
          "Context-strip roster is not the frozen duplicate-free 256/512 parent panel")
    outputs = run.parents[1]
    previous = outputs/"rres_row_transport/run_20261127"
    effect = outputs/"rres_effect_distill/run_20261127"
    older = outputs/"rres_counterfactual_train/run_20261127"
    old_m = previous/"data/manifest.json"
    old_f = previous/"freeze.json"
    old_s = previous/"status.json"
    effect_m = effect/"data/manifest.json"
    effect_f = effect/"freeze.json"
    effect_s = effect/"status.json"
    dependencies = {str(path):digest(path) for path in (old_m,old_f,old_s,effect_m,effect_f,effect_s)}
    check(dependencies == prep["source_files_sha256"], "Historical immutable parent source receipts differ")
    for roster,freeze,status in ((old_m,old_f,old_s),(effect_m,effect_f,effect_s)):
        frozen = {item["path"]:item["sha256"] for item in read(freeze)["files"]}
        check(frozen[str(roster)] == dependencies[str(roster)] and read(status)["stage"] == "inference_complete",
              f"Source roster did not belong to a completed frozen previous study: {roster}")
    proof = read(previous/"analysis/independent_audit.json")
    check(proof["status"] == "verified" and proof["freeze_sha256"] == digest(old_f)
          and proof["manifest_sha256"] == digest(old_m) and proof["official_parquet_and_source_photo_bytes_verified"],
          "Preceding exposed source roster lacks verified original file provenance")

    old_rows = read(old_m)["items"]
    eligible_dev = sorted((item for item in old_rows if item["role"]=="test"),
                          key=lambda item:rank("development_parent",item["parent"]))
    check(len(eligible_dev)==512 and records[:256]==[item|{"role":"dev"} for item in eligible_dev[:256]]
          and prep["dev_reused_after_previous_test"]==256, "Dev did not reconstruct the frozen old subset")
    dev,test = records[:256],records[256:]
    check(all(item["role"]=="test" for item in test)
          and test == sorted(test,key=lambda item:shared_test_rank("test_parent",item["source_image_id"])),
          "Fresh panel did not preserve the continuing salted parent order")
    gates = [item["id"] for item in sorted(dev,key=lambda item:rank("gate",item["parent"]))[:4]]
    timing = [item["id"] for item in sorted(test,key=lambda item:rank("timing",item["parent"]))[:32]]
    check(gates == manifest["gates"] and timing == manifest["timing"], "Four dev gates or 32 timing parents changed")

    historic, encoded, rgbs, hashes, witnesses = history_registry(run)
    for raw,entry in prep["historical_rosters"].items():
        path = Path(raw)
        check(digest(path)==entry["sha256"] and witnesses[path.parents[2].name]==entry["parents"],
              f"Historical exposure roster bytes or counts changed: {path}")
    prior = {}
    for directory,expected in ((older,950),(effect,950),(previous,768)):
        items = {item["source_image_id"]:item for item in read(directory/"data/manifest.json")["items"]}
        check(len(items)==expected, f"Previous exposure roster lost a registered parent: {directory}")
        prior[directory.parent.name] = len(items)
        for uid,item in items.items():
            historic.add(uid)
            encoded.add(item["source_image_sha256"])
            rgbs.add(item["source_pixel_sha256"])
            w,h = item["original_wh"]
            hashes.append((int(item["source_dhash64"],16),math.log(w/h)))
    check(prep["all_row_transport_parents_in_exposure_cut"] == prior[previous.parent.name],
          "Fresh exclusion list failed to cover the prior run")
    hashes.sort(key=lambda row:row[1])
    aspects = [row[1] for row in hashes]
    tested_bytes,tested_rgb,tested_near = set(),set(),[]
    for item in test:
        _,rgb,phash = original_image(item)
        original_id = item["source_image_id"]
        item_sha = item["source_image_sha256"]
        check(original_id not in historic and item_sha not in encoded|tested_bytes and rgb not in rgbs|tested_rgb,
              f"Fresh original image identity, file bytes or RGB overlap: {original_id}")
        low,high = bisect_left(aspects,phash[1]-ASPECT_TOLERANCE),bisect_right(aspects,phash[1]+ASPECT_TOLERANCE)
        check(not any(near(phash,old) for old in hashes[low:high]), f"Fresh test image is perceptually exposed: {original_id}")
        tested_bytes.add(item_sha)
        tested_rgb.add(rgb)
        tested_near.append(phash)
        check(item["dataset"]=="TextVQA_TRAIN" and item["parent"]==f"TextVQA:image:{original_id}"
              and item["variant"]=="base" and item["native_kind"]=="stock"
              and item["image_path"]==item["source_image_path"] and item["image_sha256"]==item_sha
              and item["source_wh"]==item["original_wh"] and item["geometry"]==expected_geometry(item["source_wh"])
              and item["prompt"]==item["question"]+"\nAnswer the question using a single word or phrase.",
              f"Source/geometry/question differs from original-stock route: {original_id}")
    check(not any(near(a,b) for a,b in combinations(tested_near,2)), "Nearby perceptual duplicates in fresh split")
    pins = read(previous/"data/preparation_audit.json")["official_train_shards_sha256"]
    labels = read(data/"test_targets_private.json")["targets"]
    check(pins == prep["official_train_shards_sha256"] and labels.keys()=={item["id"] for item in test},
          "Official TRAIN source or ten-vote held-out label membership changed")
    official_test(test,labels,pins,verify_source_bytes)
    return {"status":"verified","manifest_sha256":digest(manifest_path),"audit_source_sha256":digest(Path(__file__)),
            "roles":counts,"exact_reused_dev":len(dev),"distinct_fresh_source_parents":len(tested_near),
            "zero_known_overlap":True,"historical_rosters":witnesses,"preceding_parent_rosters":prior,
            "gates":len(gates),"timing_parents":len(timing),"official_train_shards":len(pins),
            "official_parquet_and_source_photo_bytes_verified":verify_source_bytes}


def grid_wh(geometry):
    _,height,width = geometry["grid"]
    return width*14,height*14


def strip_canvas(native, high):
    width,height = grid_wh(native)
    columns = width//28
    extra_rows = (high["tokens"]-native["tokens"])//columns
    if extra_rows < 1:
        return None
    added_height = 28*extra_rows
    new_height = height+added_height
    actual = columns*(new_height//28)
    check(native["tokens"] < actual <= high["tokens"]
          and actual+columns>high["tokens"], "Strip did not use maximum legal complete rows")
    return {"wh":[width,new_height],"grid":[1,new_height//14,width//14],"tokens":actual,
            "pixels":width*new_height,"added_rows":extra_rows,"added_height":added_height}


def intersections(a,b):
    return max(a[0],b[0]) < min(a[2],b[2]) and max(a[1],b[1]) < min(a[3],b[3])


def offset_roi(roi):
    x0,y0,x1,y1 = roi
    w,h = x1-x0,y1-y0
    options = [(x,y,x+w,y+h) for x in (0.,1.-w) for y in (0.,1.-h)]
    candidates = [candidate for candidate in options if not intersections(roi,candidate)]
    return list(min(candidates,key=lambda b:(-(b[0]-x0)**2-(b[1]-y0)**2,b[1],b[0]))) if candidates else None


def crop_plan(locator, spans, preview, question, original_wh, native, canvas):
    ranked = locator._candidate_scores(spans,preview,locator.question_hints(question))
    candidate,rank_reason,_ = locator._decide(ranked)
    trace = {"rank_reason":rank_reason,"candidate_count":len(ranked)}
    if candidate is None:
        return None,trace|{"reason":"detector_rejected"}
    best = ranked[0]
    next_roi = next((other for other in ranked[1:] if not intersections(best["roi"],other["roi"])),None)
    difference = best["score"]-next_roi["score"] if next_roi is not None else None
    trace.update(detector_confidence=best["confidence"],rank_score=best["score"],rank_margin=difference,
                 preview_box=best["pixel_box"])
    if min(best["confidence"]-.65,best["score"]-.58) < 0 or (difference is not None and difference < .035):
        return None,trace|{"reason":"confidence_or_margin_rejected"}
    nw,nh = grid_wh(native)
    original_w,original_h = original_wh
    native_text_height = (best["pixel_box"][3]-best["pixel_box"][1])/preview[1]*nh
    trace["predicted_native_text_height_px"] = native_text_height
    if not 5 <= native_text_height <= 20:
        return None,trace|{"reason":"not_small_credible_type"}
    roi = list(candidate)
    shifted = offset_roi(roi)
    if shifted is None:
        return None,trace|{"reason":"no_disjoint_same_shape_box"}
    source_w = original_w*(roi[2]-roi[0])
    source_h = original_h*(roi[3]-roi[1])
    factor = min((nw-8)/source_w,(canvas["added_height"]-8)/source_h)
    ow,oh = round(source_w*factor),round(source_h*factor)
    gain = oh/((roi[3]-roi[1])*nh)
    source_gain = min(original_w/nw,original_h/nh)
    trace.update(nominal_vertical_render_gain=gain,original_over_native_sampling=source_gain)
    if gain < 1.35 or source_gain < 1.10 or min(ow,oh) < 2:
        return None,trace|{"reason":"insufficient_real_crop_sampling_gain"}
    left,top = (nw-ow)//2,nh+(canvas["added_height"]-oh)//2
    return {"roi":roi,"offset_roi":shifted,"dst_xyxy":[left,top,left+ow,top+oh],
            "canvas":canvas,"native_wh":[nw,nh]},trace|{"reason":"selected_confident_detail"}


def one_strip(source,thumbnail,plan,control):
    box = plan["offset_roi"] if control=="shifted" else plan["roi"]
    selected = thumbnail if control=="same_low" else source
    roi = [point*length for point,length in zip(box,selected.size*2,strict=True)]
    left,top,right,bottom = plan["dst_xyxy"]
    w,h = thumbnail.size
    cw,ch = plan["canvas"]["wh"]
    check(w==cw and h%28==0 and (ch-h)%28==0 and min(left,w-right,top-h,ch-bottom)>=4
          and not intersections(plan["roi"],plan["offset_roi"]), "Crop crosses exact original pixels or its four-pixel margins")
    original,offset = plan["roi"],plan["offset_roi"]
    check(np.allclose([original[2]-original[0],original[3]-original[1]],
                      [offset[2]-offset[0],offset[3]-offset[1]],rtol=0,atol=2e-16),
          "Shifted source control differs in crop extent")
    detail = selected.resize((right-left,bottom-top),Image.Resampling.BICUBIC,box=roi)
    board = Image.new("RGB",(cw,ch),(245,245,245))
    board.paste(thumbnail,(0,0))
    board.paste(detail,(left,top))
    return board,detail


class StripPixels:
    def __init__(self,run):
        from scripts.rres_auto_roi import locator

        self.locator = locator
        self.detector = locator.Locator()
        snapshot = run/"snapshot/Qwen_vl/scripts/rres_auto_roi/locator.py"
        if snapshot.exists():
            check(digest(Path(locator.__file__))==digest(snapshot), "CPU detector or ranking source changed after freeze")
        self.detected = {}
        self.active = {}

    def plan(self,item,source,canvas):
        uid = item["id"]
        if uid not in self.detected:
            thumb = source_preview(source)
            rgb = np.asarray(thumb,dtype=np.float32)/255.
            normalized = (rgb[...,::-1]-self.locator._MEAN)/self.locator._STD
            inputs = np.ascontiguousarray(normalized.transpose(2,0,1)[None])
            prediction, = self.detector.session.run(None,{self.detector.input_name:inputs})
            check(prediction.shape==(1,1,thumb.height,thumb.width) and np.isfinite(prediction).all(),
                  f"Recorded detector raster does not reproduce the pinned CPU output: {uid}")
            components = self.locator._components(prediction[0,0],self.detector.cv2)
            plan,evidence = crop_plan(self.locator,components,thumb.size,item["question"],source.size,
                                      item["geometry"][STOCK],canvas)
            expected = evidence|{"preview_wh":list(thumb.size),"detector_calls":1,"detected_components":len(components)}
            self.detected[uid] = plan,expected
        return self.detected[uid]

    def replay(self,item,arm,row):
        uid = item["id"]
        source = source_rgb(item["source_image_path"])
        native,high = (item["geometry"][name] for name in (STOCK,HIGH))
        native_wh = grid_wh(native)
        view = row["view"]
        readout = self.locator.question_hints(item["question"])["text_readout"]
        check(row["text_readout"] is (readout if arm in ARMS else None),
              f"Question route or shortcut differed: {uid}/{arm}")
        if arm in (STOCK,HIGH):
            action = arm
        else:
            action = HIGH if readout else STOCK
        plan = None
        canvas = strip_canvas(native,high)
        if arm==POLICY:
            if not readout or canvas is None:
                reason = "no_28px_budget_headroom" if readout else "question_rule_native"
                check(view["detector_calls"]==0 and view["reason"]==reason and "plan" not in view,
                      f"Unconditional collapse or impossible requested tile was sent to the detector: {uid}")
            else:
                plan,expected = self.plan(item,source,canvas)
                equivalent(expected,{key:view[key] for key in expected},f"Independent frozen OCR/rank {uid}")
                check((plan is not None)==("plan" in view), f"Recorded crop activation differs from independent threshold eligibility: {uid}")
            if plan is not None:
                equivalent(plan,view["plan"],f"Independent integer strip plan {uid}")
                action = ACTIVE
            pending = self.active.setdefault(uid,(action,view.get("plan")))
            check(pending==(action,view.get("plan")),f"Repeat selects a different exact executed plan: {uid}")
        elif arm in (*DIAGNOSTICS,EXPLICIT):
            check(view["detector_calls"]==0 and view["reason"]=="explicit_replay",f"Reused plan invoked a second detector: {uid}/{arm}")
            action,plan = self.active[uid]
            if arm in DIAGNOSTICS:
                check(action==ACTIVE, f"Control ran without an acquired trigger and fit plan: {uid}/{arm}")
            if plan is not None:
                check(plan==view["plan"], f"Control differs from its identical parent canvas/layout: {uid}/{arm}")
        check(row["action"]==action, f"Recorded explicit/fallback/strip action differs: {uid}/{arm}")
        if action==ACTIVE:
            recorded = view["plan"]
            check(recorded["canvas"]==canvas and recorded["native_wh"]==list(native_wh),
                  f"Realized physical +18 budget is off-lattice: {uid}/{arm}")
            thumbnail = source.resize(native_wh,Image.Resampling.BICUBIC)
            control = "same_low" if arm==LOW else "shifted" if arm==SHIFT else "original"
            image,detail = one_strip(source,thumbnail,recorded,control)
            native_sha = image_sha(thumbnail)
            check(view["crop_pixel_source"]==control and view["detail_rgb_sha256"]==image_sha(detail)
                  and view["native_thumbnail_rgb_sha256"]==view["preserved_overview_rgb_sha256"]==native_sha
                  and image_sha(image.crop((0,0,*native_wh)))==native_sha,
                  f"Full native upper raster or actual crop ancestry differs: {uid}/{arm}")
            geometry = canvas
        else:
            geometry = item["geometry"][action]
            image = source.resize(grid_wh(geometry),Image.Resampling.BICUBIC)
        check(image_sha(image)==row["rgb_sha256"], f"Decoded original → actual composite pixels do not replay: {uid}/{arm}")
        frontend = view["selection_ms"]
        check(math.isfinite(frontend) and 0<=frontend<=row["elapsed_ms"] and (arm in ARMS or frontend==0),
              f"Recorded latency did not include valid per-question front end: {uid}/{arm}")
        if arm==POLICY and readout and canvas is not None:
            check(view["plan_ms"]>0 and view["resample_ms"]>0 and view["plan_ms"]+view["resample_ms"]<=frontend,
                  f"Charge detection and render even on the paid fallback branch: {uid}")
        return geometry


def raw_request(key,item,row,pixels):
    kind,uid,arm,repeat,cap = key
    check((row["kind"],row["id"],row["arm"],row["repeat"])==key[:4]
          and (row["dataset"],row["role"],row["parent"],row["image_path"],row["prompt"])==
          (item["dataset"],item["role"],item["parent"],item["image_path"],item["prompt"]),
          f"Frozen raw request identity differs: {key}")
    geometry = pixels.replay(item,arm,row)
    rendered = row["rendered_prompt"]
    check(row["image_slots"]==1 and len(rendered)==1 and rendered[0].count("<|vision_start|>")==1 and rendered[0].count("<|vision_end|>")==1
          and rendered[0].count("<|image_pad|>")==1
          and row["image_grid_thw"]==[geometry["grid"]] and row["vision_calls"]==1
          and row["actual_keep_tokens"]==row["initial_visual_tokens"]==geometry["tokens"]
          and row["pixel_values_shape"][0]==4*geometry["tokens"] and row["source_image_size"]==item["source_wh"]
          and row["image_wh"]==list(grid_wh(geometry)) and row["min_pixels"]==row["max_pixels"]==geometry["pixels"]
          and row["keep_ratio"]==1 and not row["pruning"]["applied"] and row["pruning"]["removed_visual_tokens"]==0
          and IS_SHA(row["input_ids_sha256"]),
          f"Actual exactly one image slot/encode, raw grid or retained budget differs: {key}")
    forced = kind in {"gate","timing","warmup"}
    check(row["status"]=="complete" and not row["deadline_exceeded_on_return"] and not row["budget_interrupted"]
          and row["runtime_integrity"] and all(row["runtime_integrity"].values())
          and row["force_length"]==forced and row["gate_mode"]==(kind=="gate")
          and cap==(FIXED_CAP if forced else NATURAL_CAP)
          and 0<row["generated_tokens"]==len(row["output_token_ids"])<=cap
          and row["truncated"]==(not forced and row["cap_reached"] and not row["stopped_on_eos"])
          and math.isfinite(row["elapsed_ms"]) and 0<row["first_token_seconds"]<=row["elapsed_seconds"]
          and math.isclose(row["elapsed_ms"],1000*row["elapsed_seconds"],abs_tol=1e-8),
          f"Generation mode, output length, native handling, or duration differs: {key}")
    if forced:
        check(row["generated_tokens"]==cap and row["resource"]["resource_competed"] is False,
              f"Fixed-length request had competing work or wrong output length: {key}")
    if kind=="gate":
        check(row["first_logits_finite"] is True and all(IS_SHA(row[field]) for field in ("first_logits_sha256","embeddings_sha256")),
              f"Missing physical finite first-logits or image embeddings in validation: {key}")


def expected_roster(manifest,stage,gates,activated):
    timing = manifest["timing"]
    groups = {role:[item["id"] for item in manifest["items"] if item["role"]==role] for role in ("dev","test")}
    fixed = request_order(groups["dev"],"row-transport/diagnostic")[:stage["diagnostic_cap"]]
    diagnostic = [uid for uid in fixed if uid in activated]
    roster = {
        "gate":[("gate",uid,arm,0,FIXED_CAP) for uid in gates for arm in GATES],
        "historical_replay":[("historical_replay",uid,BASELINE,0,NATURAL_CAP) for uid in gates],
        "dev_qa":[("dev_qa",uid,POLICY,0,NATURAL_CAP) for uid in request_order(groups["dev"],"context-strip/dev")],
        "warmup":[("warmup",timing[0],arm,0,FIXED_CAP) for arm in ARMS],
        "timing":[("timing",uid,arm,repeat,FIXED_CAP) for repeat in range(stage["timing_repeats"])
                  for uid in request_order(timing,f"context-strip/timing/{repeat}")
                  for arm in request_order(ARMS,f"context-strip/timing/{repeat}/{uid}")],
        "qa":[("qa",uid,arm,0,NATURAL_CAP) for uid in request_order(groups["test"],"context-strip/test")
              for arm in request_order(ARMS,f"context-strip/test/{uid}")],
    }
    if diagnostic:
        roster["diagnostic_qa"] = [("diagnostic_qa",uid,arm,0,NATURAL_CAP) for uid in diagnostic
                                    for arm in request_order(DIAGNOSTICS,f"context-strip/diagnostic/{uid}")]
    return roster,{"frozen_candidates":fixed,"active_ids":diagnostic,"controls":list(DIAGNOSTICS)}


def exposed_references(run,items):
    folder = run/"data"
    references = read(folder/"dev_references.json")
    targets = read(folder/"dev_targets_private.json")["targets"]
    previous = run.parents[1]/"rres_row_transport/run_20261127"
    previous_labels = previous/"data/test_targets_private.json"
    previous_scores = previous/"analysis/scores.json"
    previous_db = previous/"requests.sqlite"
    shape_source = run/"snapshot/Qwen_vl/scripts/rres_context_strip/strip.py"
    paths = (folder/"manifest.json",previous_labels,previous_scores,previous_db)
    proof = references["provenance"]
    check(all(proof[str(path)]==digest(path) for path in paths)
          and [value for name,value in proof.items() if Path(name).name=="strip.py"]==[digest(shape_source)],
          "Earlier exact baseline replay support or pre-export composition rule digest changed")
    ids = {uid for uid,item in items.items() if item["role"]=="dev"}
    rows = references["items"]
    actual_old_labels = read(previous_labels)["targets"]
    check(ids==rows.keys()==targets.keys() and all(row.keys()=={BASELINE} for row in rows.values())
          and targets=={uid:actual_old_labels[uid] for uid in ids}, "Exposed labels or baseline identities escape the frozen 256 old photos")
    scores = {row["id"]:row for row in read(previous_scores) if row["arm"]==BASELINE and row["id"] in ids}
    seen = set()
    with closing(sqlite3.connect(previous_db.as_uri()+"?mode=ro&immutable=1",uri=True)) as connection:
        for uid,rid,body in connection.execute(
            "SELECT id,record_id,payload_json FROM records WHERE kind='qa' AND arm=?",(BASELINE,)
        ):
            if uid not in ids:
                continue
            row = json.loads(body)
            ref = rows[uid][BASELINE]
            score = scores[uid]
            check(ref=={key:row[key] for key in ref.keys()-{"record_id","score"}}|{"record_id":rid,"score":score["score"]}
                  and row["vision_calls"]==1 and row["image_path"]==items[uid]["image_path"] and row["prompt"]==items[uid]["prompt"]
                  and score["record_id"]==rid and score["text"]==row["text"],f"Earlier recorded baseline replay was not real one-image QA: {uid}")
            seen.add(uid)
    check(seen==ids,"Old comparator ledger missed a declared exposed development question")
    return rows,targets,digest(shape_source)


def audit_ledger(run,manifest,items,stage,status,freeze):
    pixels = StripPixels(run)
    gates = execution_gates(manifest,stage,items,pixels.locator.question_hints)
    check(read(run/"cpu_preflight.json")["gate_roster"]==gates,"Source-qualified live gate substitution did not replay")
    order = {}
    records,bodies = {},{}
    attempts = Counter()
    uri = (run/"requests.sqlite").as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as connection:
        check(connection.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"SQLite ledger has physical corruption")
        metadata = {key:json.loads(value) for key,value in connection.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"]==freeze and math.isfinite(metadata["deadline_unix"]),
              "Raw journal belongs to a different time/roster freeze")
        for rid,kind,uid,arm,rep,cap,body,dataset,parent in connection.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json,dataset,parent FROM records ORDER BY record_id"
        ):
            key = (kind,uid,arm,rep,cap)
            item = items[uid]
            check(key not in records and (dataset,parent)==(item["dataset"],item["parent"]),f"Duplicate or detached journal request: {key}")
            row = json.loads(body)
            raw_request(key,item,row,pixels)
            records[key] = row|{"record_id":rid}
            bodies[key] = body
            order.setdefault(kind,[]).append(key)
        selected = {uid for (kind,uid,_,_,_),row in records.items() if kind=="dev_qa" and row["action"]==ACTIVE}
        expected,diagnostics = expected_roster(manifest,stage,gates,selected)
        counts = {kind:len(rows) for kind,rows in order.items()}
        check(diagnostics==read(run/"diagnostic_roster.json") and expected==order and counts==status["counts"]
              and stage["expected_counts"]=={kind:counts[kind] for kind in stage["expected_counts"]},
              "Natural/diagnostic/timing execution does not match registered interleaved arm order")
        qualified = set()
        for kind,uid,arm,rep,cap,state,body,start,end in connection.execute(
            "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"
        ):
            key = (kind,uid,arm,rep,cap)
            check(key in records and end is not None and 0<start<=end and state not in {"started","returned_unvalidated"},
                  f"Unknown or incomplete raw attempt chronology: {key}")
            attempts[state]+=1
            if state=="qualified":
                check(key not in qualified and body==bodies[key],f"Promoted request and raw payload differ: {key}")
                qualified.add(key)
        check(qualified==records.keys(), "Qualified row without the original raw attempt")
    digest_payload = sha256()
    for key in sorted(bodies):
        digest_payload.update((bodies[key]+"\n").encode())
    return records,counts,dict(attempts),pixels,diagnostics,gates,digest_payload.hexdigest()


def gpu_gates(run,gates,stage,rows,references):
    receipt = read(run/"gpu_gates.json")
    check(receipt.keys()==set(gates),"Recorded GPU gate set differs from freeze")
    for uid in gates:
        fixed = {arm:rows["gate",uid,arm,0,FIXED_CAP] for arm in GATES}
        candidate,baseline = fixed[POLICY],fixed[BASELINE]
        old = references[uid][BASELINE]
        replay = rows["historical_replay",uid,BASELINE,0,NATURAL_CAP]
        checks = {"baseline_matches_explicit_geometry":all(baseline[field]==fixed[baseline["action"]][field] for field in IDENTITY_FIELDS),
                  "historical_baseline_replay":all(replay[field]==old[field] for field in REPLAY_FIELDS),
                  "candidate_matches_explicit_raster":all(candidate[field]==fixed[EXPLICIT][field] for field in IDENTITY_FIELDS),
                  "one_vision_encode_per_call":all(row["vision_calls"]==1 for row in (*fixed.values(),replay)),
                  "one_image_template_slot_per_call":all(row["image_slots"]==1 for row in (*fixed.values(),replay))}
        if uid==stage["active_gate"]:
            checks["source_gate_still_activates"] = candidate["action"]==ACTIVE
        if candidate["action"]==ACTIVE:
            view = candidate["view"]
            checks["exact_native_thumbnail_inside_active_raster"] = (
                view["native_thumbnail_rgb_sha256"]==view["preserved_overview_rgb_sha256"]==fixed[STOCK]["rgb_sha256"])
            checks["budget_bounded_by_actual_same_question_118"] = (
                fixed[STOCK]["actual_keep_tokens"]<candidate["actual_keep_tokens"]<=fixed[HIGH]["actual_keep_tokens"])
        else:
            checks["candidate_fallback_exact"] = all(candidate[field]==fixed[candidate["action"]][field] for field in IDENTITY_FIELDS)
        check(receipt[uid]=={"selected_action":candidate["action"],"checks":checks} and all(checks.values()),
              f"Real Qwen stock/active, previous actual replay, position and cache gate failed: {uid}")
    return {"passed":True,"ids":gates,"active_gate":stage["active_gate"]}


def line_fallback(candidate,strong):
    if candidate["action"]==ACTIVE:
        return 0
    check(all(candidate[key]==strong[key] for key in (*REPLAY_FIELDS,"rgb_sha256")),
          f"Physical fallback pixels or actual answer differs from the strong rule: {candidate['id']}")
    return 1


def analyze_natural(run,manifest,items,rows,counts,attempts,references,labels,diagnostics,freeze):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normalize = OfficialMetrics().namespace["process_answer"]
    groups = {role:[uid for uid,item in items.items() if item["role"]==role] for role in ("dev","test")}
    check(all(labels[role].keys()==set(ids) for role,ids in groups.items()),"Ten official vote labels cross frozen roles")
    votes = {uid:[normalize(vote) for vote in target["answers"]] for private in labels.values() for uid,target in private.items()}

    def score(uid, answer):
        pred = normalize(answer)
        all_votes = votes[uid]
        matching = all_votes.count(pred)
        return sum(min(1,(matching-(vote==pred))/3) for vote in all_votes)/len(all_votes)

    output = read(run/"analysis/scores.json")
    published = {(row["id"],row["arm"]):row for row in output}
    check(len(output)==len(published)==sum(counts.get(kind,0) for kind in ("qa","dev_qa","diagnostic_qa")),
          "Formal per-question scores are missing or duplicate")
    qa,scores = [],{}
    for key,row in rows.items():
        kind,uid,arm,_,_ = key
        if kind not in {"qa","dev_qa","diagnostic_qa"}:
            continue
        value = score(uid,row["text"])
        scores[uid,arm] = value
        if kind=="qa":
            qa.append(row)
        equivalent({"id":uid,"parent":items[uid]["parent"],"role":items[uid]["role"],"arm":arm,"score":value,
                    "text":row["text"],"action":row["action"],"record_id":row["record_id"]},
                   published[uid,arm],f"Official independently recomputed votes {key}")
    fallbacks = Counter()
    for uid in groups["dev"]:
        old = references[uid][BASELINE]
        scores[uid,BASELINE] = score(uid,old["text"])
        equivalent(scores[uid,BASELINE],old["score"],f"Older exact exposed consensus {uid}")
        fallbacks["dev"] += line_fallback(rows["dev_qa",uid,POLICY,0,NATURAL_CAP],old)
    for uid in groups["test"]:
        fallbacks["test"] += line_fallback(rows["qa",uid,POLICY,0,NATURAL_CAP],rows["qa",uid,BASELINE,0,NATURAL_CAP])
    for uid in manifest["timing"]:
        for repeat in range(2):
            fallbacks["timing"] += line_fallback(rows["timing",uid,POLICY,repeat,FIXED_CAP],rows["timing",uid,BASELINE,repeat,FIXED_CAP])
    actions = {role:dict(Counter(rows["qa" if role=="test" else "dev_qa",uid,POLICY,0,NATURAL_CAP]["action"]
                                 for uid in ids)) for role,ids in groups.items()}
    comparisons = {role:qa_comparison([scores[uid,POLICY] for uid in ids],[scores[uid,BASELINE] for uid in ids])
                   for role,ids in groups.items()}
    active = diagnostics["active_ids"]
    controls = {arm:qa_comparison([scores[uid,POLICY] for uid in active],[scores[uid,arm] for uid in active])
                for arm in DIAGNOSTICS} if active else {}
    changed_controls = Counter()
    for uid in active:
        candidate = rows["dev_qa",uid,POLICY,0,NATURAL_CAP]
        for arm in DIAGNOSTICS:
            control = rows["diagnostic_qa",uid,arm,0,NATURAL_CAP]
            check(all(candidate[key]==control[key] for key in
                      ("image_grid_thw","input_ids_sha256","actual_keep_tokens","rendered_prompt"))
                  and candidate["runtime"]["rope_deltas"]==control["runtime"]["rope_deltas"]
                  and candidate["view"]["plan"]==control["view"]["plan"]
                  and candidate["view"]["preserved_overview_rgb_sha256"]==control["view"]["preserved_overview_rgb_sha256"],
                  f"Matched detail compare changed native overview or Qwen image/language position interface: {uid}/{arm}")
            changed_controls[arm] += candidate["view"]["detail_rgb_sha256"]!=control["view"]["detail_rgb_sha256"]
    summaries,mean_parent,frontend = {},{},{}
    for arm in ARMS:
        grouped = [[rows["timing",uid,arm,rep,FIXED_CAP] for rep in range(2)] for uid in manifest["timing"]]
        fixed = [record for pair in grouped for record in pair]
        wall = [record["elapsed_ms"] for record in fixed]
        summaries[arm] = {"n":len(fixed),"mean_ms":float(np.mean(wall)),"p95_ms":float(np.quantile(wall,.95)),
                          "first_mean_ms":float(1000*np.mean([record["first_token_seconds"] for record in fixed])),
                          "mean_visual_tokens":float(np.mean([record["actual_keep_tokens"] for record in fixed]))}
        mean_parent[arm] = np.array([np.mean([record["elapsed_ms"] for record in pair]) for pair in grouped])
        frontend[arm] = {"measured_selection_mean_ms":float(np.mean([record["view"]["selection_ms"] for record in fixed])),
                         "timed_actions":dict(Counter(record["action"] for record in fixed))}
    instances = bootstrap_matches(mean_parent[POLICY])
    delta = mean_parent[POLICY][instances].mean(axis=1)/mean_parent[BASELINE][instances].mean(axis=1)
    latency = {"ratio":float(mean_parent[POLICY].mean()/mean_parent[BASELINE].mean()),"ci95":np.quantile(delta,[.025,.975]).tolist()}
    target = comparisons["test"]
    result = {"freeze_sha256":freeze,"counts":counts,"attempts":attempts,"quality":comparisons,"diagnostic_quality":controls,
              "timing":summaries,"latency_ratio":latency,"actions":actions,
              "qualified":target["delta_pp"]>0 and target["ci95_pp"][0]>0 and latency["ci95"][1]<=1.03,
              "empty":sum(not row["text"].strip() for row in qa),"truncated":sum(row["truncated"] for row in qa),
              "qa_competition":sum(row["resource"]["resource_competed"] for row in qa)}
    formal = read(run/"analysis/report.json")
    equivalent(result,{key:formal[key] for key in result},"Independent actual latency, natural QA and exposed controls")
    return result|{"exact_fallback_replays":dict(fallbacks),"measured_front_end":frontend,
                   "diagnostic_controls_changed_detail":dict(changed_controls)}


def full_audit(run):
    status = read(run/"status.json")
    check(status["stage"]=="inference_complete","No QA audits before complete inference")
    stage = read(run/"stage.json")
    check(0<status["elapsed_post_load_s"]<=stage["seconds"],"Worker exceeded frozen post-load budget")
    data = audit_data(run,verify_source_bytes=True)
    freeze,frozen_files = verify_frozen_inputs(run)
    manifest = read(run/"data/manifest.json")
    items = {item["id"]:item for item in manifest["items"]}
    references,dev,rule_sha = exposed_references(run,items)
    labels = {"dev":dev,"test":read(run/"data/test_targets_private.json")["targets"]}
    rows,counts,attempts,pixels,diagnostics,gates,evidence = audit_ledger(run,manifest,items,stage,status,freeze)
    gate_checks = gpu_gates(run,gates,stage,rows,references)
    formal = analyze_natural(run,manifest,items,rows,counts,attempts,references,labels,diagnostics,freeze)
    n_active = sum(row["action"]==ACTIVE for row in rows.values())
    return data|{"freeze_sha256":freeze,"frozen_files_verified":frozen_files,"frozen_pre_export_strip_rule_sha256":rule_sha,
                 "qualified_request_payload_sha256":evidence,"verified_single_image_single_vision_encode_rows":len(rows),
                 "independently_rerun_pinned_cpu_ocr_images":len(pixels.detected),"exact_native_upper_raster_and_crop_pixel_checks":n_active,
                 "gates_verified":gate_checks,"results":formal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--source-bytes",action="store_true")
    parser.add_argument("--full",action="store_true")
    arguments = parser.parse_args()
    run = arguments.run_dir.resolve()
    outcome = full_audit(run) if arguments.full else audit_data(run,arguments.source_bytes)
    folder = run/"analysis"
    folder.mkdir(exist_ok=True)
    path = folder/("independent_audit.json" if arguments.full else "independent_data_audit.json")
    path.write_text(json.dumps(outcome,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(path,flush=True)


if __name__=="__main__":
    main()
