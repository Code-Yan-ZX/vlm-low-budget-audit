"""Independently verify the frozen 2,048-parent full-image axis confirmation."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sqlite3
import struct

import numpy as np
from PIL import Image

from scripts.rres_axis_sampling.audit import ARMS, EXPLICIT, GATES, HORIZONTAL, X, AxisPixels
from scripts.rres_context_strip.audit import raw_request
from scripts.rres_counterfactual_train.audit import (
    ASPECT_TOLERANCE, FIXED_CAP, NATURAL_CAP, check, digest, equivalent, expected_geometry,
    history_registry, near, original_image, read, request_order, verify_frozen_inputs,
)
from scripts.rres_repair.common import save
from scripts.rres_row_transport.audit import BASELINE, HIGH, IDENTITY_FIELDS, REPLAY_FIELDS, STOCK


SALT = "rres-axis-confirm-20261127"
N, N_TIMING, REPEATS = 2048, 64, 2
COUNTS = {"gate": 20, "qa": 4096, "timing": 256, "warmup": 2}
HISTORY = {"rres_counterfactual_train": 950, "rres_effect_distill": 950, "rres_row_transport": 768,
           "rres_context_strip": 768, "rres_axis_sampling": 768, "rres_conditional_decode": 128}


def rank(kind,value):
    return sha256(f"{SALT}/{kind}/{value}".encode()).digest()


def load_exposure(run,prep):
    parents,encoded,pixels,perceptual,older = history_registry(run)
    history = prep["exposure_history"]
    check(set(history["recent_rosters"])==set(HISTORY),"Confirmation omitted a recorded preceding source study")
    for original,checksum in history["earlier_exposure_index"].items():
        check(digest(Path(original))==checksum,"Initial known project exposure index has changed")
    for path,hint in history["earlier_rosters"].items():
        original = Path(path)
        check(digest(original)==hint["sha256"] and older[original.parents[2].name]==hint["parents"],
              f"Known former project roster no longer matches exclusion count: {path}")
    counterfactual = None
    for study,count in HISTORY.items():
        previous = run.parents[1]/study/"run_20261127"
        frozen = previous/"freeze.json"
        roster = previous/"data/manifest.json"
        status = read(previous/"status.json")
        witness = history["recent_rosters"][study]
        check(witness=={"manifest":str(roster),"manifest_sha256":digest(roster),"freeze":str(frozen),
                         "freeze_sha256":digest(frozen),"parents":count}
              and status["stage"]=="inference_complete", f"Earlier frozen experiment source receipt differs: {study}")
        pins = {w["path"]:w["sha256"] for w in read(frozen)["files"]}
        check(pins[str(roster)]==witness["manifest_sha256"], f"Referenced prior manifest was not frozen: {study}")
        rows = read(roster)["items"]
        actual = {}
        for item in rows:
            source = item["source_image_id"]
            dimensions = item["original_wh"]
            value = (item["source_image_sha256"],item["source_pixel_sha256"],item["source_dhash64"],dimensions)
            check(actual.setdefault(source,value)==value,f"Registered sibling changes source identity: {study}/{source}")
        check(len(actual)==count,f"Previous independently recorded parent count differs: {study}")
        if study=="rres_counterfactual_train":
            counterfactual=actual
        if study=="rres_conditional_decode":
            check(all(counterfactual[source]==row for source,row in actual.items()),
                  "Earlier token-probe 128 exposures do not match the original subset")
        for source,(file_hash,rgb_hash,dhash,wh) in actual.items():
            parents.add(source)
            encoded.add(file_hash)
            pixels.add(rgb_hash)
            perceptual.append((int(dhash,16),math.log(wh[0]/wh[1])))
    check((len(parents),len(encoded),len(pixels))==tuple(prep["before_selection"][key] for key in ("parents","encoded","rgb")),
          "Independent known exposure identity/RGB union disagrees with the preparation record")
    perceptual.sort(key=lambda row:row[1])
    return parents,encoded,pixels,perceptual,older


def raw_identity(payload):
    """Match the original file and both plain and white-composited RGB exposure keys."""
    with Image.open(BytesIO(payload)) as source:
        mode=source.mode
        wh=source.size
        plain=source.convert("RGB")
        visible=plain
        if mode=="RGBA":
            visible=Image.new("RGB",wh,"white")
            visible.paste(plain,mask=source.getchannel("A"))
    prefix=struct.pack(">II",*wh)
    pixel_keys={sha256(prefix+raster.tobytes()).hexdigest() for raster in (plain,visible)}
    luma=np.asarray(visible.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    dhash=int.from_bytes(np.packbits((luma[:,:-1]>luma[:,1:]).flatten()).tobytes(),"big")
    return sha256(payload).hexdigest(),pixel_keys,(dhash,math.log(wh[0]/wh[1])),mode,wh


def replay_raw_sources(items,order,locations,exposure,prep):
    import pyarrow.parquet as parquet

    parents,encoded,pixels,history=exposure
    test={item["source_image_id"]:item for item in items}
    sources={}
    for filename,index in locations.items():
        reader=parquet.ParquetFile(filename)
        start=0
        for group in range(reader.num_row_groups):
            stop=start+reader.metadata.row_group(group).num_rows
            requested=[position for position in index if start<=position<stop]
            if requested:
                images=reader.read_row_group(group,columns=["image"])["image"]
                for position in requested:
                    parent,qid,width,height=index[position]
                    payload=images[position-start].as_py()["bytes"]
                    if parent in test:
                        item=test[parent]
                        checksum=sha256(payload).hexdigest()
                        check(checksum==item["source_image_sha256"] and item["source_row"]==position
                              and item["source_parquet"]==filename and item["id"]==f"TextVQA_TRAIN_{qid}",
                              f"Held-out file bytes differ from its original Parquet photo: {filename}/{position}")
                        dhash=int(item["source_dhash64"],16)
                        identity=checksum,{item["source_pixel_sha256"]},(dhash,math.log(width/height)),"RGB",(width,height)
                    else:
                        identity=raw_identity(payload)
                    sources[parent]=(identity,(width,height))
            start=stop
    check(sources.keys()==set(order),"Salted raw parent prefix is incomplete")
    accepted=[]
    rejected=Counter()
    recent_near=set()
    encoded,pixels=set(encoded),set(pixels)
    aspects=[row[1] for row in history]
    for parent in order:
        (checksum,rgb,perceptual,mode,wh),expected=sources[parent]
        left=bisect_left(aspects,perceptual[1]-ASPECT_TOLERANCE)
        right=bisect_right(aspects,perceptual[1]+ASPECT_TOLERANCE)
        if checksum in encoded or rgb & pixels:
            rejected["encoded_or_rgb"]+=1
        elif (any(near(perceptual,row) for row in history[left:right])
              or any(near(perceptual,row) for row in recent_near)):
            rejected["dhash"]+=1
        elif mode!="RGB" or wh!=expected or min(wh)<56:
            rejected["invalid_source_frame"]+=1
        else:
            accepted.append(parent)
            encoded.add(checksum)
            pixels.update(rgb)
            recent_near.add(perceptual)
    check(accepted==list(test) and dict(rejected)==prep["excluded_fresh_candidates"],
          "Independent official raw-photo replay did not produce the same selected and excluded image roster")
    end={"parents":len(parents)+len(accepted),"encoded":len(encoded),"rgb":len(pixels),
         "dhash_aspect":len(set(history)|recent_near)}
    check(end==prep["after_selection"],"Independently accepted test roster does not reproduce the final exposure witness")
    return dict(rejected)


def official_test(items,targets,paths,exposure,prep,full_bytes):
    import pyarrow.parquet as parquet

    parents=exposure[0]
    locations = defaultdict(dict)
    for item in items:
        locations[item["source_parquet"]][item["source_row"]]=item
    check(len(paths)==20 and locations.keys()<=paths.keys(), "Test labels use an unregistered official TRAIN shard")
    catalog=defaultdict(list)
    official_locations={}
    seen,questions=set(),0
    for filename,pin in paths.items():
        if full_bytes:
            check(digest(Path(filename))==pin,f"Official frozen source shard underwent a byte change: {filename}")
        reader=parquet.ParquetFile(filename)
        columns=reader.read(columns=["image_id","question_id","question","answers","image_width","image_height","set_name"])
        for position,(parent,qid,width,height) in enumerate(zip(
                *(columns[name].to_pylist() for name in ("image_id","question_id","image_width","image_height")),strict=True)):
            catalog[parent].append(qid)
            if full_bytes:
                official_locations[qid]=(filename,position,width,height)
        questions+=len(columns)
        site=locations[filename]
        selected=sorted(site)
        for position,row in zip(selected,columns.take(selected).to_pylist(),strict=True):
            item=site[position]
            uid=item["id"]
            check(row["set_name"]=="train" and row["image_id"]==item["source_image_id"]
                  and row["question"]==item["question"] and uid==f"TextVQA_TRAIN_{row['question_id']}"
                  and [row["image_width"],row["image_height"]]==item["source_wh"]
                  and len(row["answers"])==10 and targets[uid]=={"answers":row["answers"]},
                  f"Fresh natural source question or all ten actual annotation votes diverge: {uid}")
            seen.add(uid)
    check(questions==34602 and len(catalog)==21953 and seen==targets.keys(),"Official TRAIN or independent original label count changed")
    all_eligible=sorted(set(catalog)-parents,key=lambda parent:rank("test_parent",parent))
    check(len(all_eligible)==prep["fresh_parent_ids_before_encoded_checks"],"Count of source-only eligible parents differs")
    prefix_end=all_eligible.index(items[-1]["source_image_id"])+1
    check(prefix_end==N+sum(prep["excluded_fresh_candidates"].values()), "Seeded source parent prefix length differs from documented exclusions")
    for item in items:
        parent=item["source_image_id"]
        choice=min(catalog[parent],key=lambda qid:rank("question",f"{parent}/{qid}"))
        check(item["id"]==f"TextVQA_TRAIN_{choice}",f"An outcome-independent seeded question was replaced: {parent}")
    if full_bytes:
        raw_locations=defaultdict(dict)
        for parent in all_eligible[:prefix_end]:
            qid=min(catalog[parent],key=lambda question:rank("question",f"{parent}/{question}"))
            filename,position,width,height=official_locations[qid]
            raw_locations[filename][position]=(parent,qid,width,height)
        return replay_raw_sources(items,all_eligible[:prefix_end],raw_locations,exposure,prep)
    return None


def audit_data(run,full_bytes):
    root=run/"data"
    manifest=read(root/"manifest.json")
    items=manifest["items"]
    prep=read(root/"preparation_audit.json")
    targets=read(root/"test_targets_private.json")["targets"]
    check(manifest["counts"]==prep["selected_counts"]=={"test":N} and len(items)==N and prep["selection_salt"]==SALT
          and len({item["parent"] for item in items})==N and targets.keys()=={item["id"] for item in items}
          and len(targets)==N and items==sorted(items,key=lambda item:rank("test_parent",item["source_image_id"])),
          "Data size, image uniqueness, split labels or seeded parent order differs")
    from scripts.rres_auto_roi import locator

    axis=AxisPixels(run)
    pins=prep["train_shards_pin"]
    check(len(pins)==1 and all(digest(Path(name))==value for name,value in pins.items()),
          "Official local TRAIN pin digest changed")
    prereg=read(Path(next(iter(pins))))["source_shards"]
    check(prep["official_train_shards_sha256"]=={row["path"]:row["sha256"] for row in prereg},
          "Actual registered shard hashes differ from the previous pinned official inventory")
    snapshot=run/"snapshot/Qwen_vl/scripts"
    production=snapshot/"rres_axis_sampling"
    screenshot=run.parents[1]/"rres_axis_sampling/run_20261127"
    source=screenshot/"snapshot/Qwen_vl/scripts/rres_axis_sampling"
    versions={name:digest(production/name) for name in ("axis.py","worker.py")}
    check(versions=={name:digest(source/name) for name in versions}
          and versions["axis.py"]==next(iter(prep["axis_source_sha256"].values()))
          and digest(production.parent/"rres_auto_roi/locator.py")==digest(Path(locator.__file__)),
          "Confirmation source choice/axis implementation differs from its frozen screen")
    parents,encoded,pixels,history,older=load_exposure(run,prep)
    aspects=[row[1] for row in history]
    files,rgbs,dhashes=set(),set(),[]
    actions={}
    for item in items:
        uid=item["id"]
        source_id=item["source_image_id"]
        file_hash=item["source_image_sha256"]
        _,rgb,physical=original_image(item)
        check(source_id not in parents and file_hash not in encoded and file_hash not in files
              and rgb not in pixels and rgb not in rgbs,
              f"Fresh test image exactly duplicates a registered parent, raw file or decodable source: {uid}")
        left=bisect_left(aspects,physical[1]-ASPECT_TOLERANCE)
        right=bisect_right(aspects,physical[1]+ASPECT_TOLERANCE)
        check(not any(near(physical,other) for other in history[left:right]),f"Known perceptual exposure in held-out panel: {uid}")
        dhashes.append(physical)
        files.add(file_hash)
        rgbs.add(rgb)
        check(item["dataset"]=="TextVQA_TRAIN" and item["parent"]==f"TextVQA:image:{source_id}"
              and item["role"]=="test" and item["variant"]=="base" and item["native_kind"]=="stock"
              and item["image_path"]==item["source_image_path"] and item["image_sha256"]==file_hash
              and item["source_wh"]==item["original_wh"] and item["geometry"]==expected_geometry(item["source_wh"])
              and item["prompt"]==item["question"]+"\nAnswer the question using a single word or phrase.",
              f"Source, prompt or physical R-res and +18% rounding differs from the frozen reference: {uid}")
        actions[uid]=axis.policy(item)[0]
    newer=sorted(dhashes,key=lambda row:row[1])
    for index,physical in enumerate(newer):
        right=bisect_right(newer,physical[1]+ASPECT_TOLERANCE,key=lambda row:row[1])
        check(not any(near(physical,other) for other in newer[index+1:right]),"Fresh panel repeats a near-duplicate parent")
    exclusions=official_test(items,targets,prep["official_train_shards_sha256"],(parents,encoded,pixels,history),prep,full_bytes)
    ordered=[item["id"] for item in sorted(items,key=lambda item:rank("gate",item["parent"]))]
    gates=[next(uid for uid in ordered if actions[uid]==act) for act in (X,HIGH,STOCK)]
    gates.append(next(uid for uid in ordered if uid not in gates))
    timing=[item["id"] for item in sorted(items,key=lambda item:rank("timing",item["parent"])) if item["id"] not in gates][:N_TIMING]
    gate_labels={uid:HORIZONTAL if actions[uid]==X else actions[uid] for uid in gates}
    renamed=[HORIZONTAL if action==X else action for action in actions.values()]
    check(gates==manifest["gates"] and timing==manifest["timing"] and prep["gate_actions"]==gate_labels
          and dict(Counter(renamed))==prep["test_action_counts"]
          and dict(Counter(HORIZONTAL if actions[uid]==X else actions[uid] for uid in timing))==prep["timing_action_counts"],
          "Source-only action coverage, gate selection or independent timing roster differs")
    return {"status":"verified","manifest_sha256":digest(root/"manifest.json"),"full_panel_parent_count":N,
            "earlier_exposed_parent_rosters":older,"recent_exposed_parent_rosters":HISTORY,
            "known_exact_and_perceptual_overlap":0,"registered_action_by_id":actions,
            "test_actions":dict(Counter(actions.values())),"gates":gates,"timing_parents":len(timing),
            "audited_pinned_shard_and_photo_bytes":full_bytes,"raw_ranked_prefix_exclusions":exclusions,
            "reused_frozen_axis_hashes":versions}


def request_ordering(manifest):
    gate_ids=manifest["gates"]
    timing_ids=manifest["timing"]
    test=[row["id"] for row in manifest["items"]]
    return {
        "gate":[("gate",uid,arm,0,FIXED_CAP) for uid in gate_ids for arm in GATES],
        "warmup":[("warmup",timing_ids[0],arm,0,FIXED_CAP) for arm in ARMS],
        "timing":[("timing",uid,arm,repeat,FIXED_CAP) for repeat in range(REPEATS)
                  for uid in request_order(timing_ids,f"axis-confirm/timing/{repeat}")
                  for arm in request_order(ARMS,f"axis-confirm/timing/{repeat}/{uid}")],
        "qa":[("qa",uid,arm,0,NATURAL_CAP) for uid in request_order(test,"axis-confirm/qa/0")
              for arm in request_order(ARMS,f"axis-confirm/qa/0/{uid}")],
    }


def timing_resource_witness(run,windows):
    """Check each timed attempt against the original sampled GPU resource trace."""
    telemetry=run/"resource.jsonl"
    owner=read(run/"status.json")["pid"]
    with telemetry.open(encoding="utf-8") as stream:
        samples=sorted((json.loads(line) for line in stream),key=lambda row:row["unix"])
    ticks=[row["unix"] for row in samples]
    interval_counts=[]
    for start,finish,row in windows:
        selected=samples[bisect_left(ticks,start):bisect_right(ticks,finish)]
        observed=[sample for sample in selected if "compute" in sample]
        interval_counts.append(len(observed))
        receipt=row["resource"]
        check(bool(observed) and row["elapsed_seconds"]<=finish-start
              and all({process["pid"] for process in sample["compute"]}=={owner} for sample in observed)
              and receipt["sampling_only"] is True and receipt["resource_sample_count"]>=2
              and receipt["external_compute_observations"]==[],
              f"Measured latency did not replay on a qualified sampled A40 interval: {row['id']}/{row['arm']}")
    check(len(interval_counts)==COUNTS["timing"],"Resource trace does not cover all timed physical requests")
    return {"mode":"sampled NVML, not continuous tracing","resource_trace_sha256":digest(telemetry),
            "timing_intervals_verified":len(interval_counts),"minimum_in_window_samples":min(interval_counts)}


def audit_ledger(run,manifest,freeze,reference,geometry_actions):
    px=AxisPixels(run)
    metadata=read(run/"cpu_preflight.json")
    gates=manifest["gates"]
    check(metadata["source_sha256"]=={name:digest(run/"snapshot/Qwen_vl/scripts/rres_axis_sampling"/name)
                                      for name in ("worker.py","axis.py")}
          and metadata["reference_freeze_sha256"]==reference
          and metadata["gate_actions"]=={uid:geometry_actions[uid] for uid in gates}
          and metadata["test_actions"]==dict(Counter(geometry_actions.values()))
          and metadata["timing_actions"]==dict(Counter(geometry_actions[uid] for uid in manifest["timing"]))
          and metadata["planned_requests"]==COUNTS,"CPU source and fixture receipt disagrees with geometry decode")
    expected=request_ordering(manifest)
    ordered=defaultdict(list)
    items={item["id"]:item for item in manifest["items"]}
    requests,bodies={},{}
    attempts=Counter()
    timing_windows=[]
    path=(run/"requests.sqlite").as_uri()+"?mode=ro"
    with closing(sqlite3.connect(path,uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"Terminal SQLite ledger corrupted")
        fields={key:json.loads(value) for key,value in db.execute("SELECT key,value FROM metadata")}
        check(fields["freeze_sha256"]==freeze and fields["method_reference_sha256"]==reference
              and math.isfinite(fields["deadline_unix"]), "Raw Qwen runtime ledger belongs to a different frozen one-axis test")
        for rid,kind,uid,arm,repeat,cap,payload,dataset,parent in db.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json,dataset,parent FROM records ORDER BY record_id"):
            key=(kind,uid,arm,repeat,cap)
            item=items[uid]
            check(key not in requests and (dataset,parent)==(item["dataset"],item["parent"]),f"Duplicate or detached terminal record: {key}")
            row=json.loads(payload)
            raw_request(key,item,row,px)
            if arm==HORIZONTAL:
                check(row["action"]==geometry_actions[uid],f"Physically selected route changed from independent preflight: {uid}")
            requests[key]=row|{"record_id":rid}
            bodies[key]=payload
            ordered[kind].append(key)
        check(ordered==expected,"Actual per-family order, fixed generation lengths or completed arms differ from seed")
        allowed=set()
        for kind,uid,arm,rep,cap,state,body,start,finish in db.execute(
                "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"):
            key=(kind,uid,arm,rep,cap)
            check(key in requests and finish is not None and 0<start<=finish and state not in {"started","returned_unvalidated"},
                  f"Unknown or unfinished record in terminal attempt ledger: {key}")
            attempts[state]+=1
            if state=="qualified":
                check(key not in allowed and body==bodies[key],f"Attempt success not identical to promoted Qwen output: {key}")
                allowed.add(key)
                if kind=="timing":
                    timing_windows.append((start,finish,requests[key]))
        check(allowed==requests.keys(),"A qualified result has no original physical attempt receipt")
    check(dict(Counter(key[0] for key in requests))==COUNTS,"Actual once-encode record counts fail expected confirmation panels")
    witness=sha256()
    for key in sorted(bodies):
        witness.update((bodies[key]+"\n").encode())
    return requests,dict(attempts),witness.hexdigest(),timing_resource_witness(run,timing_windows)


def gates_match(run,gates,actions,records):
    evidence=read(run/"gpu_gates.json")
    check(evidence.keys()==set(gates),"Actual identity-gate roster differs from the frozen active and fallback selection")
    for uid in gates:
        controls={arm:records["gate",uid,arm,0,FIXED_CAP] for arm in GATES}
        candidate,strong=controls[HORIZONTAL],controls[BASELINE]
        checks={"frozen_action":candidate["action"]==actions[uid],
                "baseline_matches_exact_stock_arm":all(strong[name]==controls[strong["action"]][name] for name in IDENTITY_FIELDS),
                "candidate_matches_explicit_raster":all(candidate[name]==controls[EXPLICIT][name] for name in IDENTITY_FIELDS),
                "one_vision_encode_and_one_image_slot":all(row["vision_calls"]==row["image_slots"]==1 for row in controls.values())}
        if candidate["action"]==X:
            planned=candidate["view"]["plan"]["horizontal"]
            checks["whole_image_horizontal_grid"]=(candidate["image_wh"]==planned["wh"]
                and candidate["image_wh"][1]==controls[STOCK]["image_wh"][1] and candidate["image_wh"][0]>controls[HIGH]["image_wh"][0])
            checks["matched_actual_token_budget"]=100*abs(candidate["actual_keep_tokens"]-controls[HIGH]["actual_keep_tokens"])<=3*controls[HIGH]["actual_keep_tokens"]
        else:
            checks["candidate_fallback_exact"]=all(candidate[name]==strong[name] for name in IDENTITY_FIELDS)
        check(evidence[uid]=={"selected_action":candidate["action"],"checks":checks} and all(checks.values()),
              f"Single-image/encoder, native prefill positions/cache or exact RGB replay failed: {uid}")
    return {"verified":True,"ids":gates,"actions":{uid:actions[uid] for uid in gates}}


def bootstrap(count):
    rng=np.random.default_rng(20261127)
    for _ in range(40):
        yield rng.integers(0,count,size=(500,count))


def paired_scores(candidate,control):
    x,y=np.asarray(candidate),np.asarray(control)
    differences=x-y
    means=np.concatenate([100*differences[index].mean(axis=1) for index in bootstrap(len(x))])
    return {"n":len(x),"left_pct":100*float(x.mean()),"right_pct":100*float(y.mean()),"delta_pp":100*float(differences.mean()),
            "ci95_pp":np.quantile(means,[.025,.975]).tolist(),"gain":int(np.count_nonzero(differences>1e-9)),
            "loss":int(np.count_nonzero(differences<-1e-9)),"ties":int(np.count_nonzero(np.abs(differences)<=1e-9))}


def scores_and_latency(run,manifest,actions,records,attempts,freeze,reference):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normal=OfficialMetrics().namespace["process_answer"]
    labels=read(run/"data/test_targets_private.json")["targets"]
    normalized={uid:[normal(label) for label in value["answers"]] for uid,value in labels.items()}
    published=read(run/"analysis/scores.json")
    scored={(row["id"],row["arm"]):row for row in published}
    check(len(scored)==len(published)==COUNTS["qa"],"Formal scores duplicate or omit a paired fresh request")
    test=[item["id"] for item in manifest["items"]]
    actual={arm:[] for arm in ARMS}
    pairs={arm:[] for arm in ARMS}
    active_ids=[index for index,uid in enumerate(test) if actions[uid]==X]
    fallback_counts=Counter()
    for uid in test:
        for arm in ARMS:
            row=records["qa",uid,arm,0,NATURAL_CAP]
            gold=normalized[uid]
            output=normal(row["text"])
            matching=sum(vote==output for vote in gold)
            score=sum(min(1,(matching-(vote==output))/3) for vote in gold)/10
            actual[arm].append(score)
            pairs[arm].append(row)
            equivalent({"id":uid,"parent":row["parent"],"arm":arm,"score":score,
                        "text":row["text"],"action":row["action"],"record_id":row["record_id"]},
                       scored[uid,arm],f"Independent ten-vote leave-one-out consensus {uid}/{arm}")
        if actions[uid]!=X:
            a,b=(records["qa",uid,arm,0,NATURAL_CAP] for arm in ARMS)
            check(all(a[name]==b[name] for name in (*REPLAY_FIELDS,"rgb_sha256")),
                  f"Non-axis fallback changed actual input or output tokens {uid}")
            fallback_counts["qa"]+=1
    raw_timing={}
    timing={}
    measured_front={}
    for arm in ARMS:
        by_parent=[[records["timing",uid,arm,rep,FIXED_CAP] for rep in range(REPEATS)] for uid in manifest["timing"]]
        records_flat=[row for group in by_parent for row in group]
        raw_timing[arm]=np.array([[row["elapsed_ms"] for row in group] for group in by_parent]).mean(axis=1)
        wall=np.array([row["elapsed_ms"] for row in records_flat])
        timing[arm]={"n":len(wall),"mean_ms":float(wall.mean()),"median_ms":float(np.median(wall)),
                     "p95_ms":float(np.quantile(wall,.95)),
                     "first_mean_ms":float(1000*np.mean([row["first_token_seconds"] for row in records_flat])),
                     "mean_visual_tokens":float(np.mean([row["actual_keep_tokens"] for row in records_flat]))}
        measured_front[arm]=float(np.mean([row["view"]["selection_ms"] for row in records_flat]))
    for uid in manifest["timing"]:
        for repeat in range(REPEATS):
            if actions[uid]!=X:
                a,b=(records["timing",uid,arm,repeat,FIXED_CAP] for arm in ARMS)
                check(all(a[name]==b[name] for name in (*REPLAY_FIELDS,"rgb_sha256")),
                      f"Fallback fixed 16-token requests diverge {uid}/{repeat}")
                fallback_counts["timing"]+=1
    point=float(raw_timing[HORIZONTAL].mean()/raw_timing[BASELINE].mean())
    ratio=np.concatenate([raw_timing[HORIZONTAL][draw].mean(1)/raw_timing[BASELINE][draw].mean(1) for draw in bootstrap(N_TIMING)])
    runtime={"ratio":point,"ci95":np.quantile(ratio,[.025,.975]).tolist()}
    accuracy=paired_scores(actual[HORIZONTAL],actual[BASELINE])
    activated=paired_scores(np.asarray(actual[HORIZONTAL])[active_ids],np.asarray(actual[BASELINE])[active_ids]) if active_ids else None
    pass_accuracy=accuracy["delta_pp"]>0 and accuracy["ci95_pp"][0]>0
    pass_latency=runtime["ci95"][1]<=1.03
    all_rows=[row for arm in ARMS for row in pairs[arm]]
    independently_computed={"freeze_sha256":freeze,"reference_freeze_sha256":reference,"counts":COUNTS,"attempts":attempts,
        "quality":accuracy,"active_quality":activated,"timing":timing,"latency_ratio":runtime,
        "actions":dict(Counter(actions.values())),"timing_actions":dict(Counter(actions[uid] for uid in manifest["timing"])),
        "gates":{"quality":pass_accuracy,"latency":pass_latency},"qualified":pass_accuracy and pass_latency,
        "empty":sum(not row["text"].strip() for row in all_rows),"truncated":sum(row["truncated"] for row in all_rows),
        "qa_competition":sum(row["resource"]["resource_competed"] for row in all_rows)}
    stated=read(run/"analysis/report.json")
    equivalent(independently_computed,{key:stated[key] for key in independently_computed},"Official exposed-free QA and observed actual latency")
    return independently_computed|{"same_input_and_output_fallbacks":dict(fallback_counts),
                                    "mean_measured_frontend_ms":measured_front}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--data-only",action="store_true")
    options=parser.parse_args()
    run=options.run_dir.resolve()
    freeze,files=verify_frozen_inputs(run)
    manifest_freeze=read(run/"freeze.json")
    weight_stats=sum(bool(row.get("verified_weight_stat")) for row in manifest_freeze["files"])
    predecessor=run.parents[1]/"rres_axis_sampling/run_20261127/freeze.json"
    reference=digest(predecessor)
    check(manifest_freeze["reference_freeze_sha256"]==reference,"Registered axis rule differs from prior freeze")
    if not options.data_only:
        status=read(run/"status.json")
        stage=read(run/"stage.json")
        check(status["stage"]=="inference_complete" and status["counts"]==stage["expected_counts"]==COUNTS
              and 0<status["elapsed_post_load_s"]<=stage["seconds"],"Wait for bounded terminal QA and timing")
    data=audit_data(run,not options.data_only)
    actions=data.pop("registered_action_by_id")
    result={"status":"verified","frozen_files_verified":files,"model_prehashed_weight_stat_pins_verified":weight_stats,
            "frozen_files_byte_hashed":files-weight_stats,"freeze_sha256":freeze,"reference_freeze_sha256":reference,
            "audit_source_sha256":digest(Path(__file__)),"data":data}
    if options.data_only:
        name="independent_data_replay.json"
    else:
        name="independent_audit.json"
        manifest=read(run/"data/manifest.json")
        rows,attempts,evidence,telemetry=audit_ledger(run,manifest,freeze,reference,actions)
        result.update(gates=gates_match(run,manifest["gates"],actions,rows),raw_qualified_records_sha256=evidence,
                      exact_direct_original_rgb_and_single_vision_encode_requests=len(rows),
                      fixed_length_timing_resource_witness=telemetry,
                      results=scores_and_latency(run,manifest,actions,rows,attempts,freeze,reference))
    output=run/"analysis"/name
    save(output,result)
    print(output,flush=True)


if __name__=="__main__":
    main()
