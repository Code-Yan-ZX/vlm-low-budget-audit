"""Independently reconstruct axis geometry, inputs, IQA and request cost."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
from statistics import median

import numpy as np
from PIL import Image

from scripts.rres_context_strip.audit import raw_request
from scripts.rres_counterfactual_train.audit import (
    FIXED_CAP, NATURAL_CAP, bootstrap_matches, check, digest, equivalent, expected_geometry,
    qa_comparison, read, request_order, verify_frozen_inputs,
)
from scripts.rres_row_transport.audit import (
    BASELINE, HIGH, IDENTITY_FIELDS, REPLAY_FIELDS, STOCK, execution_gates,
    image_sha, official_test, source_rgb,
)


HORIZONTAL, VERTICAL, EXPLICIT = "axis_horizontal", "axis_vertical", "axis_explicit"
X, Y = "axis_x", "axis_y"
ARMS = (BASELINE,HORIZONTAL)
GATES = (STOCK,HIGH,*ARMS,EXPLICIT)
SALT = "rres-axis-sampling-20261127"


def rank(group, value):
    return sha256(f"{SALT}/{group}/{value}".encode()).digest()


def nearest(n, d):
    q,r = divmod(n,d)
    return q+int(2*r>d or (2*r==d and q % 2))


def image_geometry(w, h):
    return dict(wh=[28*w,28*h],grid=[1,2*h,2*w],tokens=w*h,pixels=784*w*h)


def axis_plan(original, registered):
    native,high = (registered[arm] for arm in (STOCK,HIGH))
    x,y = native["grid"][2]//2,native["grid"][1]//2
    hx,hy = high["grid"][2]//2,high["grid"][1]//2
    cap = high["tokens"]
    x_wide,y_tall = nearest(cap,y),nearest(cap,x)
    if x_wide<=hx or y_tall<=hy or x>hx or y>hy:
        return None,"no_separate_axis_gain"
    h_geo,v_geo = image_geometry(x_wide,y),image_geometry(x,y_tall)
    related = [h_geo["tokens"],v_geo["tokens"],cap]
    diff = max(related)-min(related)
    if 100*diff>3*cap:
        return None,"no_near_matched_token_grid"
    w,h = original
    gain_x,base_x = min(w,28*x_wide),min(w,28*hx)
    gain_y,base_y = min(h,28*y_tall),min(h,28*hy)
    if 100*gain_x<105*base_x or 100*gain_y<105*base_y:
        return None,"insufficient_original_pixel_headroom"
    return {"horizontal":h_geo,"vertical":v_geo,"uniform118_tokens":cap,"source_wh":list(original),
            "max_token_gap_ratio":diff/cap,"horizontal_nominal_x_gain":x_wide/hx-1,"horizontal_nominal_y_change":y/hy-1,
            "vertical_nominal_y_gain":y_tall/hy-1,"vertical_nominal_x_change":x/hx-1,
            "horizontal_source_capped_x_gain":gain_x/base_x-1,"vertical_source_capped_y_gain":gain_y/base_y-1}, "matched_whole_image_axes"


class AxisPixels:
    def __init__(self,run):
        from scripts.rres_auto_roi import locator

        check(digest(Path(locator.__file__))==digest(run/"snapshot/Qwen_vl/scripts/rres_auto_roi/locator.py"),
              "Question trigger used by audit differs from frozen runtime")
        self.question_hints = locator.question_hints
        self.active = {}

    def policy(self,item):
        readout = self.question_hints(item["question"])["text_readout"]
        if not readout:
            return STOCK,readout,None,"question_rule_native"
        plan,reason = axis_plan(item["source_wh"],item["geometry"])
        return (X if plan else HIGH),readout,plan,reason

    def source_summary(self,manifest,role):
        items = [item for item in manifest["items"] if item["role"]==role]
        proposed = {item["id"]:self.policy(item) for item in items}
        active = {uid:entry[2] for uid,entry in proposed.items() if entry[2] is not None}
        gate = next((uid for uid in manifest["gates"] if uid in active),None)
        if gate is None and active:
            gate = request_order(active,"axis-sampling/active-gate")[0]
        medians = {key:median(plan[key] for plan in active.values()) for key in (
            "max_token_gap_ratio","horizontal_nominal_x_gain","horizontal_nominal_y_change","vertical_nominal_y_gain",
            "vertical_nominal_x_change","horizontal_source_capped_x_gain","vertical_source_capped_y_gain")} if active else {}
        return {f"{role}_count":len(items),"actions":dict(Counter(entry[0] for entry in proposed.values())),
                "active_gate":gate,"active_ids":request_order(active,"axis-sampling/source-audit"),
                "reasons":dict(Counter(entry[3] for entry in proposed.values())),"medians_active":medians}

    def replay(self,item,arm,row):
        uid = item["id"]
        proposed,readout,plan,reason = self.policy(item)
        triggered = readout if arm in (BASELINE,HORIZONTAL,VERTICAL) else None
        check(row["text_readout"] is triggered,f"Question routing trigger changed: {uid}/{arm}")
        if arm in (STOCK,HIGH):
            action,plan = arm,None
        elif arm==BASELINE:
            action,plan = (HIGH if readout else STOCK),None
        elif arm==EXPLICIT:
            action,saved = self.active[uid]
            check(plan==saved,"Explicit axis replay does not use the parent policy plan")
            reason = "explicit_geometry"
        elif arm==VERTICAL:
            check(proposed==X and plan is not None,f"No qualifying paired horizontal geometry for {uid}")
            action = Y
        else:
            check(arm==HORIZONTAL,f"Unexpected axis arm: {arm}")
            action = proposed
            check(self.active.setdefault(uid,(action,plan))==(action,plan),f"Repeated source-only native geometry changed: {uid}")
        view = row["view"]
        check(row["action"]==action and view.get("detector_calls",0)==0,f"Wrong route or non-geometric detector: {uid}/{arm}")
        if arm not in (STOCK,HIGH,BASELINE):
            check(view["reason"]==reason,f"Axis rejection or explicit geometry reason differs: {uid}/{arm}")
        if action in (X,Y):
            axis = "horizontal" if action==X else "vertical"
            equivalent(plan,view["plan"],f"Independent full-image {axis} grid {uid}")
            check(view["axis"]==axis and math.isfinite(view["resample_ms"]) and view["resample_ms"]>0,
                  f"Packed view did not take the registered real raster action: {uid}/{arm}")
            geo = plan[axis]
        else:
            check("plan" not in view,f"Exact stock fallback retained axis geometry: {uid}/{arm}")
            geo = item["geometry"][action]
        wh = (14*geo["grid"][2],14*geo["grid"][1])
        original = source_rgb(item["source_image_path"])
        delivered = original.resize(wh,Image.Resampling.BICUBIC)
        check(image_sha(delivered)==row["rgb_sha256"],
              f"Physical raster is not direct bicubic of the complete source: {uid}/{arm}")
        front = view["selection_ms"]
        check(math.isfinite(front) and 0<=front<=row["elapsed_ms"]
              and (arm in ARMS or front==0) and (arm!=HORIZONTAL or action!=X or front>=view["resample_ms"]),
              f"Actual charged wait or direct resize omitted from elapsed: {uid}/{arm}")
        return geo


def provenance(run,manifest,items,full_bytes):
    data = run/"data"
    source = run.parents[1]/"rres_context_strip/run_20261127"
    witness = read(run/"analysis/initial_independent_data_audit.json")
    manifest_sha = digest(data/"manifest.json")
    check(witness["status"]=="verified" and witness["manifest_sha256"]==manifest_sha
          and witness["fresh_recent_and_historical_overlap"]==0 and witness["original_official_parquet_annotations_verified"]==768,
          "Final report requires passed independent identity/raster roster proof")
    prep = read(data/"preparation_audit.json")
    check(all(digest(Path(name))==value for name,value in prep["source_files_sha256"].items()),
          "A historical raw parent roster or status witness changed")
    previous = read(source/"data/manifest.json")
    check(len(previous["items"])==768 and read(source/"status.json")["stage"]=="inference_complete",
          "Exposed parent roster does not belong to the completed source experiment")
    old_dev = sorted((item for item in previous["items"] if item["role"]=="test"),
                     key=lambda item:rank("development",item["parent"]))[:256]
    old_ids = {item["id"] for item in old_dev}
    dev = [item for item in manifest["items"] if item["role"]=="dev"]
    test = [item for item in manifest["items"] if item["role"]=="test"]
    check(dev==[item|{"role":"dev"} for item in old_dev] and len(test)==512
          and len({item["parent"] for item in manifest["items"]})==768
          and all(item["geometry"]==expected_geometry(item["source_wh"]) for item in manifest["items"]),
          "Natural evaluation families, previous sample priority, or native integer inputs changed")
    refs = read(data/"dev_references.json")
    prior_labels,prior_scores,prior_db = (source/"data/test_targets_private.json",source/"analysis/scores.json",
                                         source/"requests.sqlite")
    declared = refs["provenance"]
    frozen_axis = run/"snapshot/Qwen_vl/scripts/rres_axis_sampling/axis.py"
    check(all(declared[str(path)]==digest(path) for path in (data/"manifest.json",prior_labels,prior_scores,prior_db))
          and [value for name,value in declared.items() if Path(name).name=="axis.py"]==[digest(frozen_axis)],
          "Old baseline scores or raw references were released for a different frozen axis rule")
    old_l = read(prior_labels)["targets"]
    labels = {role:read(data/f"{role}_targets_private.json")["targets"] for role in ("dev","test")}
    check(refs["items"].keys()==old_ids and labels["dev"]=={uid:old_l[uid] for uid in old_ids}
          and labels["test"].keys()=={item["id"] for item in test}, "Original dev/test votes or parent separation changed")
    official_test(test,labels["test"],prep["official_train_shards_sha256"],full_bytes)
    side = {row["id"]:row for row in read(prior_scores) if row["arm"]==BASELINE and row["id"] in old_ids}
    seen = set()
    with closing(sqlite3.connect(prior_db.as_uri()+"?mode=ro&immutable=1",uri=True)) as connection:
        for uid,rid,body in connection.execute(
            "SELECT id,record_id,payload_json FROM records WHERE kind='qa' AND arm=?",(BASELINE,)):
            if uid not in old_ids:
                continue
            old = json.loads(body)
            exported = refs["items"][uid][BASELINE]
            check(exported=={key:old[key] for key in exported.keys()-{"record_id","score"}}|
                  {"record_id":rid,"score":side[uid]["score"]} and side[uid]["record_id"]==rid
                  and old["text"]==side[uid]["text"] and old["image_path"]==items[uid]["image_path"]
                  and old["prompt"]==items[uid]["prompt"] and old["vision_calls"]==old["image_slots"]==1,
                  f"Exposed post-rule QA comparison did not replay actual unaffected baseline: {uid}")
            seen.add(uid)
    check(seen==old_ids,"No independently verified prior original baseline for some exact dev questions")
    return refs["items"],labels,{"manifest_sha256":manifest_sha,"initial_independent_data_sha256":
                                digest(run/"analysis/initial_independent_data_audit.json"),
                                "official_parquet_and_photo_bytes_verified":full_bytes,
                                "exact_prior_baseline_raw_shapes":len(seen),"pre_export_axis_rule_sha256":digest(frozen_axis)}


def requests(run,manifest,stage,items,freeze):
    px=AxisPixels(run)
    raw=(run/"requests.sqlite").as_uri()+"?mode=ro"
    preflight=read(run/"cpu_preflight.json")
    dev=px.source_summary(manifest,"dev")
    test=px.source_summary(manifest,"test")
    equivalent(dev,preflight["source_qualification"],"independent source-only plan replay preflight")
    gates=execution_gates(manifest,stage,items,px.question_hints)
    check(gates==preflight["gate_roster"] and stage["active_gate"]==dev["active_gate"], "Label-free interface gate roster changed")
    timing=manifest["timing"]
    old=[uid for uid,item in items.items() if item["role"]=="dev"]
    fresh=[uid for uid,item in items.items() if item["role"]=="test"]
    controls=request_order(old,"axis-sampling/diagnostic")[:stage["diagnostic_cap"]]
    activated=[uid for uid in controls if px.policy(items[uid])[0]==X]
    expected={"gate":[("gate",uid,arm,0,FIXED_CAP) for uid in gates for arm in GATES],
              "historical_replay":[("historical_replay",uid,BASELINE,0,NATURAL_CAP) for uid in gates],
              "dev_qa":[("dev_qa",uid,HORIZONTAL,0,NATURAL_CAP) for uid in request_order(old,"axis-sampling/dev")],
              "warmup":[("warmup",timing[0],arm,0,FIXED_CAP) for arm in ARMS],
              "timing":[("timing",uid,arm,rep,FIXED_CAP) for rep in range(stage["timing_repeats"])
                        for uid in request_order(timing,f"axis-sampling/timing/{rep}")
                        for arm in request_order(ARMS,f"axis-sampling/timing/{rep}/{uid}")],
              "qa":[("qa",uid,arm,0,NATURAL_CAP) for uid in request_order(fresh,"axis-sampling/test")
                    for arm in request_order(ARMS,f"axis-sampling/test/{uid}")]}
    if activated:
        expected["diagnostic_qa"]=[("diagnostic_qa",uid,VERTICAL,0,NATURAL_CAP) for uid in activated]
    check(read(run/"diagnostic_roster.json")=={"frozen_candidates":controls,"active_ids":activated,"controls":[VERTICAL]},
          "Vertical condition selected on something other than the specific planned geometry")
    requests,blobs={},{}
    ordered=defaultdict(list)
    attempts=Counter()
    with closing(sqlite3.connect(raw,uri=True)) as db:
        check(db.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"Invalid SQLite raw ledger")
        metadata={key:json.loads(value) for key,value in db.execute("SELECT key,value FROM metadata")}
        check(metadata["freeze_sha256"]==freeze and math.isfinite(metadata["deadline_unix"]),"Raw ledger belongs to a different freeze")
        for rid,kind,uid,arm,rep,cap,payload,dataset,parent in db.execute(
            "SELECT record_id,kind,id,arm,repeat,cap,payload_json,dataset,parent FROM records ORDER BY record_id"):
            key=(kind,uid,arm,rep,cap)
            item=items[uid]
            check(key not in requests and (dataset,parent)==(item["dataset"],item["parent"]),f"Detached or duplicate raw request: {key}")
            row=json.loads(payload)
            raw_request(key,item,row,px)
            requests[key]=row|{"record_id":rid}
            blobs[key]=payload
            ordered[kind].append(key)
        check(ordered==expected,"Actual complete QA/timing/controls did not follow their frozen interleaved order")
        accepted=set()
        for kind,uid,arm,rep,cap,state,body,start,end in db.execute(
            "SELECT kind,id,arm,repeat,cap,status,payload_json,started_unix,finished_unix FROM attempts"):
            key=(kind,uid,arm,rep,cap)
            check(key in requests and end is not None and 0<start<=end and state not in {"started","returned_unvalidated"},
                  f"Unexpected or incomplete attempt in terminal raw ledger: {key}")
            attempts[state]+=1
            if state=="qualified":
                check(key not in accepted and blobs[key]==body,f"Raw accepted attempt differs from promoted payload: {key}")
                accepted.add(key)
        check(accepted==requests.keys(),"A qualified request lacks its original attempted record")
    digest_rows=sha256()
    for key in sorted(blobs):
        digest_rows.update((blobs[key]+"\n").encode())
    summary={"source_only_dev":dev,"source_only_test":test,"all_raw_request_payload_sha256":digest_rows.hexdigest(),
             "verified_direct_bicubic_complete_source_rgb":len(requests),
             "actual_instrumented_one_image_and_vision_encode":len(requests)}
    for role in ("source_only_dev","source_only_test"):
        summary[role].pop("active_ids")
    return requests,{kind:len(group) for kind,group in ordered.items()},dict(attempts),gates,activated,summary


def gate_proof(run,gates,stage,rows,references):
    saved=read(run/"gpu_gates.json")
    check(saved.keys()==set(gates),"Incomplete source, layout, and gate identity receipts")
    for uid in gates:
        controls={arm:rows["gate",uid,arm,0,FIXED_CAP] for arm in GATES}
        strong,policy=controls[BASELINE],controls[HORIZONTAL]
        old=references[uid][BASELINE]
        natural=rows["historical_replay",uid,BASELINE,0,NATURAL_CAP]
        checks={"baseline_matches_exact_stock_arm":all(strong[k]==controls[strong["action"]][k] for k in IDENTITY_FIELDS),
                "historical_question_rule_replay":all(natural[k]==old[k] for k in REPLAY_FIELDS),
                "candidate_matches_explicit_raster":all(policy[k]==controls[EXPLICIT][k] for k in IDENTITY_FIELDS),
                "one_vision_encode_and_one_image_slot":all(r["vision_calls"]==r["image_slots"]==1
                                                          for r in (*controls.values(),natural))}
        if uid==stage["active_gate"]:
            checks["source_gate_still_activates"]=policy["action"]==X
        if policy["action"]==X:
            checks["whole_image_horizontal_grid"]=(policy["image_wh"]==policy["view"]["plan"]["horizontal"]["wh"]
                and policy["image_wh"][1]==controls[STOCK]["image_wh"][1] and policy["image_wh"][0]>controls[HIGH]["image_wh"][0])
            checks["matched_actual_token_budget"]=100*abs(policy["actual_keep_tokens"]-controls[HIGH]["actual_keep_tokens"])<=3*controls[HIGH]["actual_keep_tokens"]
        else:
            checks["candidate_fallback_exact"]=all(policy[key]==strong[key] for key in IDENTITY_FIELDS)
        check(saved[uid]=={"selected_action":policy["action"],"checks":checks} and all(checks.values()),
              f"Actual stock, active or older natural identity/hash gate differs: {uid}")
    return {"passed":True,"ids":gates,"active_gate":stage["active_gate"]}


def quality(run,manifest,items,rows,counts,attempts,references,labels,active,freeze):
    from scripts.hawk_full.analyze_full import OfficialMetrics

    normal=OfficialMetrics().namespace["process_answer"]
    votes={uid:[normal(value) for value in target["answers"]] for private in labels.values() for uid,target in private.items()}
    def score(uid,prediction):
        gold=votes[uid]
        answer=normal(prediction)
        agree=gold.count(answer)
        return sum(min(1,(agree-(ref==answer))/3) for ref in gold)/10

    published=read(run/"analysis/scores.json")
    indexed={(row["id"],row["arm"]):row for row in published}
    check(len(published)==len(indexed)==sum(counts.get(kind,0) for kind in ("qa","dev_qa","diagnostic_qa")),
          "Scores duplicate or omit a natural/diagnostic request")
    values={}
    natural=[]
    for (kind,uid,arm,_,_),row in rows.items():
        if kind not in ("qa","dev_qa","diagnostic_qa"):
            continue
        if kind=="qa":
            natural.append(row)
        result=score(uid,row["text"])
        values[uid,arm]=result
        equivalent({"id":uid,"arm":arm,"role":items[uid]["role"],"parent":items[uid]["parent"],"record_id":row["record_id"],
                    "action":row["action"],"text":row["text"],"score":result},indexed[uid,arm],f"Exact next-answer consensus {uid}/{arm}")
    def fallback(new,strong):
        if new["action"]==X:
            return 0
        check(all(new[key]==strong[key] for key in (*REPLAY_FIELDS,"rgb_sha256")),f"Fallback generated different pixels/answer: {new['id']}")
        return 1
    groups={role:[uid for uid,item in items.items() if item["role"]==role] for role in ("dev","test")}
    totals=Counter()
    for uid in groups["dev"]:
        old=references[uid][BASELINE]
        values[uid,BASELINE]=score(uid,old["text"])
        equivalent(values[uid,BASELINE],old["score"],f"Previous baseline raw ten-vote support {uid}")
        totals["dev"]+=fallback(rows["dev_qa",uid,HORIZONTAL,0,NATURAL_CAP],old)
    for uid in groups["test"]:
        totals["test"]+=fallback(rows["qa",uid,HORIZONTAL,0,NATURAL_CAP],rows["qa",uid,BASELINE,0,NATURAL_CAP])
    for uid in manifest["timing"]:
        for repeat in range(2):
            totals["timing"]+=fallback(rows["timing",uid,HORIZONTAL,repeat,FIXED_CAP],rows["timing",uid,BASELINE,repeat,FIXED_CAP])
    comparisons={role:qa_comparison([values[uid,HORIZONTAL] for uid in ids],[values[uid,BASELINE] for uid in ids])
                 for role,ids in groups.items()}
    controls={VERTICAL:qa_comparison([values[uid,HORIZONTAL] for uid in active],[values[uid,VERTICAL] for uid in active])} if active else {}
    for uid in active:
        a=rows["dev_qa",uid,HORIZONTAL,0,NATURAL_CAP]
        b=rows["diagnostic_qa",uid,VERTICAL,0,NATURAL_CAP]
        check(a["view"]["plan"]==b["view"]["plan"] and a["rgb_sha256"]!=b["rgb_sha256"]
              and a["image_grid_thw"]!=b["image_grid_thw"],f"Vertical control does not test an actual distinct planned grid: {uid}")
    actions={role:dict(Counter(rows["qa" if role=="test" else "dev_qa",uid,HORIZONTAL,0,NATURAL_CAP]["action"]
                               for uid in ids)) for role,ids in groups.items()}
    grouped,timing,fronts={},{},{}
    for arm in ARMS:
        pairs=[[rows["timing",uid,arm,j,FIXED_CAP] for j in range(2)] for uid in manifest["timing"]]
        fixed=[row for pair in pairs for row in pair]
        wall=[row["elapsed_ms"] for row in fixed]
        grouped[arm]=np.array([np.mean([row["elapsed_ms"] for row in pair]) for pair in pairs])
        timing[arm]={"n":len(fixed),"mean_ms":float(np.mean(wall)),"p95_ms":float(np.quantile(wall,.95)),
                     "first_mean_ms":float(1000*np.mean([row["first_token_seconds"] for row in fixed])),
                     "mean_visual_tokens":float(np.mean([row["actual_keep_tokens"] for row in fixed]))}
        fronts[arm]={"actual_frontend_mean_ms":float(np.mean([row["view"]["selection_ms"] for row in fixed])),
                     "condition_counts":dict(Counter(row["action"] for row in fixed))}
    sample=bootstrap_matches(grouped[HORIZONTAL])
    boot=grouped[HORIZONTAL][sample].mean(1)/grouped[BASELINE][sample].mean(1)
    latency={"ratio":float(grouped[HORIZONTAL].mean()/grouped[BASELINE].mean()),"ci95":np.quantile(boot,[.025,.975]).tolist()}
    primary=comparisons["test"]
    computed={"freeze_sha256":freeze,"counts":counts,"attempts":attempts,"quality":comparisons,"diagnostic_quality":controls,
              "timing":timing,"latency_ratio":latency,"actions":actions,
              "qualified":primary["delta_pp"]>0 and primary["ci95_pp"][0]>0 and latency["ci95"][1]<=1.03,
              "empty":sum(not row["text"].strip() for row in natural),"truncated":sum(row["truncated"] for row in natural),
              "qa_competition":sum(row["resource"]["resource_competed"] for row in natural)}
    formal=read(run/"analysis/report.json")
    equivalent(computed,{key:formal[key] for key in computed},"Independent physical axis report")
    return computed|{"exact_fallback_arithmetic_and_tokens":dict(totals),"measured_frontend":fronts}


def audit(run,full_bytes):
    status=read(run/"status.json")
    stage=read(run/"stage.json")
    check(status["stage"]=="inference_complete" and 0<status["elapsed_post_load_s"]<=stage["seconds"],
          "Independent terminal inference only")
    freeze,n=verify_frozen_inputs(run)
    manifest=read(run/"data/manifest.json")
    items={item["id"]:item for item in manifest["items"]}
    refs,labels,witness=provenance(run,manifest,items,full_bytes)
    rows,counts,attempts,gates,active,evidence=requests(run,manifest,stage,items,freeze)
    check(counts==status["counts"] and {kind:counts[kind] for kind in stage["expected_counts"]}==stage["expected_counts"],
          "Qualified raw SQLite counts and terminal status differ")
    gate=gate_proof(run,gates,stage,rows,refs)
    result=quality(run,manifest,items,rows,counts,attempts,refs,labels,active,freeze)
    return {"status":"verified","freeze_sha256":freeze,"frozen_files_verified":n,
            "audit_source_sha256":digest(Path(__file__)),"source_provenance":witness,"gate_receipts":gate,
            "physical_geometry":evidence,"results":result,
            "comparison_limit":"Changing grid orientation also changes aspect and multimodal positions. The vertical control holds the source and nearby token budget."}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",required=True,type=Path)
    parser.add_argument("--fast",action="store_true")
    args=parser.parse_args()
    result=audit(args.run_dir.resolve(),not args.fast)
    if args.fast:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        dest=args.run_dir/"analysis/independent_audit.json"
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(dest,flush=True)
