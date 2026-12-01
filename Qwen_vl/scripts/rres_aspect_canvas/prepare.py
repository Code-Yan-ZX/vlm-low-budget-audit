"""Select the aspect-ratio panel by geometry, reconstruct native inputs and freeze the run."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_night_uniform.common import plan_geometry
from scripts.rres_repair.common import COUNTS, ROOT, UPSTREAM, read, save, sha, status, verify_freeze


OUTPUTS = ROOT / "Qwen_vl/outputs"
SHALLOW = OUTPUTS / "rres_shallow_dense/run_20261124"
PLUS18 = OUTPUTS / "rres_uniform18_same_pixel/run_20261124"
FRESH = OUTPUTS / "hawk_same_pixel/run_20261123"
RUN = OUTPUTS / "rres_aspect_canvas/run_20261124"
PREREG = ROOT / "docs/rres_aspect_canvas_prereg_20261124.md"
PYTHON = ROOT.parent / "envs/hawk_cvpr2026/bin/python"
PREDECESSORS = {SHALLOW:"596458ff71548de60a102db1f9cf3dc2e04432e8fb1d484d09f52305fa214816",
                PLUS18:"90f139223415c6ae4b75661f497b49e9a79a438708573ea984d5b12782f618d7",
                FRESH:"553bec4254d04886a78719d5b56e0e162f2a37937cc020840324c77438811a75"}
DOMAINS = {"TextVQA_VAL":"text_val", "RealWorldQA":"real", "TextVQA_TRAIN":"text_train"}
ARMS = ("stock","fit","area_control")
SALT = "rres-aspect-canvas-20261124"


def check(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Historical data or code changed: {path}")


def known_sources():
    known = {}
    for previous, digest in PREDECESSORS.items():
        path = previous / "freeze.json"
        check(path, digest)
        known.update({Path(row["path"]): row for row in read(path)["files"]})
    files = [SHALLOW/"data/manifest.json",SHALLOW/"data/geometry.json",SHALLOW/"data/source_sizes.json",
             SHALLOW/"data/targets_private.json",SHALLOW/"data/reference_index.json",
             SHALLOW/"analysis/scores.jsonl",SHALLOW/"requests.sqlite",PLUS18/"data/references.json",
             FRESH/"data/manifest.json",FRESH/"data/targets_private.json"]
    for path in files:
        check(path, known[path]["sha256"])
    return known, files


def order(keys, role):
    return sorted(keys, key=lambda k:hashlib.sha256(f"{SALT}/{role}/{k}".encode()).digest())


def select():
    sys.path.insert(0,str(UPSTREAM/".runtime/python"))
    from qwen_vl_utils import smart_resize
    from qwen_vl_utils import vision_process
    if not Path(vision_process.__file__).resolve().is_relative_to(UPSTREAM):
        raise ValueError("Selected geometry uses an unexpected smart_resize implementation")
    geom = read(SHALLOW/"data/geometry.json")
    sizes = read(SHALLOW/"data/source_sizes.json")
    whole = read(SHALLOW/"data/manifest.json")["items"]
    fresh = [item for item in read(FRESH/"data/manifest.json")["items"] if item["group"] == "fresh"]
    if Counter(item["dataset"] for item in whole) != COUNTS or len(fresh) != 384:
        raise ValueError("Unexpected full official or previously exposed TRAIN denominator")
    rows, counts = {}, Counter()
    for item in [*whole,*fresh]:
        uid = item["id"]
        is_train = item["dataset"] == "TextVQA_TRAIN"
        wh = item["source_wh"] if is_train else sizes[uid]
        w,h = wh
        if max(w,h)*3 != min(w,h)*4:
            continue
        native, plans = plan_geometry(smart_resize, wh)
        a = plans["rres20"]
        if native != item["native_visual_tokens"] or not is_train and a != geom[uid]["rres20"]:
            raise ValueError(f"CPU native geometry mismatch: {uid}")
        if sorted(a["grid"][1:]) != [26,36] or a["tokens"] != 234:
            continue
        if item["dataset"] not in DOMAINS or uid in rows:
            raise ValueError(f"Unexpected eligible dataset or duplicate question: {uid}")
        if is_train and plans["uniform106"]["grid"] != item["A_grid"]:
            raise ValueError(f"Previously exposed +6% geometry mismatch: {uid}")
        group = DOMAINS[item["dataset"]]
        orientation = "landscape" if w>h else "portrait"
        rows[uid] = {key:item[key] for key in ("id","parent","dataset","question","prompt","image_path",
                                               "image_sha256","pixel_sha256","native_visual_tokens")}
        rows[uid].update(source_wh=wh,A_grid=a["grid"],A_pixels=a["pixels"],orientation=orientation,group=group)
        counts[group] += 1
    if dict(counts) != {"text_val":1568, "real":32, "text_train":111}:
        raise ValueError(f"Unexpected geometric coverage: {counts}")
    groups = {group:order((uid for uid in rows if rows[uid]["group"]==group), group) for group in DOMAINS.values()}
    official_rows = [r for r in rows.values() if r["group"]!="text_train"]
    for key in ("image_sha256","pixel_sha256"):
        if {rows[uid][key] for uid in groups["text_train"]} & {row[key] for row in official_rows}:
            raise ValueError(f"TRAIN/official exact image overlap: {key}")
    timing = []
    for orientation in ("landscape","portrait"):
        per_parent = {}
        for uid in order(groups["text_val"], "timing-question"):
            item = rows[uid]
            if item["orientation"] == orientation:
                per_parent.setdefault(item["parent"],uid)
        timing.extend(per_parent[parent] for parent in order(per_parent,"timing-"+orientation)[:12])
    if len(timing) != 24 or len({rows[uid]["parent"] for uid in timing}) != 24:
        raise ValueError("Timing needs twelve distinct parents of each orientation")
    gates = [next(uid for uid in groups["text_val"] if rows[uid]["orientation"]==o)
             for o in ("landscape","portrait")] + [groups["real"][0], groups["text_train"][0]]
    if len({rows[u]["pixel_sha256"] for u in gates}) != 4:
        raise ValueError("Real model checks require four different images")
    return rows, {"main":order(rows,"main"),"groups":groups,"timing":timing,"gates":gates}


def request(con, arm, uid, item):
    rows = con.execute("SELECT record_id,parent,payload_json FROM records WHERE kind='qa' AND id=? "
                       "AND arm=? AND repeat=0 AND cap=2048", (uid,arm)).fetchall()
    if len(rows) != 1:
        raise ValueError(f"Historical native QA is missing or duplicated: {uid}/{arm}")
    record_id,parent,payload = rows[0]
    row = json.loads(payload)
    if (parent!=item["parent"] or row["image_path"]!=item["image_path"] or row["prompt"]!=item["prompt"]
            or row["status"]!="complete" or row["truncated"] or row["force_length"]):
        raise ValueError(f"Historical question differs: {uid}/{arm}")
    return record_id,row


def baselines(items, labels, fixed_ledger):
    with (SHALLOW/"analysis/scores.jsonl").open(encoding="utf-8") as stream:
        source = {row["id"]:row for row in map(json.loads,stream)}
    official = {uid: {"dataset":r["dataset"],"parent":r["parent"],"A":r["scores"]["rres20"],
                      "U112":r["scores"]["uniform112"]} for uid,r in source.items()}
    text_refs = read(PLUS18/"data/references.json")
    for uid in text_refs:
        official[uid]["C"] = source[uid]["scores"]["uniform_matched"]
    if Counter(r["dataset"] for r in official.values()) != COUNTS or len(text_refs) != 5000:
        raise ValueError("Full historical denominator is incomplete")
    refs = {}
    metrics = official_metrics()
    def reader(path):
        wal = path.with_name(path.name+"-wal")
        if wal.exists() and wal.stat().st_size:
            raise ValueError(f"Expected a completed immutable ledger: {path}")
        return closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True))
    with reader(fixed_ledger) as db, reader(SHALLOW/"requests.sqlite") as witness_db:
        for uid, item in items.items():
            if item["group"]=="text_train":
                refs[uid] = {"A":{"image_grid_thw":[item["A_grid"]],"actual_keep_tokens":234,
                                  "min_pixels":item["A_pixels"],"max_pixels":item["A_pixels"]}}
                continue
            scored = source[uid]
            if scored["parent"]!=item["parent"] or scored["dataset"]!=item["dataset"]:
                raise ValueError(f"Historical score parent or domain mismatch: {uid}")
            if item["group"]=="text_val":
                refs[uid] = {arm:text_refs[uid][arm] for arm in ("A","U112","C")}
            else:
                aid, raw = request(db,"rres20",uid,item)
                wid, witness = request(witness_db,"shallow_dense",uid,item)
                if (raw["input_ids_sha256"]!=witness["input_ids_sha256"]
                        or raw["image_grid_thw"]!=witness["image_grid_thw"]):
                    raise ValueError(f"RealWorldQA actual input differs from historical RGB witness: {uid}")
                a = {key:raw[key] for key in ("text","output_token_ids","input_ids_sha256","rendered_prompt",
                                             "image_grid_thw","actual_keep_tokens","source_image_size",
                                             "original_prompt_tokens","min_pixels","max_pixels","truncated")}
                a.update(record_id=aid,rgb_witness_record_id=wid,rgb_sha256=witness["view"]["low_rgb_sha256"],
                         score=scored["scores"]["rres20"])
                refs[uid] = {"A":a,"U112":{"score":scored["scores"]["uniform112"],
                                           "text":scored["predictions"]["uniform112"],
                                           "output_token_ids":scored["output_ids"]["uniform112"]}}
            for arm,ref in refs[uid].items():
                alias = {"A":"rres20","U112":"uniform112","C":"uniform_matched"}[arm]
                s = metrics.score(item["dataset"],ref["text"],labels[uid])["raw_score"]
                if (abs(s-ref["score"])>1e-9 or abs(s-official[uid][arm])>1e-9
                        or ref["output_token_ids"]!=scored["output_ids"][alias]):
                    raise ValueError(f"Historical score or generation mismatch: {uid}/{arm}")
            a = refs[uid]["A"]
            if (a["image_grid_thw"]!=[item["A_grid"]] or a["actual_keep_tokens"]!=234
                    or a["source_image_size"]!=item["source_wh"] or a["min_pixels"]!=item["A_pixels"]
                    or a["max_pixels"]!=item["A_pixels"]):
                raise ValueError(f"Historical stock grid mismatch: {uid}")
    return refs,official


def render_inputs(items, refs, known):
    from .views import geometry, render
    images, views = {}, {}
    for uid,item in items.items():
        p = Path(item["image_path"])
        if p not in images:
            images[p] = item["image_sha256"]
            if known[p]["sha256"]!=images[p]:
                raise ValueError(f"Source image identity changed: {p}")
            check(p,images[p])
            _,h,w = item["A_grid"]
            canvas = (14*w,14*h)
            with Image.open(p) as source:
                if list(source.size)!=item["source_wh"]:
                    raise ValueError(f"Source decoded canvas differs: {uid}")
                if source.mode == "RGBA":
                    rgb = Image.new("RGB",source.size,(255,255,255))
                    rgb.paste(source,mask=source.getchannel("A"))
                else:
                    rgb = source.convert("RGB")
                hashes, layouts = {}, {}
                for arm in ARMS:
                    frame = render(rgb,canvas,arm)
                    if frame.mode!="RGB" or frame.size!=canvas:
                        raise ValueError(f"Unexpected actual input raster size: {uid}/{arm}")
                    hashes[arm] = hashlib.sha256(frame.tobytes()).hexdigest()
                    layouts[arm] = geometry(rgb.size,canvas,arm)
            views[p] = (hashes, layouts)
        hashes, layouts = views[p]
        a = refs[uid]["A"]
        if a.get("rgb_sha256",hashes["stock"])!=hashes["stock"]:
            raise ValueError(f"Stock RGB differs from native model input: {uid}")
        a["rgb_sha256"] = hashes["stock"]
        refs[uid]["expected_rgb_sha256"] = hashes
        refs[uid]["layout"] = layouts
    return images


def prepare_data(run, known):
    items,panel = select()
    target_map = read(SHALLOW/"data/targets_private.json")["targets"]
    train = read(FRESH/"data/targets_private.json")["targets"]
    labels = {uid: (train[uid] | {"dataset":"TextVQA_TRAIN"} if item["group"]=="text_train" else target_map[uid])
              for uid,item in items.items()}
    if any(len(labels[uid]["answers"])!=10 for uid in panel["groups"]["text_train"]):
        raise ValueError("Missing exposed TRAIN ten-vote text labels")
    fixed = Path(read(SHALLOW/"data/reference_index.json")["raw_ledgers"]["rres20"])
    check(fixed, known[fixed]["sha256"])
    refs,official = baselines(items,labels,fixed)
    images = render_inputs(items,refs,known)
    data = run/"data"
    panel.update(items_manifest=str(data/"manifest.json"),targets=str(data/"targets_private.json"),
                 references=str(data/"references.json"),official_baseline=str(data/"official_baseline.json"))
    with TemporaryDirectory(prefix=".prepare-",dir=run) as tmp:
        staged = Path(tmp)/"data"
        save(staged/"manifest.json",{"items":list(items.values())})
        save(staged/"targets_private.json",{"targets":labels})
        save(staged/"references.json",refs)
        save(staged/"official_baseline.json",official)
        if data.exists():
            for path in staged.iterdir():
                check(data/path.name,sha(path))
        else:
            staged.rename(data)
    save(run/"panel.json",panel)
    save(run/"cpu_gates.json",{
        "passed":True, "groups":{k:len(v) for k,v in panel["groups"].items()},
        "orientation_counts":{group:dict(Counter(items[uid]["orientation"] for uid in uids))
                              for group,uids in panel["groups"].items()},
        "unique_parents_by_group":{g:len({items[uid]["parent"] for uid in uids}) for g,uids in panel["groups"].items()},
        "train_official_overlap":{"exact_bytes":0,"exact_pixels":0},
        "full_domain_counts":{**COUNTS,"TextVQA_TRAIN_prior_fresh":384},
        "official_stock_scores_pct":{domain:100*sum(v["A"] for v in official.values() if v["dataset"]==domain)/count
                                    for domain,count in COUNTS.items()},
        "unique_source_images":len(images),"actual_stock_rgb_witness_questions":len(items)-len(panel["groups"]["text_train"]),
        "timing_orientation_counts":dict(Counter(items[u]["orientation"] for u in panel["timing"])),
        "previously_exposed_train":"Previously evaluated HAWK same-pixel fresh roster; native R-res QA is measured anew.",
    })
    return images,fixed


def freeze(run, known, dependencies, images, fixed):
    local = Path(__file__).resolve().parent
    scripts = {p.name:p for p in local.glob("*.py")}
    required = {"views.py","prepare.py","worker.py","launch.py","protocol.py","report.py"}
    if missing := required-scripts.keys():
        raise FileNotFoundError(f"Missing aspect-canvas source files: {sorted(missing)}")
    copies = {Path("Qwen_vl/scripts/rres_aspect_canvas")/name:p for name,p in scripts.items()}
    prior_code = SHALLOW/"snapshot/Qwen_vl"
    for path in known:
        if path.is_relative_to(prior_code):
            rel = path.relative_to(prior_code)
            if rel.parent==Path("scripts/rres_shallow_dense"):
                continue
            check(path,known[path]["sha256"])
            copies[Path("Qwen_vl")/rel] = path
    for path in (PREREG,ROOT/"AGENTS.md",ROOT/"docs/RESEARCH_CURRENT.md"):
        copies[Path("navigation")/path.relative_to(ROOT)] = path
    with TemporaryDirectory(prefix=".snapshot-",dir=run) as tmp:
        staged = Path(tmp)/"snapshot"
        for rel,src in copies.items():
            dst = staged/rel
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dst)
        env = dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(staged/"Qwen_vl"),PYTHONDONTWRITEBYTECODE="1")
        for module in ("launch","worker","report"):
            subprocess.run([str(PYTHON),"-B","-m","scripts.rres_aspect_canvas."+module,"--help"],
                           cwd=staged/"Qwen_vl",env=env,stdout=subprocess.DEVNULL,check=True)
        staged.rename(run/"snapshot")
    entries = {path:row for path,row in known.items() if path in images or
               (row.get("roles") and row["roles"]!=["full_data"])}
    paths = [*dependencies,fixed,*[p/"freeze.json" for p in PREDECESSORS],run/"panel.json",run/"cpu_gates.json"]
    paths.extend((run/"data").iterdir())
    paths.extend(run/"snapshot"/rel for rel in copies)
    for path in paths:
        entries[path] = {"path":str(path),"size":path.stat().st_size,"sha256":sha(path)}
    save(run/"freeze.json",{"schema":1,"files":[entries[k] for k in sorted(entries)],"navigation":"snapshot only"})
    digest = verify_freeze(run)
    status(run,"prepared",freeze_sha256=digest,dependencies=len(entries))
    return digest


def prepare(run, data_only=False):
    run = Path(run).resolve()
    run.mkdir(parents=True,exist_ok=True)
    with (run/"prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if any((run/name).exists() for name in ("snapshot","freeze.json","requests.sqlite","launch.json")):
            raise FileExistsError("Preserving an existing run")
        known,sources = known_sources()
        images,fixed = prepare_data(run,known)
        return read(run/"cpu_gates.json") if data_only else freeze(run,known,sources,images,fixed)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,default=RUN)
    parser.add_argument("--data-only",action="store_true")
    args = parser.parse_args()
    print(prepare(args.run_dir,args.data_only),flush=True)
