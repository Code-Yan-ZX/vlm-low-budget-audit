"""Paired mechanism test on 256 previously inspected TextVQA TRAIN field parents."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np
from PIL import Image

from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, status, verify_freeze
from .grounding import build, shift_box, snap_box, plan, render
from .panel import AUTO, CAP, HOME, RUN
from .worker import raster_request

DATA = RUN / "grounded_diagnostic_data"
STAGE = RUN / "grounded_diagnostic"
ARMS = ("original", "low_pixels", "shifted")
REFS = ("native", "known_box")


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def fixed_action(source, native, evidence, arm):
    if arm == "native" or evidence["reason"] != "local_object":
        return native, None
    box = evidence["transformed_box"]
    if arm == "shifted":
        # Translating already snapped boundaries keeps the exact integer width/height.
        box = snap_box(shift_box(box), native.size)
        first = evidence["transformed_box"]
        if (not np.allclose(np.subtract(box[2:], box[:2]), np.subtract(first[2:], first[:2]), atol=1e-8)
                or np.allclose(box, first)):
            raise ValueError("Shift did not preserve a distinct same-size region")
    pixels = native if arm == "low_pixels" else source
    return render(pixels, plan(box, native.size)), box


def existing_rows():
    from scripts.rres_auto_roi.analyze import exact

    scores = {r["id"]: r for r in map(json.loads, (AUTO / "analysis/scores.jsonl").read_text().splitlines())
              if r["role"] == "fresh"}
    targets = read(AUTO / "targets_private.json")["targets"]
    conn = sqlite3.connect((AUTO / "requests.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        history = {}
        for uid, old in scores.items():
            refs = {}
            for arm in REFS:
                payload, = conn.execute(
                    "SELECT payload_json FROM records WHERE kind='qa' AND id=? AND arm=?", (uid, arm)).fetchone()
                row = json.loads(payload)
                if row["text"] != old["predictions"][arm] or row["generated_tokens"] != len(row["output_token_ids"]):
                    raise ValueError("Prior baseline record disagrees with scored answer")
                refs[arm] = {key: row[key] for key in ("text", "output_token_ids", "input_ids_sha256")}
                refs[arm]["score"] = old["scores"][arm]
                refs[arm]["literal"] = exact(row["text"]) == exact(old["gold_text"])
            history[uid] = {"refs": refs, "answers": targets[uid]["answers"], "gold_text": old["gold_text"],
                            "known_roi": old["known_roi"]}
    finally:
        conn.close()
    return history


def prepare():
    from .launch import freeze
    from scripts.rres_auto_roi.analyze import overlap

    if (STAGE / "freeze.json").is_file():
        verify_freeze(STAGE)
        return
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils.vision_process import to_rgb
    torch.set_num_threads(4)
    items = [r for r in read(AUTO / "manifest.json")["items"] if r["role"] == "fresh"]
    observations_path = RUN / "localization_cpu/rows.jsonl"
    # Only take the question, sample ID and output of the grounded detector from this file.
    observations = {r["id"]: (r["question"], r["evidence"]) for r in
                    map(json.loads, observations_path.read_text().splitlines())}
    references = existing_rows()
    ids = {r["id"] for r in items}
    if len(items) != len(ids) or len({r["parent"] for r in items}) != 256 or ids != set(observations) or ids != set(references):
        raise ValueError("Expected the complete fixed panel of 256 distinct parents")
    locator = build(SimpleNamespace(torch=torch, device="cpu"), HOME / "assets", "original")
    DATA.mkdir(exist_ok=True)
    blind = {}
    tested = set()
    for item in items:
        uid = item["id"]
        question, evidence = observations[uid]
        if question != item["question"]:
            raise ValueError("Wrong question in detector receipt")
        source_path = Path(item["image_path"])
        if sha(source_path) != item["image_sha256"]:
            raise ValueError("Changed source image bytes")
        _, h, w = item["A_grid"]
        with Image.open(source_path) as im:
            source = to_rgb(im)
        native = source.resize((w*14, h*14), Image.Resampling.BICUBIC)
        native_hash = digest(native)
        if native_hash != item["expected_rgb_sha256"]["A"] or item["A_tokens"] != h*w//4:
            raise ValueError("Native raster/grid differs from the successful prior run")
        receipt = {}
        for arm in ARMS:
            raster, box = fixed_action(source, native, evidence, arm)
            if raster.size != native.size or raster.mode != "RGB":
                raise ValueError("Derived action changed native raster interface")
            receipt[arm] = {"rgb_sha256": digest(raster), "box": box}
        # Verify the released detector still reproduces one action and each fallback category.
        reason = evidence["reason"]
        if reason not in tested:
            matched_raster, rep = locator(source, question, native)
            comparable = ("reason", "phrase", "detected", "transformed_box", "revision", "grounding_model")
            # CPU transformer kernels can vary in their least significant digits.
            if (any(rep.get(k) != evidence.get(k) for k in comparable)
                    or any(not np.allclose(rep[k], evidence[k], rtol=0, atol=1e-5)
                           for k in ("box", "confidence") if k in evidence)
                    or digest(matched_raster) != receipt["original"]["rgb_sha256"]):
                raise ValueError(f"Frozen CPU selection failed to replay at {uid}")
            tested.add(reason)
        if reason != "local_object" and any(v["rgb_sha256"] != native_hash for v in receipt.values()):
            raise ValueError("A fallback action changed the native input")
        blind[uid] = {k: item[k] for k in ("id", "parent", "dataset", "question", "prompt", "image_path",
                                          "image_sha256", "A_grid", "A_tokens")}
        blind[uid].update(evidence=evidence, views=receipt, native_rgb_sha256=native_hash)
        for arm in ARMS:
            references[uid].setdefault("coverage", {})[arm] = overlap(
                receipt[arm]["box"], references[uid]["known_roi"])["target_fraction"]
    if "local_object" not in tested:
        raise ValueError("No active detector decision was verified")
    save(DATA / "requests.json", blind)
    save(DATA / "references_private.json", references)
    assets = [DATA, AUTO / "manifest.json", observations_path, AUTO / "analysis/scores.jsonl",
              AUTO / "targets_private.json", AUTO / "requests.sqlite", HOME / "assets/grounding-dino-tiny"]
    assets += [Path(r["image_path"]) for r in blind.values()]
    config = {"methods": {}, "method_dependencies": ["grounding", "grounding_diagnostic"],
              "assets": list(map(str, assets)), "questions": 256, "expected_qa": 768, "replays": 2,
              "seconds": 5400, "model": str(MODEL), "source": "previously exposed 256 known-box TRAIN parents",
              "selection": "One previously measured CPU DINO observation per question is shared across arms.",
              "cpu_replayed_reasons": sorted(tested), "dual_source_index": False,
              "active": sum(r["evidence"]["reason"] == "local_object" for r in blind.values()),
              "controls": "Matched target with thumbnail-only source, and same integer-size corner-shifted original box.",
              "latency_scope": "Shared detector observations are replayed. These requests measure mechanism, not deployment latency."}
    freeze(RUN, STAGE, config)
    print(json.dumps({"cpu_inputs_qualified": len(blind), "active": config["active"], "stage": str(STAGE)}))


def analyze():
    from scripts.rres_auto_roi.analyze import exact
    from scripts.hawk_full.analyze_full import official_metrics
    metrics = official_metrics()
    items = read(DATA / "requests.json")
    history = read(DATA / "references_private.json")
    scored = []
    conn = sqlite3.connect((STAGE / "requests.sqlite").as_uri() + "?mode=ro", uri=True)
    try:
        for uid, item in items.items():
            prior = history[uid]
            row = {"id": uid, "parent": item["parent"], "question": item["question"],
                   "evidence": item["evidence"], "target_coverage": prior["coverage"], "conditions": {}}
            for arm in (*REFS, *ARMS):
                if arm in REFS:
                    text = prior["refs"][arm]["text"]
                else:
                    payload, = conn.execute("SELECT payload_json FROM records WHERE id=? AND arm=? AND kind='qa'",
                                            (uid, arm)).fetchone()
                    request = json.loads(payload)
                    text = request["text"]
                    if request["view"]["rgb_sha256"] != item["views"][arm]["rgb_sha256"]:
                        raise ValueError("Scoring encountered a changed raster")
                    if (item["evidence"]["reason"] != "local_object" and
                            request["output_token_ids"] != prior["refs"]["native"]["output_token_ids"]):
                        raise ValueError(f"Fallback did not replay historical native token IDs at {uid}")
                score = metrics.score("TextVQA_VAL", text, {"answers": prior["answers"]})["raw_score"]
                literal = exact(text) == exact(prior["gold_text"])
                if arm in REFS and (abs(score-prior["refs"][arm]["score"]) > 1e-8 or literal != prior["refs"][arm]["literal"]):
                    raise ValueError("Raw historical scoring mismatch")
                row["conditions"][arm] = {"text": text, "consensus": score, "literal": literal}
            scored.append(row)
    finally:
        conn.close()
    groups = {"all": scored, "active": [r for r in scored if r["evidence"]["reason"] == "local_object"],
              "fallback": [r for r in scored if r["evidence"]["reason"] != "local_object"],
              "target_half_covered": [r for r in scored if r["target_coverage"]["original"] >= .5]}
    table = {}
    pairs = (("original", "native"), ("original", "low_pixels"), ("original", "shifted"),
             ("known_box", "original"), ("low_pixels", "native"), ("shifted", "native"))
    rng = np.random.default_rng(20261126)
    for group, records in groups.items():
        if not records:
            continue
        cells = {}
        for measure in ("consensus", "literal"):
            vals = {a: np.array([r["conditions"][a][measure] for r in records], float) for a in (*REFS, *ARMS)}
            lookup = rng.integers(len(records), size=(10000, len(records)))
            delta = {}
            for a, b in pairs:
                diff = vals[a]-vals[b]
                delta[a + "_minus_" + b] = {"pp": 100*float(diff.mean()),
                    "ci95_pp": (100*np.quantile(diff[lookup].mean(1), [.025, .975])).tolist(),
                    "increased": int((diff > 1e-8).sum()), "decreased": int((diff < -1e-8).sum())}
            cells[measure] = {"percent": {a: 100*float(v.mean()) for a, v in vals.items()}, "paired": delta}
        table[group] = {"questions": len(records), **cells}
    save(STAGE / "scores.json", scored)
    save(STAGE / "report.json", {"source": "256 previously exposed TextVQA TRAIN single-field parents",
                                "qa": len(scored)*len(ARMS), "timings_for_deployment": 0, "groups": table})
    parts = ["# 已接触的 256 个 TextVQA 单字段父图", "",
             "三个实跑条件共享同一份 CPU 自动定位结果。原生和已知框重用相同自然提示的历史答复。", "",
             "|分组|题数|指标|原生|已知框|自动原图|同框低清|位移原图|", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for group, cells in table.items():
        for measure in ("consensus", "literal"):
            numbers = "|".join(f"{cells[measure]['percent'][a]:.2f}" for a in (*REFS, *ARMS))
            parts.append(f"|{group}|{cells['questions']}|{measure}|{numbers}|")
    parts.extend(["", "同框低清比较同时改变源像素与重采样次数。位移改变被放大和被压缩的区域。"])
    (STAGE / "report.md").write_text("\n".join(parts)+"\n")
    return table


def execute():
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU, wait_clear
    from scripts.rres_repair.telemetry import Monitor
    if not (STAGE / "freeze.json").is_file():
        raise FileNotFoundError("Prepare the immutable diagnostic first")
    snapshot = STAGE / "snapshot/Qwen_vl"
    if not Path(__file__).resolve().is_relative_to(snapshot.resolve()):
        env = dict(os.environ, PYTHONPATH=str(snapshot), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        os.chdir(snapshot)
        os.execve(sys.executable, [sys.executable, "-B", "-m", "scripts.rres_evidence_full.grounding_diagnostic", "run"], env)
    with (HOME / "execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (STAGE / "report.json").is_file() and read(STAGE / "status.json").get("stage") == "complete":
            return
        digest_freeze = verify_freeze(STAGE)
        items = read(DATA / "requests.json")
        config = read(STAGE / "stage.json")
        journal = Journal(STAGE / "requests.sqlite")
        monitor = None
        try:
            journal.put("freeze_sha256", digest_freeze, immutable=True)
            journal.interrupt_orphans()
            gpu = GPU()
            status(STAGE, "waiting_gpu")
            wait_clear(gpu, owner=-1, deadline=time.time()+7200, allow_ollama_unload=False)
            monitor = Monitor(gpu, STAGE / "resource.jsonl", os.getpid())
            monitor.thread.start()
            engine = Engine(MODEL, upstream_path=UPSTREAM)
            deadline = time.perf_counter() + config["seconds"]
            save(STAGE / "runtime.json", engine.metadata)
            def request(uid, arm, kind):
                item = items[uid]
                key = Journal.key(kind, item, arm, 0, CAP)
                if journal.has(key):
                    payload, = journal.db.execute("SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?", key).fetchone()
                    return json.loads(payload)
                def transform(source, question, native):
                    if question != item["question"] or digest(native) != item["native_rgb_sha256"]:
                        raise ValueError("Actual native pixels or question disagree with the CPU plan")
                    raster, box = fixed_action(source, native, item["evidence"], arm)
                    return raster, {"detector_device": "cpu_precomputed", "box": box}
                before = monitor.sample()
                if GPU.external(before, os.getpid()):
                    wait_clear(gpu, owner=os.getpid(), deadline=time.time()+max(0, deadline-time.perf_counter()),
                               allow_ollama_unload=False)
                attempt = journal.begin(key)
                try:
                    with raster_request(engine, item, transform) as trace:
                        row = engine.answer(item["image_path"], item["prompt"], variant="rres20", max_new_tokens=CAP,
                                            deadline=deadline)
                    after = monitor.sample()
                    trace["rgb_sha256"] = digest(trace.pop("delivered"))
                    row.update(id=uid, parent=item["parent"], dataset=item["dataset"], arm=arm, view=trace,
                               resource=monitor.competition(before["unix"], after["unix"]))
                except Exception as error:
                    journal.finish(attempt, key, item, {"error":repr(error), "traceback":traceback.format_exc()},
                                   "request_exception", False)
                    raise
                journal.finish(attempt, key, item, row, "returned_unvalidated", False)
                expected = item["native_rgb_sha256"] if arm == "native" else item["views"][arm]["rgb_sha256"]
                if not (row["status"] == "complete" and not row["deadline_exceeded_on_return"] and
                        row["runtime_integrity"] and all(row["runtime_integrity"].values()) and
                        row["image_grid_thw"] == [item["A_grid"]] and row["actual_keep_tokens"] == item["A_tokens"]
                        and trace["rgb_sha256"] == expected and trace["vision_calls"] == 1):
                    journal.mark_unqualified(attempt, "interface_mismatch")
                    raise ValueError(f"Unqualified {key}")
                journal.qualify(attempt, key, item)
                return row
            chosen = [next(uid for uid in sorted(items) if (items[uid]["evidence"]["reason"] == "local_object") == active)
                      for active in [True,False]]
            history = read(DATA / "references_private.json")
            for uid in chosen:
                row = request(uid, "native", "replay")
                old = history[uid]["refs"]["native"]
                if any(row[k] != old[k] for k in ("text", "output_token_ids", "input_ids_sha256")):
                    raise ValueError("Natural native replay failed")
            del history
            status(STAGE, "qa", counts=journal.counts())
            for index, uid in enumerate(items, 1):
                for arm in ARMS:
                    request(uid, arm, "qa")
                if index % 16 == 0:
                    status(STAGE, "qa", parents_done=index, counts=journal.counts())
            if journal.counts().get("qa") != 768 or journal.counts().get("replay") != 2:
                raise ValueError("Incomplete main panel or replay gates")
            analyze()
            status(STAGE, "complete", counts=journal.counts())
        except BaseException as exc:
            status(STAGE, "failed", error=repr(exc), traceback=traceback.format_exc(), counts=journal.counts())
            raise
        finally:
            if monitor is not None:
                monitor.close()
            journal.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("action", choices=("prepare", "run", "analyze"))
    {"prepare": prepare, "run": execute, "analyze": analyze}[args.parse_args().action]()
