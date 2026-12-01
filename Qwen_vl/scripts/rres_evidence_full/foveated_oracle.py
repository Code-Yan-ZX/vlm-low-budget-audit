"""Exhaust all nine trained Foveated Compression actions on a fixed parent sample."""

import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time


DOMAINS = ("TextVQA_VAL", "ChartQA_TEST")
REFERENCES = ("selector", "fixed", "matched_downsample")
COUNT, CAP = 64, 2048
SEED = "foveated-oracle-v1-20261126"
DEFAULT = Path("/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_evidence_full/run_20261126")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def rank(*parts):
    return hashlib.sha256("\0".join((SEED, *parts)).encode()).digest()


def select(items):
    # One question per parent. Parent inclusion and question choice use
    # independent hash domains; neither reads scores, answers or ROI labels.
    result, used = [], set()
    for domain in DOMAINS:
        groups = defaultdict(list)
        for uid, row in items.items():
            if row["dataset"] == domain:
                groups[row["parent"]].append(uid)
        parents = sorted(set(groups) - used, key=lambda p: (rank("parent", domain, p), p))[:COUNT]
        if len(parents) != COUNT:
            raise ValueError(f"Not enough unique parents in {domain}")
        for p in parents:
            uid = min(groups[p], key=lambda u: (rank("question", domain, p, u), u))
            result.append({"id": uid, "parent": p, "dataset": domain})
        used.update(parents)
    return result


def prepare(run, out):
    items_path = run / "items.json"
    out.mkdir(parents=True, exist_ok=True)
    snap = out / "foveated_oracle.py"
    source = Path(__file__).resolve()
    manifest = {"seed": SEED, "parents_per_domain": COUNT, "cells": list(range(9)),
                "generation_cap": CAP, "items_sha256": digest(items_path),
                "source_sha256": digest(source), "rows": select(read(items_path))}
    path = out / "panel.json"
    if path.exists():
        if read(path) != manifest or digest(snap) != manifest["source_sha256"]:
            raise RuntimeError("The prepared oracle panel or its program has changed")
    else:
        if source != snap.resolve():
            shutil.copy2(source, snap)
        save(path, manifest)
    return manifest


def readonly(dbpath):
    return sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True)


def references(training, rows):
    result = {}
    with closing(readonly(training / "eval.sqlite")) as db:
        for item in rows:
            refs = {arm: json.loads(raw) for arm, raw in db.execute(
                "select arm,payload from requests where kind='qa' and id=? and repeat=0", (item["id"],))}
            if set(refs) != set(REFERENCES):
                raise RuntimeError(f"Incomplete references for {item['id']}")
            for arm, r in refs.items():
                if r["arm"] != arm or r["cap"] != CAP or any(r[k] != item[k] for k in item):
                    raise RuntimeError(f"Wrong reference identity for {item['id']}")
            result[item["id"]] = refs
    return result


def check_case(row, item, cell, refs):
    if (any(row[k] != item[k] for k in ("id", "dataset", "parent"))
            or row["arm"] != f"cell{cell}" or row["cell"] != cell or row["cap"] != CAP
            or row["actual_keep_tokens"] != refs["selector"]["actual_keep_tokens"]
            or row["native_visual_tokens"] != refs["selector"]["native_visual_tokens"]
            or row["actual_keep_tokens"] * 81 != row["native_visual_tokens"] * 17):
        raise RuntimeError(f"Wrong intervention budget or identity for {item['id']} cell {cell}")
    for arm in ("selector", "fixed"):
        ref = refs[arm]
        if ref["cell"] == cell and (ref["output_token_ids"] != row["output_token_ids"]
                                    or ref["text"] != row["text"]):
            raise RuntimeError(f"Historical {arm} response failed exact replay on {item['id']}")


def analyze(run, out, rows, base):
    import numpy as np
    from scripts.hawk_full.analyze_full import OfficialMetrics
    from scripts.rres_night_uniform.report import bootstrap

    metrics, targets = OfficialMetrics(), read(run / "targets.json")
    per_domain = defaultdict(list)
    with closing(readonly(out / "oracle.sqlite")) as db, (out / "scores.jsonl.tmp").open("w") as stream:
        if db.execute("pragma quick_check").fetchone() != ("ok",):
            raise RuntimeError("Damaged oracle database")
        if db.execute("select count(*) from actions").fetchone()[0] != 9 * len(rows):
            raise RuntimeError("Incomplete or unexpected oracle actions")
        for item in rows:
            uid, domain = item["id"], item["dataset"]
            refs = base[uid]
            score = lambda r: metrics.score(domain, r["text"], targets[uid])["raw_score"]
            action = {c: json.loads(payload) for c, payload in db.execute(
                "select cell,payload from actions where id=?", (uid,))}
            scores = []
            for c in range(9):
                check_case(action[c], item, c, refs)
                scores.append(score(action[c]))
            best = max(scores)
            winners = [i for i, s in enumerate(scores) if abs(s - best) < 1e-9]
            record = {**item, "cell_scores": scores, "oracle": best, "winners": winners,
                      "selector_cell": refs["selector"]["cell"], "fixed_cell": refs["fixed"]["cell"],
                      "references": {arm: score(refs[arm]) for arm in REFERENCES}}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            per_domain[domain].append(record)
    (out / "scores.jsonl.tmp").replace(out / "scores.jsonl")
    report = {"scope": "Post-hoc maximum among nine measured 17/81-budget actions; exposed "
              "official evaluation questions held out from the local training roster.",
              "counts": {"questions": len(rows), "new_generations": 9 * len(rows)},
              "interval": "5,000 paired parent bootstrap replicates, unadjusted 95% intervals",
              "panel_sha256": digest(out / "panel.json"), "groups": {}}
    rng = np.random.default_rng(20261126)
    lines = ["# 固定九格的逐题择优诊断", "",
             "三种对照直接读取同一训练权重的全量账本。九个动作各自完成原始问答后，"
             "用官方标签计算逐题最高分；这些题所在的公开评测集此前已在项目内使用。", "",
             "|集合|父图|九格最高分 %|学习选择器 %|固定格 %|近预算缩放 %|九格全同分题数|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, cases in per_domain.items():
        vals = np.array([[r["oracle"], *(r["references"][a] for a in REFERENCES)] for r in cases])
        effects = vals[:, :1] - vals[:, 1:]
        ci = 100 * np.quantile(bootstrap(effects, [r["parent"] for r in cases], rng), [.025, .975], axis=0)
        ind = [r for r in cases if len(r["winners"]) < 9]
        group = {"n": len(cases), "parents": len({r["parent"] for r in cases}),
                 "all_nine_tied": len(cases) - len(ind), "informative": len(ind),
                 "selected_among_winners_on_informative": sum(r["selector_cell"] in r["winners"] for r in ind),
                 "mean_score_percent": dict(zip(("oracle", *REFERENCES), (100 * vals.mean(axis=0)).tolist())),
                 "oracle_minus": {a: {"delta_pp": float(100 * effects[:, i].mean()),
                                      "ci_pp": ci[:, i].tolist(), "improved": int((effects[:, i] > 1e-9).sum()),
                                      "degraded": int((effects[:, i] < -1e-9).sum())}
                                  for i, a in enumerate(REFERENCES)}}
        report["groups"][domain] = group
        lines.append(f"|{domain}|{group['parents']}|" + "|".join(
            f"{v:.2f}" for v in group["mean_score_percent"].values()) + f"|{group['all_nine_tied']}|")
    lines.extend(["", "|集合|参照|九格最高分减参照 pp|95% 父图区间 pp|提分／掉分|",
                  "|---|---|---:|---:|---:|"])
    for domain, group in report["groups"].items():
        for arm, diff in group["oracle_minus"].items():
            lo, hi = diff["ci_pp"]
            lines.append(f"|{domain}|{arm}|{diff['delta_pp']:+.2f}|[{lo:+.2f}, {hi:+.2f}]|"
                         f"{diff['improved']}／{diff['degraded']}|")
    save(out / "report.json", report)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "analyze"))
    parser.add_argument("--run", default=DEFAULT, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--wait", action="store_true", help="wait for the independent full evaluation before locking GPU")
    args = parser.parse_args()
    run = args.run.resolve()
    out = args.out.resolve() if args.out else run / "foveated_oracle"
    training = run / "foveated_official"
    panel = prepare(run, out)
    if args.stage == "prepare":
        print(f"Prepared {len(panel['rows'])} parents at {out}", flush=True)
        return
    rows = panel["rows"]
    status = lambda name, **kw: save(out / "status.json", {"stage": name, "pid": os.getpid(),
                                                          "unix": time.time(), **kw})
    with (out / "owner.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "run" and (out / "report.json").is_file() and (
                out / "status.json").is_file() and read(out / "status.json")["stage"] == "complete":
            print(f"Already complete at {out}", flush=True)
            return
        try:
            while not (training / "eval.complete.json").exists():
                base_state = read(training / "status.json")["stage"] if (training / "status.json").exists() else None
                if base_state == "failed":
                    raise RuntimeError("Prerequisite Foveated evaluation failed")
                status("waiting_foveated_evaluation", prerequisite=base_state)
                if not args.wait:
                    print("Waiting for foveated_official/eval.complete.json", flush=True)
                    raise SystemExit(75)
                time.sleep(30)
            snapshot = training / "snapshot"
            sys.path.insert(0, str(snapshot))
            from scripts.rres_evidence_full import foveated_official as upstream
            from scripts.rres_evidence_full import foveated_eval as evaluator
            if any(not Path(m.__file__).resolve().is_relative_to(snapshot) for m in (upstream, evaluator)):
                raise RuntimeError("Oracle must use the official stage's frozen inference source")
            frozen = read(training / "freeze.json")
            for filename in (upstream.__file__, evaluator.__file__, run / "items.json", run / "targets.json"):
                if digest(Path(filename)) != frozen["files"][str(filename)]:
                    raise RuntimeError(f"Changed prerequisite {filename}")
            if read(training / "eval.complete.json")["panel_sha256"] != digest(run / "panel.json"):
                raise RuntimeError("Mismatched full-evaluation panel")
            base = references(training, rows)
            inputs = {"panel_sha256": digest(out / "panel.json"),
                      "official_freeze_sha256": digest(training / "freeze.json"),
                      "training_sha256": digest(training / "training.json"),
                      "base_records_sha256": hashlib.sha256(json.dumps(
                          base, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
            for s, key in (("labels", "labels.json"), ("merger", "merger.pt"), ("selector", "selector.pt")):
                receipt = read(training / f"{s}.complete.json")
                if receipt["protocol_sha256"] != inputs["training_sha256"] or (
                        receipt["artifacts"][key] != digest(training / key)):
                    raise RuntimeError(f"Changed weights or training record: {key}")
                inputs[key] = receipt["artifacts"][key]
            contract = out / "input_contract.json"
            if contract.exists() and read(contract) != inputs:
                raise RuntimeError("This diagnostic's training identity or full-evaluation references changed")
            if not contract.exists():
                save(contract, inputs)
            if args.stage == "run":
                from scripts.hawk_full.resources import GPU, wait_clear
                with (run.parent / "execution.lock").open("a+") as lock:
                    status("waiting_execution_lock")
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    gpu = GPU()
                    wait_clear(gpu, owner=os.getpid(), deadline=time.time() + 86400, allow_ollama_unload=False)
                    upstream.author_imports(upstream.ASSETS)
                    from evaluation.evaluate import load_merger_and_selector
                    from data.selector_labels import best_fixed_cell, load_winner_sets
                    status("loading_model")
                    mw = upstream.backbone("cuda:0")
                    merger, selector = load_merger_and_selector(str(training / "merger.pt"),
                                                                 str(training / "selector.pt"), "cuda:0")
                    fixed = best_fixed_cell(load_winner_sets(str(training / "labels.json")))
                    runner = evaluator.FoveatedRunner(mw, merger, selector, fixed)
                    items = read(run / "items.json")
                    with closing(sqlite3.connect(out / "oracle.sqlite")) as db:
                        db.execute("pragma journal_mode=wal")
                        db.execute("create table if not exists actions (id text, cell integer, "
                                   "payload text not null, primary key(id,cell))")
                        for i, row in enumerate(rows):
                            uid = row["id"]
                            if digest(Path(items[uid]["image_path"])) != items[uid]["image_sha256"]:
                                raise RuntimeError(f"Changed evaluation image {uid}")
                            for cell in range(9):
                                old = db.execute("select payload from actions where id=? and cell=?", (uid, cell)).fetchone()
                                if old:
                                    check_case(json.loads(old[0]), row, cell, base[uid])
                                    continue
                                if GPU.external(gpu.snapshot()):
                                    wait_clear(gpu, deadline=time.time() + 86400, allow_ollama_unload=False)
                                r = runner.answer(items[uid], f"cell{cell}", cap=CAP, fixed=False)
                                with db:
                                    db.execute("insert into actions values(?,?,?)", (uid, cell, json.dumps(r)))
                                check_case(r, row, cell, base[uid])
                            status("qa", questions_done=i + 1, generations_done=9 * (i + 1))
                del runner, mw, merger, selector
            status("analysis")
            analyze(run, out, rows, base)
            status("complete", generations=len(rows) * 9, report=str(out / "report.md"))
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
