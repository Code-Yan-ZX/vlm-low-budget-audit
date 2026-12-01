"""Freeze and run the single-card author-code adaptation under the shared GPU lock."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time

from scripts.rres_evidence_full.foveated_official import ASSETS, BASE, MODEL, PROJECT, read, save, sha


PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl_clean/bin/python")
PACKAGE = Path("scripts/rres_evidence_full")
FILES = ["foveated_official.py", "foveated_eval.py", "foveated_queue.py", "foveated_cpu.py"]
SHARED_SOURCES = tuple(Path("scripts") / name for name in (
    "hawk_full/analyze_full.py", "hawk_full/resources.py", "rres_repair/telemetry.py",
    "rres_repair/common.py", "rres_night_uniform/report.py", "rres_night_uniform/common.py",
))
STAGES = ("teacher", "merger", "labels", "selector", "eval")


def freeze(run, out):
    manifest = out / "freeze.json"
    if not manifest.is_file():
        snapshot = out / "snapshot"
        for f in [*(PACKAGE / n for n in FILES), *SHARED_SOURCES]:
            dest = snapshot / f
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(PROJECT / "Qwen_vl" / f, dest)
        inputs = [out / "training.json", *[run / n for n in
                  ("panel.json", "items.json", "geometry.json", "references.json", "targets.json")],
                  *snapshot.rglob("*.py"), *ASSETS.rglob("*.py")]
        files = {str(p.resolve()): sha(p) for p in inputs}
        # Evaluation scripts fetch only local images listed in the same immutable panel.
        for row in read(run / "items.json").values():
            files[row["image_path"]] = row["image_sha256"]
        for row in read(out / "training.json")["items"]:
            files[row["image_path"]] = row["image_sha256"]
        weights = {}
        for p in sorted(MODEL.glob("*.safetensors")):
            weights[str(p.absolute())] = {"size": p.stat().st_size, "sha256": sha(p)}
        if not weights:
            raise RuntimeError("Base model weights are missing")
        files.update({str(p): sha(p) for p in MODEL.iterdir() if p.is_file() and
                      p.suffix in (".json", ".txt", ".jinja")})
        save(manifest, {"files": files, "weights": weights,
                        "recipe": "single A40; SDPA; two local official training splits"})
    frozen = read(manifest)
    for path, digest in frozen["files"].items():
        if sha(Path(path)) != digest:
            raise RuntimeError(f"Frozen dependency changed: {path}")
    for path, stat in frozen["weights"].items():
        if Path(path).stat().st_size != stat["size"] or sha(Path(path)) != stat["sha256"]:
            raise RuntimeError(f"Base model weight changed: {path}")


def analyze(run, out):
    from scripts.hawk_full.analyze_full import OfficialMetrics, target_split
    from scripts.rres_night_uniform.report import COLORS, bootstrap
    import numpy as np

    db = sqlite3.connect(out / "eval.sqlite")
    if db.execute("pragma quick_check").fetchone() != ("ok",):
        raise RuntimeError("Evaluation database integrity check failed")
    metric, targets, items = OfficialMetrics(), read(run / "targets.json"), read(run / "items.json")
    refs = read(run / "references.json")
    panel = read(run / "panel.json")
    arms = ("selector", "fixed", "matched_downsample")
    groups = {}
    with (out / "scores.jsonl.tmp").open("w") as stream:
        for uid, item in items.items():
            cases = {r[0]: json.loads(r[1]) for r in db.execute(
                "select arm,payload from requests where kind='qa' and id=?", (uid,))}
            if set(cases) != set(arms):
                raise ValueError(f"Incomplete QA for {uid}")
            scores = {a: metric.score(item["dataset"], r["text"], targets[uid])["raw_score"]
                      for a, r in cases.items()}
            scores["rres20"] = refs[uid]["scores"]["rres20"]
            raw = {"id": uid, "dataset": item["dataset"], "parent": item["parent"], "scores": scores,
                   "predictions": {a: r["text"] for a, r in cases.items()}, "cell": cases["selector"]["cell"]}
            stream.write(json.dumps(raw, ensure_ascii=False) + "\n")
            groups.setdefault(item["dataset"], []).append(raw)
            if item["dataset"] == "ChartQA_TEST":
                split = target_split(targets[uid])
                groups.setdefault(split, []).append(raw)
                if split == "test_human" and COLORS.search(item["question"]):
                    groups.setdefault("test_human_color", []).append(raw)
    (out / "scores.jsonl.tmp").replace(out / "scores.jsonl")
    report = {"freeze_sha256": sha(out / "freeze.json"), "groups": {}}
    rng = np.random.default_rng(20261126)
    if len(groups.get("test_human_color", [])) != 232:
        raise RuntimeError("Unexpected color-subset size")
    lines = ["# Foveated Compression 单卡训练迁移结果", "",
             "从公开源码训练 merger 和 selector。三列使用同一底座、对齐几何和项目题面。"
             "固定格由训练标签决定。整图缩放按实际 token 数取近似预算。", "",
             "|集合|题数|选择器 %|固定格 %|均匀缩放 %|选择器对固定格 pp（95% 区间）|选择器对缩放 pp（95% 区间）|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for domain, rows in groups.items():
        if domain in panel["datasets"] and len(rows) != panel["datasets"][domain]:
            raise RuntimeError(f"Incomplete domain {domain}")
        summary = {"questions": len(rows), "scores_percent": {
            a: 100 * statistics.mean(r["scores"][a] for r in rows) for a in (*arms, "rres20")}}
        parents = [r["parent"] for r in rows]
        comparators = ("fixed", "matched_downsample", "rres20")
        delta = np.array([[r["scores"]["selector"] - r["scores"][a] for a in comparators] for r in rows])
        intervals = 100 * np.quantile(bootstrap(delta, parents, rng), [.025, .975], axis=0)
        summary["parents"] = len(set(parents))
        summary["selector_versus"] = {a: {
            "delta_pp": float(100 * delta[:, i].mean()), "ci_pp": intervals[:, i].tolist(),
            "improved": int((delta[:, i] > 1e-9).sum()), "degraded": int((delta[:, i] < -1e-9).sum()),
            "strict_repairs": sum(r["scores"]["selector"] == 1 and r["scores"][a] == 0 for r in rows),
            "strict_damage": sum(r["scores"]["selector"] == 0 and r["scores"][a] == 1 for r in rows),
        } for i, a in enumerate(comparators)}
        effects = [f"{v['delta_pp']:+.2f} [{v['ci_pp'][0]:+.2f}, {v['ci_pp'][1]:+.2f}]"
                   for a in comparators[:2] if (v := summary["selector_versus"][a])]
        lines.append(f"|{domain}|{len(rows)}|" + "|".join(f"{summary['scores_percent'][a]:.2f}" for a in arms)
                     + "|" + "|".join(effects) + "|")
        report["groups"][domain] = summary
        if domain not in panel["datasets"]:
            continue
        summary["timing"] = {}
        trial = {}
        for a in arms:
            trial[a] = {(uid, rep): r for uid, rep, payload in db.execute(
                "select id,repeat,payload from requests where kind='timing' and arm=?", (a,))
                        if (r := json.loads(payload))["dataset"] == domain}
            expected = {(uid, rep) for uid in panel["timing"] if items[uid]["dataset"] == domain for rep in (0, 1)}
            if set(trial[a]) != expected:
                raise RuntimeError(f"Incomplete timing for {a}/{domain}")
            timed = list(trial[a].values())
            if any(r["resource"]["resource_competed"] or len(r["output_token_ids"]) != 16 for r in timed):
                raise RuntimeError(f"Ineligible timing for {a}/{domain}")
            summary["timing"][a] = {key: {"mean": float(np.mean([r[key] for r in timed])),
                                         "p95": float(np.percentile([r[key] for r in timed], 95))}
                                    for key in ("elapsed_ms", "first_logits_ms", "first_token_ms", "peak_allocated_bytes",
                                                "actual_keep_tokens", "native_visual_tokens")}
        summary["timing_selector_versus"] = {}
        keys = sorted(trial["selector"])
        for ref in comparators[:2]:
            data = np.array([[trial[a][key][metric] for a in ("selector", ref)
                              for metric in ("elapsed_ms", "first_token_ms")] for key in keys])
            reps = bootstrap(data, [items[uid]["parent"] for uid, rep in keys], rng)
            relative = (reps[:, :2] / reps[:, 2:] - 1) * 100
            rel_ci = np.quantile(relative, [.025, .975], axis=0)
            point = (data[:, :2].mean(0) / data[:, 2:].mean(0) - 1) * 100
            summary["timing_selector_versus"][ref] = {
                m: {"delta_percent": float(point[j]), "ci_percent": rel_ci[:, j].tolist()}
                for j, m in enumerate(("elapsed", "first_token"))}
    lines.extend(["", "固定生成 16 个 token，端到端与首 token 从图片打开前开始计时。", "",
                  "|集合|条件|端到端均值 / P95 ms|首 token 均值 / P95 ms|",
                  "|---|---|---:|---:|"])
    for d in panel["datasets"]:
        for a, clocks in report["groups"][d]["timing"].items():
            lines.append(f"|{d}|{a}|" + "|".join(f"{clocks[k]['mean']:.2f} / {clocks[k]['p95']:.2f}"
                                                          for k in ("elapsed_ms", "first_token_ms")) + "|")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save(out / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=BASE / "run_20261126")
    args = parser.parse_args()
    run = args.run.resolve()
    out = run / "foveated_official"
    status = lambda stage, **info: save(out / "status.json", {
        "stage": stage, "pid": os.getpid(), "unix": time.time(), **info})
    with (out / "owner.lock").open("a+") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("verifying_freeze")
        try:
            freeze(run, out)
            env = dict(os.environ, PYTHONPATH=str(out / "snapshot"), PYTHONDONTWRITEBYTECODE="1",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="0",
                       PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            runtime = subprocess.check_output([str(PYTHON), "-c",
                "import importlib.metadata as m,json,sys; "
                "print(json.dumps({'python':sys.version,'packages':{p:m.version(p) for p in "
                "('torch','transformers','pillow','numpy','qwen-vl-utils','accelerate')}}))"],
                env=env, text=True)
            spec = read(out / "runtime.json") if (out / "runtime.json").exists() else None
            if spec is not None and spec != json.loads(runtime):
                raise RuntimeError("Runtime changed across resumes")
            save(out / "runtime.json", json.loads(runtime))
            with (BASE / "execution.lock").open("a+") as shared:
                status("waiting_execution_lock")
                fcntl.flock(shared, fcntl.LOCK_EX)
                # Other desktop jobs need not own this project lock.
                while True:
                    procs = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                                     "--format=csv,noheader,nounits"], text=True)
                    if not procs.strip():
                        break
                    status("waiting_gpu", observed_pids=procs.split())
                    time.sleep(15)
                for stage in STAGES:
                    complete = out / (stage + ".complete.json")
                    if complete.exists():
                        continue
                    logfile = out / (stage + ".log")
                    if logfile.exists():
                        attempt = out / "attempts" / f"{stage}-{time.time_ns()}"
                        attempt.mkdir(parents=True)
                        shutil.copy2(logfile, attempt)
                        # Author label generation and our evaluation DB resume
                        # completed actions; KL training restarts at seed 42.
                        prior = {"teacher": "teacher.npz", "merger": "merger.pt",
                                 "selector": "selector.pt", "labels": "labels.json"}.get(stage)
                        if prior and (out / prior).exists():
                            shutil.copy2(out / prior, attempt)
                    status(stage)
                    if stage == "eval":
                        cmd = [str(PYTHON), "-B", "-m", "scripts.rres_evidence_full.foveated_eval",
                               "--run", str(run), "--training", str(out)]
                    else:
                        cmd = [str(PYTHON), "-B", "-m", "scripts.rres_evidence_full.foveated_official",
                               stage, "--out", str(out)]
                    with logfile.open("a", buffering=1) as log:
                        subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
                    if not complete.is_file():
                        raise RuntimeError(f"Missing completion receipt for {stage}")
            status("analysis")
            sys.path.insert(0, str(out / "snapshot"))
            analyze(run, out)
            status("complete", report=str(out / "report.json"))
        except Exception as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
