"""Audit terminal output-order timings and score the registered 32 parents."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copy2
from statistics import mean, median

from scripts.rres_glyph_order import run, score
from scripts.rres_repair.common import read, save, sha, verify_freeze


DEFAULT_OUT = run.RUN.with_name("cpu_qwen25_glyph_order_score_20261203")


def audit(trial, panel, out):
    if out.exists():
        raise FileExistsError(out)
    fingerprint = verify_freeze(trial)
    run.verify_terminal(trial, fingerprint)
    stage = read(trial / "stage.json")
    manifest = panel / "manifest.json"
    if verify_freeze(panel) != stage["source_freeze_sha256"] or sha(manifest) != stage["source_manifest_sha256"]:
        raise ValueError("The original answer references are not bound to the completed run")
    frozen_score = trial / "snapshot/Qwen_vl/scripts/rres_glyph_order/score.py"
    if sha(score.__file__) != sha(frozen_score):
        raise ValueError("The scorer changed after inference was registered")
    roster = {row["parent"]: row for row in read(manifest)["items"]}
    with (trial / "requests.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    for row in rows:
        if row["identity"]["vision_calls"] != 1 or row["identity"]["vision_sha256"] != row["identity"]["consumed_vision_sha256"]:
            raise ValueError("The actual language input did not consume the stock visual tokens")
    formal = [row for row in rows if row["kind"] == "qa"]
    targets = {key: item["word"] for key, item in roster.items()}
    report = score.summarize(formal, targets)
    report.update({"scope": "The registered natural low16 HierText crops. All 32 parents per arm; gate images excluded.",
                   "training": False, "gpu_run_sha256": fingerprint, "source_freeze_sha256": stage["source_freeze_sha256"],
                   "timing": {}, "strata": {}})
    for arm in score.ARMS:
        instances = [r for r in formal if r["arm"] == arm]
        report["timing"][arm] = {"first_token_median_ms": 1000 * median(r["first_token_seconds"] for r in instances),
                                 "answer_median_ms": 1000 * median(r["elapsed_seconds"] for r in instances),
                                 "mean_generated_tokens": mean(r["generated_tokens"] for r in instances),
                                 "natural_eos": sum(r["stopped_on_eos"] for r in instances)}
    for group in sorted({item["stratum"] for item in roster.values()}):
        by_arm = report["strata"].setdefault(group, {})
        for arm in score.ARMS:
            values = [score.evaluate(arm, row, targets[row["parent"]]) for row in formal
                      if row["arm"] == arm and roster[row["parent"]]["stratum"] == group]
            by_arm[arm] = {"parents": len(values), **{key: sum(r[key] for r in values)
                                                     for key in ("word_exact", "prefix_exact", "suffix_exact")}}
    out.mkdir(parents=True)
    result = out / "report.json"
    save(result, report)
    files = [result, trial / "freeze.json", trial / "status.json", trial / "requests.jsonl", panel / "freeze.json",
             frozen_score, Path(copy2(__file__, out))]
    save(out / "freeze.json", {"files": [{"path": str(f), "sha256": sha(f)} for f in files]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, default=run.RUN)
    cli.add_argument("--panel", type=Path, default=run.PREPARED)
    cli.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = cli.parse_args()
    audit(args.run.resolve(), args.panel.resolve(), args.out.resolve())
