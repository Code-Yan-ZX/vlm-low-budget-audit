"""Recompute the prespecified page contrasts from raw predictions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from audit import audit
from panel import HERE, SEED, digest

sys.path.insert(0, str(HERE.parent/"binding_oracle"))
from analyze import correct

ARMS = ("full", "visionzip", "rres", "question118")
TAGS = ("X", "V", "R", "RV")
BUDGET = dict(zip(ARMS, (1024, 256, 256, 289)))
COMPONENTS = ("P", "F", "N", "I")
SIGNS = np.array([[1,1,-1,-1], [1,1,1,1], [1,-1,1,-1], [1,-1,-1,1]])


def answers(p, predictions, arm):
    bits, other, filler, truncated = [], 0, 0, 0
    values = [p["numbers"][k] for k in p["slots"]]
    rest = set(p["numbers"]) - set(values)
    for tag in TAGS:
        for target in range(2):
            r = predictions[p["page"], arm, tag, target]
            assert r["question"] == p["questions"][target]
            assert r["n_vis"] == BUDGET[arm] and r["ds_lengths"] == [BUDGET[arm]]*3
            assert r["side"] == dict(full=1024, visionzip=1024, rres=512, question118=544)[arm]
            idx = target ^ int("V" in tag)
            pred = r["prediction"]
            bits.append(int(correct(pred, [values[idx]])))
            other += int(correct(pred, [values[1-idx]]))
            filler += int(correct(pred, rest))
            truncated += int(r["truncated"])
    d = np.array(bits[::2]) - np.array(bits[1::2])
    parts = dict(zip(COMPONENTS, (SIGNS @ d / 4).tolist()))
    null = (0, 0.25, 0.25, 0.375, 0.375)[np.count_nonzero(d)]
    return dict(page=p["page"], font=p["font"], arm=arm, bits="".join(map(str,bits)),
                hits=sum(bits), other=other, filler=filler, truncated=truncated,
                **parts, null=null, E=abs(parts["P"])-null)


def stats(rows, draws=None):
    def summary(arr):
        mean = float(arr.mean())
        if draws is None:
            return mean
        ci = np.percentile(arr[draws].mean(axis=1), [2.5, 97.5])
        return [mean, *ci.tolist()]

    results, metrics = {}, {}
    for arm in ARMS:
        records = [r[arm] for r in rows]
        def column(name):
            return np.array([r[name] for r in records])
        bits = np.array([list(map(int, r["bits"])) for r in records]).reshape(len(rows),4,2)
        metrics[arm] = dict(absP=abs(column("P")), E=column("E"), accuracy=column("hits")/8)
        results[arm] = dict(
            pages=len(rows), by_version=dict(zip(TAGS, bits.sum(axis=(0,2)).tolist())),
            hits=int(bits.sum()), all8=int(sum(column("hits")==8)), none=int(sum(column("hits")==0)),
            **{k:int(column(k).sum()) for k in ("other","filler","truncated")},
            signed={k:float(column(k).mean()) for k in COMPONENTS},
            magnitude={k:float(abs(column(k)).mean()) for k in COMPONENTS},
            strict={k:int(sum(abs(column(k))==1)) for k in COMPONENTS},
            null=float(column("null").mean()), **{k:summary(v) for k,v in metrics[arm].items()})
    results["visionzip_minus"] = {
        arm:{k:summary(v-metrics[arm][k]) for k,v in metrics["visionzip"].items()}
        for arm in ARMS if arm!="visionzip"}
    return results


def main(out):
    audit(out)
    pages = json.loads((out/"panel.json").read_text())
    assert json.loads((out/"runtime.json").read_text())["freeze_sha256"] == digest(out/"freeze.json")
    assert digest(HERE.parent/"binding_oracle/analyze.py") == digest(
        out/"snapshot/Qwen_vl/scripts/binding_oracle/analyze.py")
    records = [json.loads(s) for s in (out/"predictions.jsonl").read_text().splitlines()]
    idx = {(r["page"],r["arm"],r["variant"],r["target"]): r for r in records}
    if len(idx) != len(records) or len(idx) != len(pages)*32:
        raise ValueError(f"Incomplete or duplicated requests ({len(idx)} unique of {len(records)})")
    rows = [{a:answers(p, idx, a) for a in ARMS} for p in pages]
    with (out/"pages.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]["full"]))
        writer.writeheader()
        for group in rows:
            writer.writerows(group.values())
    fonts = np.array([p["font"] for p in pages])
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(fonts==k) for k in sorted(set(fonts))]
    draws = np.hstack([rng.choice(g, (10000,len(g))) for g in groups])
    accepted = [r for r in rows if r["full"]["hits"]==8]
    result = dict(all=stats(rows, draws), full8=stats(accepted) if accepted else None,
                  font={str(fonts[g[0]]): stats([rows[i] for i in g]) for g in groups},
                  sha256={p.name:digest(p) for p in (out/"predictions.jsonl",out/"freeze.json",
                          out/"pages.csv",HERE/"audit.py",HERE/"score.py")})
    (out/"summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["all"]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
