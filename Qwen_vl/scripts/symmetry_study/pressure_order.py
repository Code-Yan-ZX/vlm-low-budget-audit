"""Post-hoc test of priority alone, preserving the compact candidate sets."""

import csv
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from study import load, save, digest, verify, finish, OUT, ROOT
from pressure import BUDGET, SEED, N, geometry, unique, templates, decode_batch
from score_realrem import money
from remove_neighbors import ranked

BASE = OUT / "symmetry_study/pressure_v1"
CELLS = [(8, 64), (16, 64), (16, 128)]
ARMS = ("fixed", "own", "partner")
EXPECTED = N * sum(n for n, k in CELLS) * 2 * 3


def selections(p, mask):
    _, _, combo = geometry(p["points"])
    order = unique(combo + ranked(mask))
    local = [geometry([point])[2] for point in p["points"]]
    return {
        str(k): [
            dict(
                fixed=sorted(order[:k]),
                own=sorted(unique(v + order)[:k]),
                partner=sorted(unique(local[q ^ 1] + order)[:k]),
            )
            for q, v in enumerate(local)
        ]
        for k in BUDGET
    }


def freeze(out):
    pages = verify(BASE)
    seal = load(BASE / "freeze.json")
    assert load(BASE / "summary.json")["sha256"]["choices.jsonl"] == digest(
        BASE / "choices.jsonl"
    )
    out.mkdir(parents=True)
    records = []
    changes = {}
    with (BASE / "choices.jsonl").open() as f:
        for p in pages:
            a, b = [json.loads(next(f)) for _ in range(2)]
            assert a["page"] == b["page"] == p["page"] and a["masked"] == b["masked"]
            opts = selections(p, a["masked"])
            takes = {}
            for k in BUDGET:
                plans = opts[str(k)]
                assert all(
                    s["fixed"]
                    == a["plans"][q][f"compact_{k}"]
                    == b["plans"][q][f"compact_{k}"]
                    for q, s in enumerate(plans)
                )
                tag = f"{p['n']}_{k}"
                count = sum(s["fixed"] != s["own"] for s in plans)
                changes[tag] = changes.get(tag, 0) + count
                if (p["n"], k) not in CELLS:
                    assert count == 0 and all(s["fixed"] == s["partner"] for s in plans)
                else:
                    takes[str(k)] = plans
            if takes:
                records.append(
                    dict(p, page=len(records), original=p["page"], plans=takes)
                )
    save(out / "panel.json", records)
    save(out / "changes.json", changes)
    files = set(seal["snapshot"]) | {
        str(Path(__file__).resolve().relative_to(ROOT)),
        "docs/symmetry_pressure_order_protocol_20261219.md",
    }
    hashes = {}
    for name in files:
        src = ROOT / name
        dst = out / "snapshot" / name
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dst)
        hashes[name] = digest(dst)
    seal.update(
        n=len(records),
        expected=EXPECTED,
        panel_sha256=digest(out / "panel.json"),
        snapshot=hashes,
        upstream=digest(BASE / "summary.json"),
        changes=digest(out / "changes.json"),
    )
    save(out / "freeze.json", seal)
    print(len(verify(out)), EXPECTED, changes, flush=True)


def evaluate(eng, out, p, stream):
    from engine import prepare, torch, encode_vz

    for h in (0, 1):
        rec = p["images"][str(h)]
        file = BASE / rec["file"]
        assert digest(file) == rec["sha256"]
        prep = prepare(eng, file, p["questions"][:1], 1024)[0]
        from pressure import LABELS

        ids = templates(eng, file, 1024)[[LABELS.index(s) for s in p["labels"]]]
        assert torch.equal(ids[:1], prep["ids"])
        v, ds, _, _ = encode_vz(eng, prep)
        for k, plans in p["plans"].items():
            jobs = {}
            for q, s in enumerate(plans):
                for arm in ARMS:
                    jobs.setdefault((q, tuple(s[arm])), []).append(arm)
            keeps = torch.tensor([seq for q, seq in jobs], device=v.device)
            ans = decode_batch(eng, prep, ids[[q for q, seq in jobs]], v, ds, keeps)
            for (q, seq), r in zip(jobs, ans):
                for name in jobs[q, seq]:
                    stream.write(
                        json.dumps(
                            dict(
                                page=p["page"],
                                target=q,
                                dy=h,
                                arm=name + "_" + k,
                                side=1024,
                                question=p["questions"][q],
                                **r,
                            )
                        )
                        + "\n"
                    )
        stream.flush()


def score(out):
    pages = verify(out)
    seal = load(out / "freeze.json")
    assert (
        digest(BASE / "summary.json") == seal["upstream"]
        and digest(BASE / "answers.csv")
        == load(BASE / "summary.json")["sha256"]["answers.csv"]
    )
    assert load(out / "runtime.json")["freeze_sha256"] == digest(out / "freeze.json")
    original = {}
    with (BASE / "answers.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"].startswith("compact_"):
                original[
                    int(r["page"]),
                    int(r["target"]),
                    int(r["dy"]),
                    r["arm"].split("_")[-1],
                ] = r
    rows = []
    flags = set()
    cells = {(n, k): np.zeros((N, 2, n, 4), int) for n, k in CELLS}
    mismatch = [0, 0]
    with (out / "predictions.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            a, k = r["arm"].split("_")
            j, q, h = r["page"], r["target"], r["dy"]
            key = j, q, h, r["arm"]
            assert key not in flags
            flags.add(key)
            p = pages[j]
            gold = p["values"][q ^ h]
            assert (
                r["question"] == p["questions"][q]
                and r["n_vis"] == int(k)
                and r["ds_lengths"] == [int(k)] * 3
            )
            old = original[p["original"], q, h, k]
            hit = int(money(gold) == money(r["prediction"]))
            xx = cells[p["n"], int(k)]
            xx[p["source"], h, q, ARMS.index(a)] = hit
            xx[p["source"], h, q, 3] = int(old["hit"])
            if a == "fixed":
                mismatch[0] += r["prediction"] != old["answer"]
                mismatch[1] += hit != int(old["hit"])
            rows.append(
                dict(
                    page=j,
                    source=p["source"],
                    fields=p["n"],
                    target=q,
                    dy=h,
                    arm=r["arm"],
                    answer=r["prediction"],
                    gold=gold,
                    hit=hit,
                    truncated=int(r["truncated"]),
                )
            )
    assert len(flags) == EXPECTED
    draws = np.random.default_rng(SEED).integers(N, size=(10000, N))

    def ci(x):
        return [float(x.mean()), *np.percentile(x[draws].mean(1), [2.5, 97.5]).tolist()]

    report = {}
    compact = {}
    for (n, k), m in cells.items():
        pairs = m.reshape(N, 2, n // 2, 2, 4).min((1, 3))
        d = dict(strict=pairs.sum((0, 1)).tolist(), hits=m.sum((0, 1, 2)).tolist())
        for b in (0, 2, 3):
            delta = pairs[:, :, 1] - pairs[:, :, b]
            name = ["fixed", "own", "partner", "original"][b]
            d[name] = dict(
                delta=ci(delta.mean(1)),
                first=ci(delta[:, 0]),
                item=ci((m[:, :, :, 1] - m[:, :, :, b]).mean((1, 2))),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
            )
            compact[f"own_{name}_{n}_{k}"] = d[name]["delta"]
        report[f"{n}_{k}"] = d
    finish(out, rows, compact, dict(mismatch=mismatch, cells=report))
    print(mismatch, report, flush=True)


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    dest = Path(folder).resolve()
    if mode == "freeze":
        freeze(dest)
    elif mode == "score":
        score(dest)
    else:
        assert mode == "infer"
        from engine import run

        run(dest, SEED, evaluate)
