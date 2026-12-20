"""Single-field edits with a fixed sparse background and four direct-coverage states."""

from pathlib import Path
from io import StringIO
import json
import random
import shutil
import subprocess
import sys
import numpy as np
from PIL import Image

from channels import render, areas, FONTS, delta, probe
from plans import GRID, PLAIN
from payload import transplant
from study import ROOT, OUT, FONT, verify, save, load, digest

SEED = 2026121714
OLD = OUT / "symmetry_study/channels_v1"
EXAMPLES = ((15, 0), (19, 1))
LEVELS = ("none", "upper", "lower", "both")
REF = (*PLAIN, "vz")
PROTOCOL = "docs/symmetry_strokes_protocol_20261217.md"
METHODS = ("q", "q_swap", "q_sham", "r", "r_swap")


def targets(p):
    return [p["old_target"]] if "old_target" in p else [0, 1]


def check(out):
    pages = verify(out)
    seal = load(out / "freeze.json")
    assert len(pages) == 34 and seal["fonts"] == [digest(f) for f in FONTS]
    assert digest(out / "prior.json") == seal["prior_sha256"]
    seen = set()
    for i, p in enumerate(pages):
        for r in p["images"].values():
            assert digest(out / r["file"]) == r["sha256"] and r["sha256"] not in seen
            seen.add(r["sha256"])

        def view(k):
            return np.array(Image.open(out / p["images"][k]["file"]))

        x = view("0")
        for t in targets(p):
            y = view("single" + str(t))
            region = areas(p)[t]
            assert delta(x, y) == set(region["direct"]), (i, t)
            yy, xx = np.where((x != y).any(2))
            lft, u, r, b = p["boxes"][p["slots"][t]][1]
            assert lft <= min(xx) <= max(xx) < r and u <= min(yy) <= max(yy) < b
            assert [
                k for k, (v, w) in enumerate(zip(p["orig"][t], p["alt"][t])) if v != w
            ] == [p["digit"][t]]
            for k in region["horizontal"]:
                row, col = divmod(k, 32)
                assert (
                    x[32 * row : 32 * row + 32, 32 * col : 32 * col + 32] == 255
                ).all()
    return pages


def freeze(out):
    (out / "images").mkdir(parents=True)
    hist = load(OLD / "freeze.json")
    summary = load(OLD / "summary.json")
    assert digest(OLD / "panel.json") == hist["panel_sha256"]
    for name, h in summary["sha256"].items():
        assert digest(OLD / name) == h
    old = load(OLD / "panel.json")
    prev = [json.loads(r) for r in (OLD / "choices.jsonl").read_text().splitlines()]
    pages = []
    prior = []
    for i, (page, t) in enumerate(EXAMPLES):
        p = old[page]
        p.update(page=i, old_page=page, old_target=t)
        for tag, rec in p["images"].items():
            path = OLD / rec["file"]
            assert digest(path) == rec["sha256"]
            rec["file"] = f"images/seen{i}_{tag}.png"
            shutil.copyfile(path, out / rec["file"])
        pages.append(p)
        prior.append(
            dict(
                imp=prev[page]["imp"]["M"],
                score=prev[page]["scores"]["D0"],
                thin=prev[page]["policies"][t]["cores"]["thin"],
                q=prev[page]["policies"][t]["adds"]["value"],
                predictions=[
                    r
                    for line in (OLD / "predictions.jsonl").read_text().splitlines()
                    if (r := json.loads(line))["page"] == page
                    and r["target"] == t
                    and r["arm"] in ("thin", "thin_swap")
                ],
            )
        )
    save(out / "prior.json", prior)
    rng = random.Random(SEED)
    for i in range(32):
        p = render(out, i, rng)
        p["page"] = i + 2
        pages.append(p)
    old_hashes = {
        r["sha256"]
        for path in out.parent.glob("*/panel.json")
        for p in load(path)
        for r in p["images"].values()
    }
    for p in pages:
        x = Image.open(out / p["images"]["0"]["file"]).convert("RGB")
        both = Image.open(out / p["images"]["Y"]["file"]).convert("RGB")
        for t in targets(p):
            box = p["boxes"][p["slots"][t]][1]
            y = x.copy()
            y.paste(both.crop(box), box)
            f = f"images/p{p['page']:02d}_single{t}.png"
            y.save(out / f)
            p["images"]["single" + str(t)] = dict(file=f, sha256=digest(out / f))
        if p["page"] >= 2:
            assert all(r["sha256"] not in old_hashes for r in p["images"].values())
    save(out / "panel.json", pages)
    paths = {n for n in hist["snapshot"] if n.endswith(".py")}
    assert all(digest(ROOT / n) == hist["snapshot"][n] for n in paths)
    paths.update(
        [
            str(Path(__file__).resolve().relative_to(ROOT)),
            PROTOCOL,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
        ]
    )
    hashes = {}
    for n in sorted(paths):
        f = out / "snapshot" / n
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / n, f)
        hashes[n] = digest(f)
    save(
        out / "freeze.json",
        dict(
            n=34,
            offsets=[0],
            seed=SEED,
            fonts=[digest(f) for f in FONTS],
            font_sha256=digest(FONT),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            panel_sha256=digest(out / "panel.json"),
            snapshot=hashes,
            prior_sha256=digest(out / "prior.json"),
            source_summary_sha256=digest(OLD / "summary.json"),
        ),
    )
    print("verified", len(check(out)), digest(out / "freeze.json"))


def plan(p, t, imp, score):
    ar = areas(p)
    slots = ar[t]["direct"]
    pool = ar[t]["horizontal"]
    rank = np.array(score[t]) / np.array(score[2])
    assert np.isfinite(rank).all()
    q = sorted(pool, key=lambda k: (-rank[k], k))[:2]
    r = sorted(set(pool) - set(q))
    exclude = set().union(*(a["horizontal"] + a["vertical"] for a in ar))
    order = sorted(GRID - exclude, key=lambda k: (-imp[k], k))
    thin = order[:254]
    non = [k for k in order if k not in slots]
    base = non[:252]
    active = [k in thin for k in slots]
    fillers = non[252:254]
    if active == [True, False]:
        fillers.reverse()
    actual = int(active[0]) + 2 * int(active[1])
    cores = {
        name: sorted(
            base + [k if mask & (1 << j) else fillers[j] for j, k in enumerate(slots)]
        )
        for mask, name in enumerate(LEVELS)
    }
    assert cores[LEVELS[actual]] == sorted(thin)
    for mask, name in enumerate(LEVELS):
        assert all(len(set(cores[name] + add)) == 256 for add in (q, r))
        assert len(set(cores[name]) & set(slots)) == mask.bit_count()
    return dict(
        q=q, r=r, direct=slots, fillers=fillers, cores=cores, original=LEVELS[actual]
    )


def preference(eng, prep, batch, p, t):
    # Independent pass with the common prefix. No forced tokens in free generation.
    from engine import torch

    ids = prep["ids"]
    toks = [
        eng.tok.encode(v[t], add_special_tokens=False) for v in (p["orig"], p["alt"])
    ]
    j = p["digit"][t]
    assert (
        len(toks[0]) == len(toks[1]) == 5
        and toks[0][:j] == toks[1][:j]
        and toks[0][j] != toks[1][j]
    )
    feats = [r[2] for r in batch]
    seqs = torch.stack([eng.keep_sequence(prep, f[0]) for f in feats])
    pos = eng.positions_full(prep)[0]
    start = int(pos.max()) + 1
    positions = pos[:, 0, :][:, seqs]
    mask = (seqs >= prep["img_start"]) & (seqs < prep["img_end"])
    layer = eng.inner.get_input_embeddings()
    embeddings = layer(ids)[0][seqs].clone()
    embeddings[mask] = torch.cat([f[1] for f in feats])
    ds = [torch.cat([f[2][k] for f in feats]) for k in range(3)]
    if j:
        prefix = ids.new_tensor(toks[0][:j])[None, :].expand(len(batch), -1)
        embeddings = torch.cat([embeddings, layer(prefix)], 1)
        mask = torch.cat([mask, torch.zeros_like(prefix, dtype=torch.bool)], 1)
        extra = torch.arange(start, start + j, device=ids.device)[None, None, :].expand(
            3, len(batch), -1
        )
        positions = torch.cat([positions, extra], 2)
    out = eng.text(
        inputs_embeds=embeddings,
        attention_mask=ids.new_ones(mask.shape),
        position_ids=positions,
        visual_pos_masks=mask,
        deepstack_visual_embeds=ds,
        use_cache=False,
    )
    logits = eng.model.lm_head(out.last_hidden_state[:, -1:])[:, 0].float()
    subset = logits[:, [u[j] for u in toks]]
    assert torch.isfinite(subset).all()
    return subset.tolist(), logits.argmax(1).tolist(), toks[0][:j]


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, sparse, torch, emit, encode_vz

    def get(tag, side=1024, probe_q=False):
        qs = p["questions"] + (
            ["What is the number of columns in this table?"] if probe_q else []
        )
        return prepare(eng, out / p["images"][tag]["file"], qs, side)

    i = p["page"]
    high = get("0")
    if i < 2:
        prior = load(out / "prior.json")[i]
        imp, score = prior["imp"], prior["score"]
    else:
        imp = encode_vz(eng, get("M")[0])[2].tolist()
        dq = get("D0", probe_q=True)
        v, ds = eng.encode(dq[0])
        score = [probe(eng, q, v, ds, i == 2 and h == 0)[28] for h, q in enumerate(dq)]
    plans = {str(t): plan(p, t, imp, score) for t in targets(p)}
    with (out / "choices.jsonl").open("a") as f:
        f.write(json.dumps(dict(page=i, plans=plans, imp=imp, score=score)) + "\n")

    def encode_ref(q):
        v, ds, _, key, pair = encode(eng, q)
        return (None, v, ds, None), sparse(v, ds, key, pair)

    def take(x, keep):
        ids = torch.tensor(sorted(keep), device=x[1].device, dtype=torch.long)
        return ids, x[1][ids], [a[ids] for a in x[2]], {}

    orig, vz0 = encode_ref(high[0])
    for t in targets(p):
        z = plans[str(t)]
        q = high[t]
        if i < 2:
            assert prior["q"] == z["q"] and prior["thin"] == z["cores"][z["original"]]
            twin = encode_ref(get("Y")[t])[0]
            sel = [take(x, prior["thin"] + prior["q"]) for x in (orig, twin)]
            replay = []
            for j in (0, 1):
                s = transplant(sel[j], sel[1 - j], z["q"])[0]
                replay.extend([("replay", j, sel[j], {}), ("replay_swap", j, s, {})])
            emit(eng, stream, p, t, q, 1024, replay, i == 0)
        alt = get("single" + str(t))[t]
        assert torch.equal(q["ids"], alt["ids"])
        diff = (q["pv"] != alt["pv"]).reshape(1024, -1).any(1)
        assert set(torch.where(diff)[0].tolist()) == set(z["direct"])
        other, vz1 = encode_ref(alt)
        batch = []
        for level in LEVELS:
            for method in ("q", "r"):
                keep = z["cores"][level] + z[method]
                if level == "none":
                    assert not diff[keep].any()
                sel = [take(x, keep) for x in (orig, other)]
                for j in (0, 1):
                    sw, sh, dose = transplant(sel[j], sel[1 - j], z[method])
                    name = level + "_" + method
                    batch.extend(
                        [
                            (name, j, sel[j], {}),
                            (name + "_swap", j, sw, dict(dose=dose)),
                        ]
                    )
                    if method == "q":
                        batch.append((name + "_sham", j, sh, dict(dose=dose)))
                        if level == "both":
                            direct, sham, doses = transplant(
                                sel[j], sel[1 - j], z["direct"]
                            )
                            batch.extend(
                                [
                                    ("direct_swap", j, direct, dict(dose=doses)),
                                    ("direct_sham", j, sham, dict(dose=doses)),
                                ]
                            )
        assert len(batch) == 44
        buf = StringIO()
        emit(eng, buf, p, t, q, 1024, batch, i == 2 and t == 0)
        outputs = [json.loads(s) for s in buf.getvalue().splitlines()]
        logits, top, prefix = preference(eng, q, batch, p, t)
        assert len(logits) == len(outputs) == 44
        for r, lgt, tok in zip(outputs, logits, top):
            r["xy_logits"] = lgt
            r["prefix"] = prefix
            r["prefix_agrees"] = r["tokens"][: len(prefix)] == prefix
            r["forced_top"] = tok
            stream.write(json.dumps(r) + "\n")
        emit(eng, stream, p, t, q, 1024, [("vz", 0, vz0, {}), ("vz", 1, vz1, {})])
        emit(
            eng, stream, p, t, q, 1024, [("full", 0, orig, {}), ("full", 1, other, {})]
        )
    for side, name in zip((512, 544), PLAIN[1:]):
        low = get("0", side)
        x, y = eng.encode(low[0])
        for t in targets(p):
            alt = get("single" + str(t), side)[t]
            assert torch.equal(alt["ids"], low[t]["ids"])
            a, b = eng.encode(alt)
            emit(
                eng,
                stream,
                p,
                t,
                low[t],
                side,
                [(name, 0, (None, x, y, None), {}), (name, 1, (None, a, b, None), {})],
            )


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    folder = Path(path).resolve()
    if mode == "freeze":
        freeze(folder)
    elif mode == "check":
        print("verified", len(check(folder)))
    else:
        assert mode == "infer" and not (folder / "choices.jsonl").exists()
        check(folder)
        from engine import run

        run(folder, SEED, evaluate)
