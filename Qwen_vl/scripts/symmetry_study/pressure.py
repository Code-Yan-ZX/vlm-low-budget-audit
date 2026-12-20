"""Factorial pressure test. The masked plans accept only locations and blind visual ranks."""

import json
import subprocess
import sys
import shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from study import ROOT, OUT, FONT, load, save, verify, digest
from pressure_pages import BASE, N, SEED, COUNTS, LABELS, QUESTION, assign, spec
from receipt_pair import near
from remove_neighbors import ranked

SRC = OUT / "symmetry_study/pressure_source_v1"
BUDGET = (64, 128, 256)
MASK = ("ask", "wrong", "split", "cover", "compact", "focus")
CLEAN = ("top", "top_ask", "top_cover")
RULES = MASK + CLEAN
REF = {f"native{k * k}": 32 * k for k in (8, 9, 11, 12, 16, 17, 32)}
ARMS = [f"{rule}_{k}" for k in BUDGET for rule in RULES] + list(REF)
EXPECTED = N * sum(COUNTS) * 2 * len(ARMS)
PROTO = "docs/symmetry_pressure_protocol_20261218.md"


def unique(seq):
    return list(dict.fromkeys(seq))


def balanced(groups):
    return unique(k for column in zip(*groups, strict=True) for k in column)


def area_order(x, y, w, h):
    def weight(i):
        a, b = 32 * (i % 32), 32 * (i // 32)
        return max(0, min(x + w, a + 32) - max(x - w, a)) * max(
            0, min(y + h, b + 32) - max(y - h, b)
        )

    return sorted(near(x, y), key=lambda i: -weight(i))


def geometry(points):
    value = [near(*pt["center"]) for pt in points]
    order = sorted(range(len(value)), key=lambda q: points[q]["center"][1])
    all_values = balanced([value[j] for j in order])
    combo = []
    for j in order:
        x, y = points[j]["center"]
        num = area_order(x, y, 34, 9)
        label = area_order(x - 232, y, 29, 9)
        combo.append(num[:3] + label[:1] + num[3:6] + label[1:4])
    return value, all_values, balanced(combo)


def plan(points, masked, clean):
    value, cover, compact = geometry(points)
    rank = ranked(masked)
    natural = ranked(clean)
    # Repeated slots count once. All budgets are prefixes of the same preference order.
    fixed = {
        "split": unique(cover[:12] + rank),
        "cover": unique(cover + rank),
        "compact": unique(compact + rank),
        "top": natural,
        "top_cover": unique(cover + natural),
    }
    result = []
    for q, v in enumerate(value):
        options = dict(
            fixed,
            ask=unique(v + rank),
            wrong=unique(value[q ^ 1] + rank),
            focus=unique(v + fixed["compact"]),
            top_ask=unique(v + natural),
        )
        result.append(
            {f"{name}_{k}": sorted(options[name][:k]) for k in BUDGET for name in RULES}
        )
    return result


def verify_source(args):
    out, batch = args
    i = batch[0]["source"]
    labels, slots, prices, step, x, y, size = spec(i)
    prev = None
    for j, p in enumerate(batch):
        n = COUNTS[j]
        assert p["page"] == 4 * i + j and p["n"] == n and p["source"] == i
        assert (
            p["labels"] == labels[:n]
            and p["values"] == prices[:n]
            and p["slots"] == slots[:n]
        )
        assert p["questions"] == [QUESTION.format(a) for a in labels[:n]]
        assert p["points"] == assign(p["lines"], p["words"], p["labels"])
        pics = {}
        for key, r in p["images"].items():
            path = out / r["file"]
            assert digest(path) == r["sha256"]
            pics[key] = Image.open(path).convert("RGB")
            assert pics[key].size == (1024, 1024)
        expected = pics["0"].copy()
        for q, box in enumerate(p["boxes"]):
            assert np.asarray(pics["mask"].crop(box)).min() == 255
            assert pics["0"].crop(box).tobytes() != pics["1"].crop(box).tobytes()
            expected.paste(pics["0"].crop(p["boxes"][q ^ 1]), box)
        assert expected.tobytes() == pics["1"].tobytes()
        if prev:
            for key in pics:
                restore = pics[key].copy()
                for s in slots[n // 2 : n]:
                    top = y + 4 + step * s
                    area = (x + 2, top, x + 334, top + step)
                    restore.paste(prev[key].crop(area), area)
                assert restore.tobytes() == prev[key].tobytes()
        prev = pics
    return True


def check(out):
    pages = verify(out)
    with ProcessPoolExecutor(6) as pool:
        assert all(
            pool.map(
                verify_source,
                [(out, pages[i : i + 4]) for i in range(0, len(pages), 4)],
            )
        )
    print("checked", len(pages), EXPECTED, flush=True)


def freeze(out):
    meta = load(SRC / "source.json")
    assert meta["intake"] == digest(SRC / "intake.json") and meta["script"] == digest(
        Path(__file__).with_name("pressure_pages.py")
    )
    pages = load(SRC / "intake.json")
    assert len(pages) == N * 4
    (out / "images").mkdir(parents=True)
    for p in pages:
        for r in p["images"].values():
            shutil.copyfile(SRC / r["file"], out / r["file"])
    save(out / "panel.json", pages)
    prior = load(BASE / "freeze.json")["snapshot"]
    files = {k for k in prior if k.endswith(".py")}
    assert all(digest(ROOT / k) == prior[k] for k in files)
    files.update(
        str(Path(__file__).with_name(n + ".py").resolve().relative_to(ROOT))
        for n in ["pressure_pages", "pressure", "score_pressure"]
    )
    files.update(
        [
            PROTO,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
            str((SRC / "source.json").relative_to(ROOT)),
        ]
    )
    hashes = {}
    for k in sorted(files):
        dst = out / "snapshot" / k
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / k, dst)
        hashes[k] = digest(dst)
    save(
        out / "freeze.json",
        dict(
            seed=SEED,
            n=len(pages),
            offsets=[],
            expected=EXPECTED,
            snapshot=hashes,
            intake=meta["intake"],
            panel_sha256=digest(out / "panel.json"),
            font_sha256=digest(FONT),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        ),
    )
    print("sealed", len(verify(out)), EXPECTED, digest(out / "freeze.json"), flush=True)


def decode_batch(eng, prep, ids, v, ds, keeps):
    """Different questions of the same length, same raster. Keep original positions."""
    from engine import torch

    first, last = prep["img_start"], prep["img_end"]
    batch, k = keeps.shape
    n = ids.size(1)
    assert ids.shape[0] == batch and last - first == v.size(0)
    fullpos = eng.positions_full(prep)[0][:, 0, :]
    start = int(fullpos.max()) + 1
    seq = torch.cat(
        [
            torch.arange(first, device=v.device).expand(batch, -1),
            first + keeps,
            torch.arange(last, n, device=v.device).expand(batch, -1),
        ],
        1,
    )
    pos = fullpos[:, seq]
    embeds = eng.inner.get_input_embeddings()(ids.gather(1, seq))
    embeds[:, first : first + k] = v[keeps]
    mask = (seq >= first) & (seq < last)
    deep = [d[keeps.reshape(-1)] for d in ds]
    assert pos.shape == (3, batch, seq.size(1)) and len(deep) == 3
    pred = eng.text(
        inputs_embeds=embeds,
        attention_mask=ids.new_ones(seq.shape),
        position_ids=pos,
        visual_pos_masks=mask,
        deepstack_visual_embeds=deep,
        use_cache=True,
    )
    results = [[] for _ in range(batch)]
    done = set()
    length = seq.shape[1]
    for step in range(24):
        tok = eng.model.lm_head(pred.last_hidden_state[:, -1:]).argmax(-1)
        for j, z in enumerate(tok[:, 0].tolist()):
            if z in eng.eos_ids:
                done.add(j)
            if j not in done:
                results[j].append(z)
        if len(done) == batch or step == 23:
            break
        cp = torch.tensor([length + step], device=v.device)
        pred = eng.text(
            input_ids=tok,
            attention_mask=ids.new_ones(batch, length + step + 1),
            position_ids=ids.new_full((3, batch, 1), start + step),
            cache_position=cp,
            past_key_values=pred.past_key_values,
            use_cache=True,
        )
    return [
        dict(
            tokens=ts,
            prediction=eng.tok.decode(
                ts, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            decode_start=start,
            n_vis=k,
            ds_lengths=[k] * 3,
            truncated=len(ts) == 24,
        )
        for ts in results
    ]


TEMPLATES = {}


def templates(eng, file, side):
    from engine import prepare, torch

    if side not in TEMPLATES:
        group = prepare(eng, file, [QUESTION.format(s) for s in LABELS], side)
        ids = torch.cat([x["ids"] for x in group])
        assert ((ids != ids[0]).any(0)).sum().item() == 1
        assert all(
            torch.equal(eng.positions_full(group[0])[0], eng.positions_full(t)[0])
            for t in group
        )
        TEMPLATES[side] = ids
    return TEMPLATES[side]


def evaluate(eng, out, p, stream):
    from engine import prepare, encode_vz, torch
    from inference import decode

    j = p["page"]
    mask = prepare(eng, out / p["images"]["mask"]["file"], p["questions"][:1], 1024)[0]
    masked = encode_vz(eng, mask)[2].tolist()
    for h in (0, 1):
        file = out / p["images"][str(h)]["file"]

        def get(side):
            prep = prepare(eng, file, p["questions"][:1], side)[0]
            ids = templates(eng, file, side)[[LABELS.index(s) for s in p["labels"]]]
            assert torch.equal(ids[:1], prep["ids"])
            return prep, ids

        def answer(side, prep, ids, v, ds, requests):
            unique_jobs = {}
            for q, name, sel in requests:
                unique_jobs.setdefault((q, tuple(sel)), []).append(name)
            jobs = list(unique_jobs)
            limit = min(64, max(1, 12500 // (len(jobs[0][1]) + 64)))
            for begin in range(0, len(jobs), limit):
                part = jobs[begin : begin + limit]
                keeps = torch.tensor([k for q, k in part], device=v.device)
                batch_ids = ids[[q for q, k in part]]
                rows = decode_batch(eng, prep, batch_ids, v, ds, keeps)
                if j == h == begin == 0:
                    for m in (0, len(part) - 1):
                        keep = keeps[m]
                        sel = (keep, v[keep], [d[keep] for d in ds], {})
                        single = decode(
                            eng, dict(prep, ids=batch_ids[m : m + 1]), [sel]
                        )[0]
                        assert (
                            single["tokens"] == rows[m]["tokens"]
                            and single["decode_start"] == rows[m]["decode_start"]
                        )
                    print("singleton", side, len(part[0][1]), "ok", flush=True)
                for (q, k), row in zip(part, rows):
                    for a in unique_jobs[q, k]:
                        stream.write(
                            json.dumps(
                                dict(
                                    page=j,
                                    target=q,
                                    dy=h,
                                    arm=a,
                                    side=side,
                                    question=p["questions"][q],
                                    **row,
                                )
                            )
                            + "\n"
                        )
            stream.flush()

        prep, ids = get(1024)
        v, ds, s, _ = encode_vz(eng, prep)
        opts = plan(p["points"], masked, s.tolist())
        with (out / "choices.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(page=j, phase=h, masked=masked, clean=s.tolist(), plans=opts)
                )
                + "\n"
            )
        for k in BUDGET:
            answer(
                1024,
                prep,
                ids,
                v,
                ds,
                [
                    (q, f"{a}_{k}", o[f"{a}_{k}"])
                    for q, o in enumerate(opts)
                    for a in RULES
                ],
            )
        for a, side in reversed(REF.items()):
            if side != 1024:
                prep, ids = get(side)
                v, ds = eng.encode(prep)
            answer(
                side,
                prep,
                ids,
                v,
                ds,
                [(q, a, range(v.shape[0])) for q in range(p["n"])],
            )


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    dest = Path(folder).resolve()
    if mode == "freeze":
        freeze(dest)
    else:
        check(dest)
        if mode == "infer":
            assert not any(
                (dest / k).exists() for k in ["choices.jsonl", "predictions.jsonl"]
            )
            from engine import run

            run(dest, SEED, evaluate)
        else:
            assert mode == "check"
