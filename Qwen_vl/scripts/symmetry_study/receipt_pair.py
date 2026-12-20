"""Receipt question routing. The primary selector consumes only redacted-image rankings and OCR points."""

from concurrent.futures import ProcessPoolExecutor
import sys
import subprocess
import json
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from study import ROOT, OUT, FONT, digest, save, load, verify
from pair_pages import BASE, SEED, locate, ocr
from remove_neighbors import ranked

INTAKE = OUT / "symmetry_study/receiptpair_source_v2"
PROTO = "docs/symmetry_receiptpair_protocol_20261218.md"
BLIND = [
    "blind",
    "ask",
    "reverse",
    "split",
    "both",
    "label",
    "joint",
    "locked",
    "locked_reverse",
    "locked_split",
]
CLEAN = ["top", "top_ask", "top_reverse", "top_split"]
ARMS = BLIND + CLEAN + ["vz", "full", "rres", "question118"]
QUESTIONS = [
    [
        "What number is printed on the final TOTAL line of this receipt? Read the printed line, without recalculating. Answer with the number only.",
        "What number is printed on the first SUBTOTAL line of this receipt? Read the printed line, without recalculating. Answer with the number only.",
    ],
    [
        f"In the boxed summary, what number is printed beside {label}? Read the printed line, without recalculating. Answer with the number only."
        for label in ("TOTAL", "SUBTOTAL")
    ],
]


def near(x, y):
    # Two closest grid rows, then six closest columns, alternating rows within each column.
    rows = sorted(range(32), key=lambda i: (abs(32 * i + 16 - y), i))[:2]
    cols = sorted(range(32), key=lambda i: (abs(32 * i + 16 - x), i))[:6]
    return [r * 32 + c for c in cols for r in rows]


def pools(points):
    vals = [near(x, y) for x, y, _, _ in points]
    labels = [near(lx, y) for _, y, lx, _ in points]
    split = list(dict.fromkeys(z for pair in zip(*vals) for z in pair))[:12]
    return vals, labels, split


def fill(rank, chosen):
    chosen = set(chosen)
    picked = sorted(
        [*chosen, *[k for k in rank if k not in chosen][: 256 - len(chosen)]]
    )
    assert len(picked) == len(set(picked)) == 256
    return picked


def masked_plan(score, points):
    rank = ranked(score)
    vals, labels, split = pools(points)
    union = set(vals[0] + vals[1])
    core = [k for k in rank if k not in union][:244]
    result = []
    for q in range(2):
        combine = list(
            dict.fromkeys(k for pair in zip(vals[q], labels[q]) for k in pair)
        )[:12]
        chosen = [[], vals[q], vals[1 - q], split, union, labels[q], combine]
        opts = [fill(rank, c) for c in chosen] + [
            sorted(core + c) for c in (vals[q], vals[1 - q], split)
        ]
        result.append(dict(zip(BLIND, opts, strict=True)))
    return result


def clean_plan(score, points):
    rank = ranked(score)
    vals, _, split = pools(points)
    return [
        dict(
            zip(
                CLEAN,
                [fill(rank, c) for c in ([], vals[q], vals[1 - q], split)],
                strict=True,
            )
        )
        for q in range(2)
    ]


def check_image(item):
    out, p = item
    mask = None
    for key, rec in p["images"].items():
        file = out / rec["file"]
        assert digest(file) == rec["sha256"]
        pic = Image.open(file).convert("RGB")
        assert pic.size == (1024, 1024)
        if key == "mask":
            mask = pic
    assert locate(p["lines"], p["kind"], p["offset"]) == p["points"]
    for box in p["boxes"]:
        if box:
            assert np.array(mask.crop(box)).min() == 255
    base = Image.open(out / p["images"]["0"]["file"]).convert("RGB")
    if not p["kind"]:
        assert p["images"]["0"]["sha256"] == p["source_sha"]
    if "1" in p["images"]:
        alt = Image.open(out / p["images"]["1"]["file"]).convert("RGB")
        expect = base.copy()
        for a, b in zip(p["boxes"], p["boxes"][::-1]):
            x, y, z, w = a
            expect.paste(
                base.crop(b).resize((z - x, w - y), Image.Resampling.BICUBIC), a
            )
            assert base.crop(a).tobytes() != alt.crop(a).tobytes()
        assert expect.tobytes() == alt.tobytes()
    return True


def check(out):
    pages = verify(out)
    with ProcessPoolExecutor(6) as pool:
        assert all(pool.map(check_image, [(out, p) for p in pages]))
    print("verified", len(pages), flush=True)


def freeze(out):
    meta = load(INTAKE / "source.json")
    assert meta["intake"] == digest(INTAKE / "intake.json")
    assert meta["script"] == digest(Path(__file__).with_name("pair_pages.py"))
    pages = load(INTAKE / "intake.json")
    assert len(pages) == 694
    (out / "images").mkdir(parents=True)
    for j, p in enumerate(pages):
        assert (p["kind"], p["source"]) == divmod(j, 347)
        p.update(page=j, questions=QUESTIONS[p["kind"]])
        for r in p["images"].values():
            shutil.copyfile(INTAKE / r["file"], out / r["file"])
    save(out / "panel.json", pages)
    expected = sum(len(p["images"]) - 1 for p in pages) * 2 * len(ARMS)
    ungraded = sum(p["values"][1] is None for p in pages) * len(ARMS)
    snap = load(BASE / "freeze.json")["snapshot"]
    files = {k for k in snap if k.endswith(".py")}
    assert all(digest(ROOT / k) == snap[k] for k in files)
    files.update(
        [
            str((Path(__file__).with_name(n + ".py")).resolve().relative_to(ROOT))
            for n in [
                "pair_pages",
                "receipt_pair",
                "score_receipt_pair",
                "audit_realrem",
            ]
        ]
    )
    files.update(
        [
            PROTO,
            "AGENTS.md",
            "docs/RESEARCH_CURRENT.md",
            "docs/SYMMETRY_ROADMAP.md",
            str((INTAKE / "source.json").relative_to(ROOT)),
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
            expected=expected - ungraded,
            ungraded=ungraded,
            snapshot=hashes,
            source=ocr.SHA,
            intake=meta["intake"],
            panel_sha256=digest(out / "panel.json"),
            font_sha256=digest(FONT),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        ),
    )
    print(
        "sealed",
        len(verify(out)),
        expected - ungraded,
        ungraded,
        digest(out / "freeze.json"),
    )


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, encode_vz, sparse, emit, torch

    prompts = p["questions"]
    j = p["page"]
    masked = prepare(eng, out / p["images"]["mask"]["file"], prompts[:1], 1024)[0]
    score = encode_vz(eng, masked)[2].tolist()
    locked = masked_plan(score, p["points"])
    for phase in range(len(p["images"]) - 1):
        file = out / p["images"][str(phase)]["file"]
        batch = prepare(eng, file, prompts, 1024)
        v, ds, s, key, pair = encode(eng, batch[0])
        clean = clean_plan(s.tolist(), p["points"])
        plans = [locked[q] | clean[q] for q in range(2)]
        with (out / "choices.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        page=j,
                        phase=phase,
                        mask=score,
                        clean=s.tolist(),
                        plans=plans,
                        vz=pair,
                    )
                )
                + "\n"
            )
        with (out / "ungraded.jsonl").open("a") as ungraded:
            streams = [stream, stream if p["values"][1] is not None else ungraded]
            for q, prep in enumerate(batch):
                items = []
                for name, keep in plans[q].items():
                    idx = torch.tensor(keep, device=v.device)
                    items.append(
                        (name, phase, (idx, v[idx], [d[idx] for d in ds], {}), {})
                    )
                items.append(("vz", phase, sparse(v, ds, key, pair), {}))
                emit(eng, streams[q], p, q, prep, 1024, items, j == phase == q == 0)
                emit(
                    eng,
                    streams[q],
                    p,
                    q,
                    prep,
                    1024,
                    [("full", phase, (None, v, ds, None), {})],
                )
            for name, side in (("rres", 512), ("question118", 544)):
                low = prepare(eng, file, prompts, side)
                u, aux = eng.encode(low[0])
                for q, prep in enumerate(low):
                    emit(
                        eng,
                        streams[q],
                        p,
                        q,
                        prep,
                        side,
                        [(name, phase, (None, u, aux, None), {})],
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
                (dest / k).exists()
                for k in ["choices.jsonl", "ungraded.jsonl", "predictions.jsonl"]
            )
            from engine import run

            run(dest, SEED, evaluate)
        else:
            assert mode == "check"
