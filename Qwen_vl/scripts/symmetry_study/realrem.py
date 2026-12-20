"""Real receipt replication. All positions and question text are label-blind."""

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageOps
import pyarrow.parquet as pq
from study import ROOT, OUT, FONT, save, load, digest, verify
from receipt_position import SOURCE, SHA, N
from remove_neighbors import ranked, PAIRS, CONTEXTS

QUESTION = (
    "What is the total amount printed on this receipt? Answer with the number only."
)
SEED = 2026121819
REFERENCE = ["vz", "full", "rres", "question118"]
RULES = ["top", "one_neighbor", "one_digit", "two_digit", "two_far"]
ARMS = (
    RULES
    + [
        c + "_" + a
        for c in CONTEXTS
        for a in ["AB"] + [k + "_" + s for k in ("rank", "alt") for s in PAIRS]
    ]
    + REFERENCE
)
EXPECTED = N * 2 * len(ARMS)
PROTO = "docs/symmetry_realrem_protocol_20261218.md"


def geometry(box, h):
    left, t, r, b = box
    y = round((t + b) / 2)
    dx, dy = ((6 - left + 16) % 32 - 16, (16 - y) % 32 - 16) if h else (0, 0)
    col = min(31, max(1, (left + dx) // 32))
    row = min(31, max(1, (y + dy + 16) // 32))
    a = (row - 1) * 32 + col - 1
    return dict(
        shift=[dx, dy], cells=[a, a + 32, a + 1, a + 33], near=int(y + dy >= row * 32)
    )


def build(out, write):
    assert digest(SOURCE / "test.parquet") == SHA
    meta = load(SOURCE / "positions.json")
    assert meta["script"] == digest(Path(__file__).with_name("receipt_position.py"))
    records = pq.read_table(SOURCE / "test.parquet", columns=["image"])[
        "image"
    ].to_pylist()
    assert len(records) == N
    pages = []
    for i, record in enumerate(records):
        ocr = SOURCE / f"ocr/{i:03}.json"
        assert digest(ocr) == meta["ocr"][i]
        rec = load(ocr)
        orig = Image.open(io.BytesIO(record["bytes"])).convert("RGB")
        crop = ImageOps.contain(orig, (960, 960), Image.Resampling.BICUBIC)
        assert list(orig.size) == rec["original"] and list(crop.size) == rec["size"]
        p = {k: rec[k] for k in ("page", "original", "size", "box", "offset", "mode")}
        p.update(questions=[QUESTION] * 2, images={})
        for h in range(2):
            info = geometry(p["box"], h)
            im = Image.new("RGB", (1024, 1024), "white")
            pos = tuple(x + y for x, y in zip(p["offset"], info["shift"]))
            assert all(0 <= x <= 1024 - w for x, w in zip(pos, crop.size))
            im.paste(crop, pos)
            path = out / f"images/{i:03}_{h}.png"
            if write:
                im.save(path, compress_level=1)
            else:
                assert im.tobytes() == Image.open(path).tobytes()
            p["images"][str(h)] = dict(
                file=str(path.relative_to(out)), sha256=digest(path), **info
            )
        pages.append(p)
    return pages


def freeze(out):
    (out / "images").mkdir(parents=True)
    pages = build(out, True)
    save(out / "panel.json", pages)
    snap = load(OUT / "symmetry_study/removal_v1/freeze.json")["snapshot"]
    files = {k for k in snap if k.endswith(".py")}
    assert all(digest(ROOT / k) == snap[k] for k in files)
    files.update(
        [
            str(p.resolve().relative_to(ROOT))
            for p in [
                Path(__file__),
                Path(__file__).with_name("receipt_position.py"),
                Path(__file__).with_name("score_realrem.py"),
                Path(__file__).parent.parent / "rres_auto_roi/locator.py",
                SOURCE / "positions.json",
            ]
        ]
    )
    files.update(
        [PROTO, "AGENTS.md", "docs/RESEARCH_CURRENT.md", "docs/SYMMETRY_ROADMAP.md"]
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
            n=N,
            offsets=[],
            expected=EXPECTED,
            snapshot=hashes,
            source=SHA,
            positions=digest(SOURCE / "positions.json"),
            panel_sha256=digest(out / "panel.json"),
            font_sha256=digest(FONT),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        ),
    )
    print("sealed", len(verify(out)), EXPECTED, digest(out / "freeze.json"))


def plan(info, score):
    order = ranked(score)
    a, b, d, e = info["cells"]
    near = info["near"]

    def force(chosen):
        return sorted(
            chosen + [k for k in order if k not in chosen][: 256 - len(chosen)]
        )

    far = [
        k for k in order[256:] if abs(k // 32 - b // 32) + abs(k % 32 - b % 32) >= 8
    ][:2]
    result = dict(
        zip(
            RULES,
            [force(c) for c in ([], [a + 32 * near], [d + 32 * near], [d, e], far)],
        )
    )
    gap = [k for k in order if k not in info["cells"]]
    for context, rank in zip(
        CONTEXTS, (gap, [d, e] + gap, [k for k in order if k not in (a, b)])
    ):
        core = rank[:254]
        result[context + "_AB"] = sorted(core + [a, b])
        for name, start in (("rank", 254), ("alt", 286)):
            pair = dict(zip("ABFG", [a, b, *rank[start : start + 2]]))
            for code in PAIRS:
                result[context + "_" + name + "_" + code] = sorted(
                    core + [pair[c] for c in code]
                )
    assert list(result) == ARMS[:-4] and all(
        len(set(k)) == len(k) == 256 for k in result.values()
    )
    assert result["top"] in [v for k, v in result.items() if k.startswith("free_")]
    return result


def evaluate(eng, out, p, stream):
    from engine import prepare, encode, emit, sparse, torch

    for h in range(2):
        info = p["images"][str(h)]

        def get(side):
            return prepare(eng, out / info["file"], [QUESTION], side)[0]

        q = get(1024)
        v, ds, s, key, pair = encode(eng, q)
        opts = plan(info, s.tolist())
        with (out / "choices.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        page=p["page"],
                        phase=h,
                        score=s.tolist(),
                        selections=opts,
                        vz=pair,
                    )
                )
                + "\n"
            )
        batch = []
        for name, keep in opts.items():
            idx = torch.tensor(keep, device=v.device)
            batch.append((name, 0, (idx, v[idx], [d[idx] for d in ds], {}), {}))
        batch.append(("vz", 0, sparse(v, ds, key, pair), {}))
        emit(eng, stream, p, h, q, 1024, batch, p["page"] == h == 0)
        emit(eng, stream, p, h, q, 1024, [("full", 0, (None, v, ds, None), {})])
        for name, side in (("rres", 512), ("question118", 544)):
            q = get(side)
            v, ds = eng.encode(q)
            emit(eng, stream, p, h, q, side, [(name, 0, (None, v, ds, None), {})])


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    dest = Path(folder).resolve()
    if mode == "freeze":
        freeze(dest)
    else:
        assert (
            digest(SOURCE / "positions.json") == load(dest / "freeze.json")["positions"]
        )
        assert verify(dest) == build(dest, False)
        print("verified", N, EXPECTED, flush=True)
        if mode == "infer":
            assert not (dest / "choices.jsonl").exists()
            from engine import run

            run(dest, SEED, evaluate)
        else:
            assert mode == "check"
