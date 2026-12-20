"""Frozen half-synthetic phase sweep. All selectors take only masked centers."""

import hashlib
import json
import sys
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from PIL import Image
from study import ROOT, OUT, FONT, save, load, digest, verify
from pressure import balanced, unique, geometry, templates, decode_batch
from pressure_pages import BASE, N, FONTS, LABELS, assign, ocr
from riskphase_pages import SEED, SHIFTS, spec, design, shift

SRC = OUT / "symmetry_study/riskphase_source_v1"
PRIOR = OUT / "symmetry_study/pressure_order_v1"
ARMS = ("gate", "floor", "allrisk", "fixed", "own", "other", "native64", "native81")
EXPECTED = N * len(SHIFTS) * 16 * 2 * len(ARMS)
PROTO = "docs/symmetry_riskphase_protocol_20261219.md"


def selections(points, d):
    pts = [dict(center=(p["center"][0], p["center"][1] + d)) for p in points]
    ys = [p["center"][1] for p in pts]
    order = sorted(range(16), key=ys.__getitem__)
    risk = [j for j in order if (ys[j] - 9) // 32 != (ys[j] + 8) // 32]
    assert len(risk) in (8, 9)
    local = [geometry([p])[2] for p in pts]
    assert all(len(v) == 10 for v in local)
    combo = balanced([local[j] for j in order])
    assert len(combo) >= 64

    def keep(priority):
        return tuple(sorted(unique(priority + combo)[:64]))

    fixed = keep([])
    allrisk = keep(balanced([local[j] for j in risk]))

    def take(which, indices):
        return balanced([[local[j][k] for k in indices] for j in which])

    floor = keep(take(order, [0, 1, 3]) + take(risk, [2, 7, 4, 5, 6, 8, 9]))
    own = [keep(row) for row in local]
    other = {j: risk[(k + len(risk) // 2) % len(risk)] for k, j in enumerate(risk)}
    return [
        dict(
            fixed=fixed,
            allrisk=allrisk,
            floor=floor,
            own=own[q],
            gate=own[q] if q in risk else fixed,
            other=own[other[q]] if q in risk else fixed,
        )
        for q in range(16)
    ]


def signature(plans):
    return hashlib.sha256(json.dumps(plans, separators=(",", ":")).encode()).hexdigest()


def jobs(plans):
    todo = {}
    for q, plan in enumerate(plans):
        for arm, sel in plan.items():
            todo.setdefault((q, sel), []).append(arm)
    return todo


def check_source(p):
    i = p["source"]
    assert all(p[k] == v for k, v in spec(i, design()[i]).items())
    assert p["points"] == assign(p["lines"], p["words"], p["labels"])
    pics = {}
    for name, r in p["images"].items():
        path = SRC / r["file"]
        assert digest(path) == r["sha256"]
        img = Image.open(path).convert("RGB")
        assert img.size == (1024, 1024)
        for d in (-16, 15):
            assert shift(shift(img, d), -d).tobytes() == img.tobytes()
        pics[name] = img
    base = pics["0"]
    swap = base.copy()
    for q, b in enumerate(p["boxes"]):
        assert pics["mask"].crop(b).getextrema() == ((255, 255),) * 3
        assert base.crop(b).tobytes() != pics["1"].crop(b).tobytes()
        swap.paste(base.crop(p["boxes"][q ^ 1]), b)
    assert swap.tobytes() == pics["1"].tobytes()
    info = []
    for d in SHIFTS:
        plans = selections(p["points"], d)
        pts = [
            dict(center=[pt["center"][0], pt["center"][1] + d]) for pt in p["points"]
        ]
        assert tuple(sorted(geometry(pts)[2][:64])) == plans[0]["fixed"]
        tasks = jobs(plans)
        assert all(
            len(set(s)) == len(s) == 64 and 0 <= s[0] <= s[-1] < 1024 for q, s in tasks
        )
        info.append(dict(sha256=signature(plans), decodes=len(tasks) + 32))
    return dict(p, plans=info)


def freeze(out):
    meta = load(SRC / "source.json")
    assert meta == dict(
        script=digest(Path(__file__).with_name("riskphase_pages.py")),
        base=digest(BASE / "freeze.json"),
        intake=digest(SRC / "intake.json"),
        font=[digest(f) for f in FONTS],
        ocr=digest(ocr.REC),
    )
    parents = verify(BASE)[:N]
    intake = load(SRC / "intake.json")
    assert len(intake) == N and all(
        p["source_sha"] == parents[i]["source_sha"] for i, p in enumerate(intake)
    )
    with ProcessPoolExecutor(6) as pool:
        pages = list(pool.map(check_source, intake))
    out.mkdir(parents=True)
    shutil.copytree(SRC / "images", out / "images")
    save(out / "panel.json", pages)
    prior = load(PRIOR / "freeze.json")["snapshot"]
    files = {k for k in prior if k.endswith(".py")}
    assert all(digest(ROOT / k) == prior[k] for k in files)
    files.update(
        [
            str(Path(__file__).with_name(n + ".py").resolve().relative_to(ROOT))
            for n in ("riskphase", "riskphase_pages", "score_riskphase")
        ]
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
            n=N,
            seed=SEED,
            expected=EXPECTED,
            arms=ARMS,
            offsets=[],
            shifts=SHIFTS,
            snapshot=hashes,
            panel_sha256=digest(out / "panel.json"),
            font_sha256=digest(FONT),
            head=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            decodes=2 * sum(r["decodes"] for p in pages for r in p["plans"]),
        ),
    )
    print("sealed", len(verify(out)), EXPECTED, digest(out / "freeze.json"), flush=True)


def evaluate(eng, out, p, stream):
    from engine import prepare, torch
    from inference import decode

    i = p["page"]
    pics = []
    for h in (0, 1):
        r = p["images"][str(h)]
        path = out / r["file"]
        assert digest(path) == r["sha256"]
        pics.append(Image.open(path).convert("RGB"))
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        file = Path(tmp) / "page.png"
        for t, d in enumerate(SHIFTS):
            plans = selections(p["points"], d)
            assert signature(plans) == p["plans"][t]["sha256"]
            tasks = jobs(plans)
            for h, base in enumerate(pics):
                im = shift(base, d)
                assert shift(im, -d).tobytes() == base.tobytes()
                im.save(file, compress_level=0)
                for side in (1024, 256, 288):
                    prep = prepare(eng, file, p["questions"][:1], side)[0]
                    ids = templates(eng, file, side)[
                        [LABELS.index(s) for s in p["labels"]]
                    ]
                    assert torch.equal(ids[:1], prep["ids"])
                    v, ds = eng.encode(prep)
                    assert (
                        v.shape[0] == (side // 32) ** 2
                        and len(ds) == 3
                        and all(x.shape == v.shape for x in ds)
                    )
                    todo = (
                        tasks
                        if side == 1024
                        else {
                            (q, tuple(range(v.size(0)))): [f"native{v.size(0)}"]
                            for q in range(16)
                        }
                    )
                    keeps = torch.tensor([s for q, s in todo], device=v.device)
                    batch_ids = ids[[q for q, s in todo]]
                    ans = decode_batch(eng, prep, batch_ids, v, ds, keeps)
                    if i == t == h == 0:
                        for m in (0, len(todo) - 1):
                            k = keeps[m]
                            sel = (k, v[k], [z[k] for z in ds], {})
                            one = decode(
                                eng, dict(prep, ids=batch_ids[m : m + 1]), [sel]
                            )[0]
                            assert one["decode_start"] == ans[m]["decode_start"]
                            print(
                                "singleton",
                                side,
                                m,
                                one["tokens"] == ans[m]["tokens"],
                                flush=True,
                            )
                    for (q, s), r in zip(todo, ans, strict=True):
                        for arm in todo[q, s]:
                            stream.write(
                                json.dumps(
                                    dict(
                                        page=32 * i + t,
                                        target=q,
                                        dy=h,
                                        arm=arm,
                                        side=side,
                                        question=p["questions"][q],
                                        **r,
                                    ),
                                    separators=(",", ":"),
                                )
                                + "\n"
                            )
                stream.flush()
            if (t + 1) % 8 == 0:
                print("phase", i, t + 1, flush=True)


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    dest = Path(folder).resolve()
    if mode == "freeze":
        freeze(dest)
    else:
        assert mode == "infer"
        from engine import run

        run(dest, SEED, evaluate)
