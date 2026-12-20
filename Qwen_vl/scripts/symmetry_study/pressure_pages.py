"""Nested receipt panels with 16 shuffled field slots and disjoint two-way swaps."""

from pathlib import Path
import random
import sys
import re
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from collections import Counter
from PIL import Image, ImageDraw, ImageFont
from study import OUT, save, digest, verify
from pair_pages import FONTS, recognize, ocr

BASE = OUT / "symmetry_study/receiptpair_v1"
SEED = 2026121822
N = 347
COUNTS = (2, 4, 8, 16)
LABELS = "Rent Food Fuel Travel Hotel Books Phone Water Music Office Parking Lunch Dinner Coffee Tickets Tools".split()
QUESTION = (
    "What number is printed next to {} in the boxed table? Answer with the number only."
)


def assign(lines, boxes, names):
    # No reading order hint from annotation indices. Match only the OCR output.
    words = {tuple(box): s for box, s, _ in lines}
    pairs = []
    for i, name in enumerate(names):
        for j, box in enumerate(boxes):
            text = re.sub("[^a-z]", "", words.get(tuple(box), "").lower())
            sim = SequenceMatcher(None, name.lower(), text).ratio()
            pairs.append((-sim, name, j, i))
    used = set()
    chosen = [None] * len(names)
    for neg, _, j, i in sorted(pairs):
        if chosen[i] is None and j not in used:
            chosen[i] = dict(
                center=[boxes[j][0] + 261, (boxes[j][1] + boxes[j][3]) // 2],
                score=-neg,
                ocr=words.get(tuple(boxes[j]), ""),
            )
            used.add(j)
    return chosen


def spec(i):
    rng = random.Random(SEED + i)
    labels = rng.sample(LABELS, 16)
    slots = rng.sample(range(16), 16)
    cents = rng.sample(range(10000, 100000), 16)
    prices = [f"{v // 100}.{v % 100:02}" for v in cents]
    step = rng.choice([38, 42, 46, 50])
    x = rng.randrange(272, 403)
    y = rng.randrange(80, 924 - step * 16)
    size = rng.choice([15, 17, 19, 21])
    return labels, slots, prices, step, x, y, size


def make(args):
    dest, old = args
    i = old["source"]
    assert old["kind"] == 0
    labels, slots, prices, step, x, y, size = spec(i)
    font = ImageFont.truetype(str(FONTS[i % 4]), size)
    sources = []
    for key in ("0", "mask"):
        r = old["images"][key]
        path = BASE / r["file"]
        assert digest(path) == r["sha256"]
        base = Image.open(path).convert("RGB")
        ImageDraw.Draw(base).rectangle(
            (x, y, x + 336, y + 16 * step + 8), fill="white", outline="#262626", width=2
        )
        sources.append(base)
    rects = []
    words = []
    records = []
    for a in range(16):
        cy = y + 4 + step // 2 + slots[a] * step
        for pic in sources:
            ImageDraw.Draw(pic).text(
                (x + 16, cy), labels[a], font=font, fill="#191919", anchor="lm"
            )
        words.append(
            [x + 16, cy - 13, x + 16 + int(font.getlength(labels[a]) + 0.99), cy + 13]
        )
        rects.append([x + 236, cy - 13, x + 318, cy + 13])
        n = a + 1
        if n not in COUNTS:
            continue
        bare, mask = sources
        version = bare.copy()
        d = ImageDraw.Draw(version)
        for price, (left, t, right, b) in zip(prices, rects):
            assert font.getlength(price) < 80
            d.text(
                ((left + right) // 2, (t + b) // 2),
                price,
                anchor="mm",
                fill="#191919",
                font=font,
            )
        swap = version.copy()
        for q, box in enumerate(rects):
            swap.paste(version.crop(rects[q ^ 1]), box)
        files = {}
        for key, pic in (("mask", mask), ("0", version), ("1", swap)):
            f = f"images/{i:03}_{n:02}_{key}.png"
            pic.save(dest / f, compress_level=1)
            files[key] = dict(file=f, sha256=digest(dest / f))
        boxes = sorted(words, key=lambda box: box[1])
        lines = recognize(mask, boxes)
        points = assign(lines, boxes, labels[:n])
        records.append(
            dict(
                page=4 * i + COUNTS.index(n),
                source=i,
                n=n,
                labels=labels[:n],
                questions=[QUESTION.format(name) for name in labels[:n]],
                values=prices[:n],
                slots=slots[:n],
                size=size,
                step=step,
                offset=[x, y],
                boxes=rects.copy(),
                words=boxes,
                lines=lines,
                points=points,
                images=files,
                source_sha=old["source_sha"],
            )
        )
    return records


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    (dest / "images").mkdir(parents=True)
    parents = verify(BASE)[:N]
    assert len(parents) == N
    with ProcessPoolExecutor(6, initializer=ocr.init) as pool:
        rows = [
            p for batch in pool.map(make, [(dest, p) for p in parents]) for p in batch
        ]
    save(dest / "intake.json", rows)
    save(
        dest / "source.json",
        dict(
            script=digest(Path(__file__)),
            intake=digest(dest / "intake.json"),
            font=[digest(f) for f in FONTS],
            ocr=digest(ocr.REC),
            base=digest(BASE / "freeze.json"),
        ),
    )
    print(
        len(rows),
        Counter(
            (
                r["n"],
                all(
                    pt["center"][1] == (box[1] + box[3]) // 2
                    for pt, box in zip(r["points"], r["boxes"])
                ),
            )
            for r in rows
        ),
    )
