"""A new table per parent. Render once and shift the complete raster losslessly."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import random
import sys
from PIL import Image, ImageDraw, ImageFont
from study import save, verify, digest
from pressure_pages import BASE, N, FONTS, LABELS, QUESTION, assign, ocr, recognize

SEED = 2026121907
SHIFTS = tuple(range(-16, 16))


def design():
    rng = random.Random(SEED)
    styles = [
        (font, size, step)
        for font in range(4)
        for size in (15, 17, 19, 21)
        for step in (38, 42, 46, 50)
    ]
    blocks = []
    while len(blocks) < N:
        blocks.extend(rng.sample(styles, len(styles)))
    return blocks[:N]


def spec(i, style):
    font, size, step = style
    rng = random.Random(SEED * 1000 + i)
    labels = rng.sample(LABELS, 16)
    slots = rng.sample(range(16), 16)
    prices = [f"{n // 100}.{n % 100:02}" for n in rng.sample(range(10000, 100000), 16)]
    x = rng.randrange(272, 403)
    y = rng.randrange(80, 924 - step * 16)
    return dict(
        page=i,
        source=i,
        n=16,
        font=font,
        size=size,
        step=step,
        slots=slots,
        offset=[x, y],
        labels=labels,
        values=prices,
        questions=[QUESTION.format(s) for s in labels],
    )


def shift(img, d):
    shifted = Image.new("RGB", img.size, "white")
    shifted.paste(img, (0, d))
    return shifted


def make(args):
    out, old, style = args
    i = old["source"]
    assert old["kind"] == 0
    p = spec(i, style)
    font = ImageFont.truetype(str(FONTS[p["font"]]), p["size"])
    x, y = p["offset"]
    step = p["step"]
    pics = {}
    for key in ("0", "mask"):
        r = old["images"][key]
        path = BASE / r["file"]
        assert digest(path) == r["sha256"]
        img = Image.open(path).convert("RGB")
        assert img.size == (1024, 1024)
        ImageDraw.Draw(img).rectangle(
            (x, y, x + 336, y + 16 * step + 8), fill="white", outline="#262626", width=2
        )
        pics[key] = img
    words = []
    boxes = []
    for label, slot, price in zip(p["labels"], p["slots"], p["values"], strict=True):
        cy = y + 4 + step // 2 + slot * step
        for pic in pics.values():
            ImageDraw.Draw(pic).text(
                (x + 16, cy), label, font=font, fill="#191919", anchor="lm"
            )
        words.append(
            [x + 16, cy - 13, x + 16 + int(font.getlength(label) + 0.99), cy + 13]
        )
        box = [x + 236, cy - 13, x + 318, cy + 13]
        boxes.append(box)
        assert font.getlength(price) < 80
        ImageDraw.Draw(pics["0"]).text(
            (x + 277, cy), price, font=font, fill="#191919", anchor="mm"
        )
    words.sort(key=lambda b: b[1])
    lines = recognize(pics["mask"], words)
    points = assign(lines, words, p["labels"])
    pics["1"] = pics["0"].copy()
    for q, box in enumerate(boxes):
        pics["1"].paste(pics["0"].crop(boxes[q ^ 1]), box)
    files = {}
    for key, pic in pics.items():
        name = f"images/{i:03}_{key}.png"
        pic.save(out / name, compress_level=1)
        files[key] = dict(file=name, sha256=digest(out / name))
    return dict(
        p,
        source_sha=old["source_sha"],
        points=points,
        boxes=boxes,
        words=words,
        lines=lines,
        images=files,
    )


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    parents = verify(BASE)[:N]
    assert [p["source"] for p in parents] == list(range(N))
    (dest / "images").mkdir(parents=True)
    with ProcessPoolExecutor(5, initializer=ocr.init) as pool:
        pages = list(
            pool.map(
                make, [(dest, p, s) for p, s in zip(parents, design(), strict=True)]
            )
        )
    save(dest / "intake.json", pages)
    save(
        dest / "source.json",
        dict(
            script=digest(Path(__file__)),
            base=digest(BASE / "freeze.json"),
            intake=digest(dest / "intake.json"),
            font=[digest(f) for f in FONTS],
            ocr=digest(ocr.REC),
        ),
    )
    print(
        len(pages),
        len(set(p["source_sha"] for p in pages)),
        sum(
            pt["center"][1] != box[1] + 13
            for p in pages
            for pt, box in zip(p["points"], p["boxes"])
        ),
    )
