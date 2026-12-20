"""Build natural and controlled panels. Only redacted label crops reach the position reader."""

import math
import random
import re
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
import receipt_position as ocr
from study import OUT, digest, save, verify
from score_realrem import money

BASE = OUT / "symmetry_study/realrem_v1"
SEED = 2026121821
FONTS = [
    Path("/usr/share/fonts/truetype") / s
    for s in (
        "dejavu/DejaVuSansMono.ttf",
        "liberation2/LiberationMono-Regular.ttf",
        "dejavu/DejaVuSans.ttf",
        "liberation2/LiberationSans-Regular.ttf",
    )
]
# Printed value box indices, total then first subtotal, inspected against line transcription.
ANNOTATIONS = """2:62:54 5:34:30 9:84:47 12:86:29 13:43:40 15:62:59 16:32:26 17:34:28 22:32:30 23:56:53 24:45:39 37:34:25 42:34:23 46:34:23
47:63:57 48:51:45 49:35:27 50:34:24 52:19:15 53:26:24 56:26:24 57:26:24 58:69:65 60:26:24 77:40:32 78:44:36 79:61:53 80:34:26 88:45:37 89:35:29 91:47:33 92:32:24 93:46:39 107:31:21 112:35:31 115:51:47 117:13:11 118:37:33 123:32:22 124:41:37 128:98:94 129:26:23 130:34:28
140:22:18 141:39:33 143:31:25 144:16:12 145:28:24 148:38:28 149:35:29 151:26:22 152:32:22 155:46:40 157:33:29 159:34:30 161:38:31 164:32:26 165:28:24 169:49:47 171:39:34 177:23:17 182:46:33 184:28:22 187:20:18 188:33:27 189:21:17 233:-1:14 245:18:16 252:42:36 255:36:28 256:47:41 258:34:27 259:34:32 261:19:17 263:19:15 265:50:44 266:31:30 267:94:88 269:35:33 273:31:27 278:35:27 287:33:27 301:35:29 304:100:98 306:25:22 310:88:86 317:45:36 318:25:22 319:49:44 324:49:46 329:42:38 330:33:31 337:106:91 342:33:29"""
PAIRS = {i: [a, b] for i, a, b in (map(int, s.split(":")) for s in ANNOTATIONS.split())}


def rect(p, poly):
    x, y = poly
    x0, y0 = p["offset"]
    sx, sy = np.array(p["size"]) / p["original"]
    return [
        math.floor(min(x) * sx) + x0,
        math.floor(min(y) * sy) + y0,
        math.ceil(max(x) * sx) + x0,
        math.ceil(max(y) * sy) + y0,
    ]


def natural(p, obj, im):
    i = p["page"]
    spans = [rect(p, b) for b in obj["bbox"]]
    trans = obj["text"]
    chosen = PAIRS.get(i, [-1, -1])
    values = [
        trans[k] if k >= 0 else obj["entities"]["total"] if j == 0 else None
        for j, k in enumerate(chosen)
    ]
    assert all(s is None or money(s) is not None for s in values)
    boxes = [spans[k].copy() if k >= 0 else None for k in chosen]
    if i == 9:
        boxes[1][0] = 606
    # Neither the detection crop list nor the visual ranking image contains annotated numbers.
    mask = Image.new("RGB", im.size, "white")
    words = []
    for box, s in zip(spans, trans):
        if re.search("[A-Za-z]", s) and not re.search(r"\d", s):
            mask.paste(im.crop(box), box)
            words.append(box)
    for box, s in zip(spans, trans):
        if re.search(r"\d", s):
            mask.paste("white", box)
    for box in boxes:
        if box:
            mask.paste("white", box)
    images = [im]
    if values[1] and money(values[0]) != money(values[1]):
        assert all(boxes)
        v = im.copy()
        for dest, src in zip(boxes, boxes[::-1]):
            x, y, r, b = dest
            v.paste(im.crop(src).resize((r - x, b - y), Image.Resampling.BICUBIC), dest)
        images.append(v)
    return images, mask, words, values, boxes


def controlled(i, base, im):
    rng = random.Random(SEED + i)
    size = rng.choice([15, 17, 19, 21])
    font = ImageFont.truetype(str(FONTS[i % 4]), size)
    gap = rng.choice([32, 40, 48, 56])
    left = rng.randrange(280, 379)
    top = rng.randrange(358, 743)
    width = 360
    order = [0, 1, 2, 3]
    rng.shuffle(order)
    vals = [f"{x // 100}.{x % 100:02d}" for x in rng.sample(range(10000, 99999), 4)]
    rects = [None] * 4
    words = []
    orig = im.copy()
    mask = base.copy()
    for pic in (orig, mask):
        draw = ImageDraw.Draw(pic)
        draw.rectangle(
            (left, top, left + width, top + gap * 4 + 6),
            fill="white",
            outline="#333333",
            width=2,
        )
        for row, j in enumerate(order):
            y = top + 4 + gap // 2 + row * gap
            label = ["TOTAL", "SUBTOTAL", "DEPOSIT", "CREDIT"][j]
            x = left + 16
            draw.text((x, y), label, font=font, fill="#191919", anchor="lm")
            if pic is orig:
                words.append(list(draw.textbbox((x, y), label, font=font, anchor="lm")))
            right = left + width - 16
            rects[j] = [right - 90, y - 13, right + 2, y + 13]
            if j >= 2 or pic is orig:
                draw.text((right, y), vals[j], font=font, fill="#191919", anchor="rm")
    for box in rects:
        mask.paste("white", box)
    swap = orig.copy()
    for a, b in zip(rects[:2], rects[1::-1]):
        swap.paste(orig.crop(b), a)
    return [orig, swap], mask, words, vals[:2], rects[:2]


def recognize(mask, words):
    # Each candidate is a non-numeric text component. No box labels or amounts are passed.
    cv = ocr.loc.cv2
    tiles = []
    for x, y, r, b in words:
        pad = max(1, (b - y) // 9)
        tile = mask.crop((x - pad, y - pad, r + pad, b + pad))
        w = max(1, min(576, round(48 * tile.width / tile.height)))
        tiles.append(
            cv.resize(np.asarray(tile)[:, :, ::-1], (w, 48)).transpose(2, 0, 1) / 127.5
            - 1
        )
    lines = []
    for offset in range(0, len(tiles), 16):
        part = tiles[offset : offset + 16]
        width = math.ceil(max(t.shape[-1] for t in part) / 32) * 32
        batch = np.zeros((len(part), 3, 48, width), np.float32)
        for j, tile in enumerate(part):
            batch[j, :, :, : tile.shape[-1]] = tile
        scores = ocr.rec.run(None, {ocr.rec.get_inputs()[0].name: batch})[0]
        for box, s in zip(words[offset:], scores):
            ids = s.argmax(1)
            keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
            if keep.any():
                lines.append(
                    [
                        box,
                        "".join(ocr.alphabet[k] for k in ids[keep]),
                        float(s.max(1)[keep].mean()),
                    ]
                )
    return lines


def locate(lines, semi, offset):
    subs = []
    tots = []
    for box, s, conf in lines:
        x, y, r, b = box
        word = re.sub("[^A-Z]", "", s.upper().replace("0", "O"))
        if conf < 0.40:
            continue
        if re.search("SUBTOTAL|SUBTTL|SUBTATAL|SUBTOT|SUBTOL", word):
            subs.append((y, box))
        elif "TOTAL" in word and not re.search(
            "SUB|TOTALITEM|TOTALQTY|TOTALQUANT|TOTALTAX|TAXTOTAL|TOTALGST|TOTALSAV|TOTALDISCOUNT|EXCL|TOTALSTAMP",
            word,
        ):
            rank = (
                4
                if re.search(
                    "GRANDTOTAL|NETTOTAL|ROUNDEDTOTAL|TOTALAFTER|TOTALPAYABLE", word
                )
                else 3
                if word in ("TOTAL", "TOTALRM", "TOTALMYR")
                else 2
                if "INCL" in word
                else 1
            )
            tots.append((rank, conf, box))
    chosen = [max(tots)[2] if tots else None, min(subs)[1] if subs else None]
    points = []
    for q, box in enumerate(chosen):
        if box:
            x, y, r, b = box
            cy = (y + b) // 2
            cx = x + 290 if semi else round(512 + 0.35 * (1024 - 2 * offset))
            lx = (x + r) // 2
        else:
            cy = 678 - 80 * q
            cx = round(512 + 0.35 * (1024 - 2 * offset))
            lx = 415
        points.append([cx, cy, lx, bool(box)])
    return points


def task(args):
    dest, p, obj = args
    i = p["page"]
    rec = p["images"]["0"]
    assert digest(BASE / rec["file"]) == rec["sha256"]
    im = Image.open(BASE / rec["file"]).convert("RGB")
    natural_info = natural(p, obj, im)
    entries = []
    for kind, (images, mask, words, vals, boxes) in enumerate(
        [natural_info, controlled(i, natural_info[1], im)]
    ):
        lines = recognize(mask, words)
        points = locate(lines, kind, p["offset"][0])
        files = {}
        for key, pic in [("mask", mask), *[(str(j), v) for j, v in enumerate(images)]]:
            f = f"images/{i:03}_{kind}_{key}.png"
            if key == "0" and not kind:
                import shutil

                shutil.copyfile(BASE / rec["file"], dest / f)
            else:
                pic.save(dest / f, compress_level=1)
            files[key] = dict(file=f, sha256=digest(dest / f))
        entries.append(
            dict(
                source=i,
                kind=kind,
                values=vals,
                boxes=boxes,
                points=points,
                images=files,
                lines=lines,
                words=words,
                offset=p["offset"][0],
                source_sha=rec["sha256"],
            )
        )
    return entries


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    (dest / "images").mkdir(parents=True)
    pages = verify(BASE)
    assert digest(ocr.SOURCE / "test.parquet") == ocr.SHA
    objs = pq.read_table(ocr.SOURCE / "test.parquet", columns=["objects"])[
        "objects"
    ].to_pylist()
    with ProcessPoolExecutor(7, initializer=ocr.init) as pool:
        rows = list(
            pool.map(task, [(dest, p, o) for p, o in zip(pages, objs, strict=True)])
        )
    flat = [row[k] for k in range(2) for row in rows]
    save(dest / "intake.json", flat)
    save(
        dest / "source.json",
        dict(
            script=digest(Path(__file__)),
            intake=digest(dest / "intake.json"),
            rec=digest(ocr.REC),
            fonts=[digest(f) for f in FONTS],
            base=digest(BASE / "freeze.json"),
            source=ocr.SHA,
        ),
    )
    for k in range(2):
        g = [r for r in flat if r["kind"] == k]
        print(
            k,
            len(g),
            sum(r["values"][1] is not None for r in g),
            sum("1" in r["images"] for r in g),
            [sum(r["points"][q][-1] for r in g) for q in range(2)],
        )
