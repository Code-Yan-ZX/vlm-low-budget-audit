"""Select receipt regions from the image column alone. CPU-only, no reference text."""

import io
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from study import OUT, digest, save

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rres_auto_roi"))
import locator  # noqa: E402

SOURCE = OUT / "symmetry_study/realrem_source_v1"
REC = (
    OUT
    / "rres_roi_readout/cpu_stvqa_receiver_ocr_witness_20261202/en_PP-OCRv4_rec_mobile.onnx"
)
SHA = "695057e834bc72fdd84c2f09d0a7e93ecdd439cbda16318bc17eb1d0a5e9a893"
N = 347


def init():
    global loc, rec, alphabet
    locator.CPU_THREADS = 1
    loc = locator.Locator()
    ort = sys.modules["onnxruntime"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    rec = ort.InferenceSession(str(REC), options, providers=["CPUExecutionProvider"])
    assert rec.get_providers() == ["CPUExecutionProvider"]
    alphabet = (
        [""] + rec.get_modelmeta().custom_metadata_map["character"].splitlines() + [" "]
    )


def read(img):
    cv = loc.cv2
    im = np.asarray(img)[:, :, ::-1]
    x = (im.astype(np.float32) / 255 - locator._MEAN) / locator._STD
    prob = loc.session.run(
        None, {loc.input_name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])}
    )[0][0, 0]
    n, labels, stats, _ = cv.connectedComponentsWithStats(
        (prob > 0.30).astype(np.uint8)
    )
    sums = np.bincount(labels.ravel(), prob.ravel(), minlength=n)
    groups = {}
    for j in range(1, n):
        x, y, w, h, area = map(int, stats[j])
        if y + h < 185 or h < 3 or w < 5 or sums[j] / area < 0.50:
            continue
        d = round(h * 0.50)
        box = [max(0, x - d), max(0, y - d), min(1024, x + w + d), min(1024, y + h + d)]
        l, t, r, b = box
        width = min(640, round(48 * (r - l) / (b - t)))
        groups.setdefault((width + 31) // 32 * 32, []).append((box, width))
    lines = []
    for k, group in groups.items():
        batch = np.zeros((len(group), 3, 48, k), np.float32)
        for i, ((l, t, r, b), w) in enumerate(group):
            batch[i, :, :, :w] = (
                cv.resize(im[t:b, l:r], (w, 48)).transpose(2, 0, 1) / 127.5 - 1
            )
        scores = rec.run(None, {rec.get_inputs()[0].name: batch})[0]
        for (box, _), s in zip(group, scores):
            ids = s.argmax(1)
            keep = (ids != 0) & np.r_[True, ids[1:] != ids[:-1]]
            if keep.any():
                lines.append(
                    (
                        box,
                        "".join(alphabet[v] for v in ids[keep]),
                        float(s.max(1)[keep].mean()),
                    )
                )
    return lines


def select(lines):
    ranked = []
    for (l, t, r, b), text, conf in lines:
        if r < 450 or conf < 0.45:
            continue
        for m in re.finditer(r"\d[\d,]*[.,]\d{2}(?!\d)", text):
            x = round(l + (r - l) * m.start() / len(text))
            z = round(l + (r - l) * m.end() / len(text))
            best = 0
            for (u, v, w, h), label, c in lines:
                if u > x or c < 0.45:
                    continue
                dy = abs((v + h - t - b) / 2) / max(b - t, h - v, 10)
                if dy > 1.35:
                    continue
                word = re.sub("[^A-Z]", "", label.upper())
                if re.search(
                    "SUBTOTAL|TOTALITEM|TOTALQTY|TOTALDISCOUNT|TOTALSAV|TOTALGST|TOTALTAX|TOTALQUANT",
                    word,
                ):
                    continue
                q = (
                    6
                    if re.search(
                        "GRANDTOTAL|TOTALDUE|NETTOTAL|TOTALPAY|AMOUNTDUE|TOTALAMOUNT|TOTALINCL|AMOUNTPAYABLE",
                        word,
                    )
                    else 5
                    if re.search("TOTAL|T0TAL|JUMLAH", word)
                    else 2
                    if re.search("AMOUNT|PAYABLE|BALDUE", word)
                    else 0
                )
                best = max(best, q - 2.6 * dy)
            score = (
                best
                + z / 500
                + min(b - t, 50) / 28
                - 0.003 * abs((t + b) / 2 - 670)
                + conf * 0.6
            )
            ranked.append((score, [x, t, z, b], best))
    if not ranked:
        return [672, 667, 732, 687], "fallback"
    _, box, best = max(ranked)
    return box, "label" if best >= 2.5 else "price"


def task(args):
    i, record = args
    orig = Image.open(io.BytesIO(record["bytes"])).convert("RGB")
    crop = ImageOps.contain(orig, (960, 960), Image.Resampling.BICUBIC)
    left, top = [(1024 - k) // 2 for k in crop.size]
    im = Image.new("RGB", (1024, 1024), "white")
    im.paste(crop, (left, top))
    lines = read(im)
    box, mode = select(lines)
    file = SOURCE / f"ocr/{i:03}.json"
    save(
        file,
        dict(
            page=i,
            original=orig.size,
            size=crop.size,
            offset=[left, top],
            lines=lines,
            box=box,
            mode=mode,
        ),
    )
    return mode


if __name__ == "__main__":
    import pyarrow.parquet as pq
    from collections import Counter

    assert digest(SOURCE / "test.parquet") == SHA
    assert (
        digest(REC)
        == "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318"
    )
    records = pq.read_table(SOURCE / "test.parquet", columns=["image"])[
        "image"
    ].to_pylist()
    assert len(records) == N
    (SOURCE / "ocr").mkdir()
    with ProcessPoolExecutor(5, initializer=init) as pool:
        print(Counter(pool.map(task, enumerate(records))))
    save(
        SOURCE / "positions.json",
        dict(
            source_sha=SHA,
            detector=digest(locator.MODEL_PATH),
            recognizer=digest(REC),
            script=digest(Path(__file__)),
            ocr=[digest(SOURCE / f"ocr/{i:03}.json") for i in range(N)],
        ),
    )
