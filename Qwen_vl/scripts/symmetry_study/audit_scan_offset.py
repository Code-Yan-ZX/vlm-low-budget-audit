"""Exploratory audit of scan_v1 and ratio_v1 raster offsets. CPU only."""

import json
import sys
from collections import Counter

import numpy as np
from PIL import Image

from verify_stage import ROOT, read, sha, correct


def processor_check(folder, pages):
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        local_files_only=True,
    )
    for page in pages:
        path = folder / page["images"]["0"]["file"]
        im = np.asarray(Image.open(path).convert("RGB"))
        message = [
            dict(
                role="user",
                content=[
                    dict(
                        type="image",
                        image=path.as_uri(),
                        min_pixels=1024**2,
                        max_pixels=1024**2,
                    )
                ],
            )
        ]
        images, _ = process_vision_info(message, image_patch_size=16)
        assert np.array_equal(im, np.asarray(images[0]))
        enc = processor.image_processor(
            images=images, return_tensors="pt", do_resize=False
        )
        assert enc.image_grid_thw.tolist() == [[1, 64, 64]]
        # Compare each native 2x2 patch group against the corresponding original tile.
        pix = enc.pixel_values.reshape(32, 32, 2, 2, 3, 2, 16, 16)
        assert (pix[:, :, :, :, :, 0] == pix[:, :, :, :, :, 1]).all()
        rgb = pix[:, :, :, :, :, 0].permute(0, 2, 5, 1, 3, 6, 4).reshape(1024, 1024, 3)
        assert np.array_equal(((rgb.numpy() + 1) * 127.5).round().astype(np.uint8), im)
    print(
        "CPU processor round trips",
        len(pages),
        processor.image_processor.__class__.__name__,
    )


def audit(name):
    folder = ROOT / "symmetry_study" / (name + "_v1")
    for f, h in read(folder / "summary.json")["sha256"].items():
        assert sha(folder / f) == h
    assert sha(folder / "panel.json") == read(folder / "freeze.json")["panel_sha256"]
    pages = read(folder / "panel.json")
    rows = [
        json.loads(line)
        for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    idx = {(r["page"], r["target"], r["arm"]): r for r in rows}
    assert len(idx) == len(rows) == len(pages) * 26
    blocks = [(0, 22), (22, 62)] if name == "scan" else [(0, 32)]
    for start, stop in blocks:
        shifts = {
            a: np.zeros(32, dtype=int) for a in ("ratio", "other", "ring", "random")
        }
        counts = Counter()
        examples = []
        for p in pages[start:stop]:
            i = p["page"]
            rec = p["images"]["0"]
            assert sha(folder / rec["file"]) == rec["sha256"]
            pixels = np.asarray(Image.open(folder / rec["file"]).convert("RGB"))
            blank = (
                (pixels == 255).reshape(32, 32, 32, 32, 3).all(axis=(1, 3, 4)).ravel()
            )
            for t in range(2):
                if name == "scan":
                    gold = p["answers"][t]
                    cells = set(map(int, p["areas"][t]))
                else:
                    gold = [p["numbers"][p["slots"][t]]]
                    cells = set(map(int, rec["ink"][t][1]))

                def hit(a):
                    return correct(idx[i, t, a]["prediction"], gold)

                for a in shifts:
                    added = set(idx[i, t, a]["add"])
                    assert len(added) == 2
                    # A question counts at most once per offset, even for a multi-cell box.
                    offsets = {
                        (j // 32 - k // 32) % 32
                        for k in cells
                        for j in added
                        if j % 32 == k % 32
                    }
                    for dy in offsets:
                        shifts[a][dy] += 1
                    if 16 in offsets:
                        counts[a + "_half_gain"] += int(hit(a) and not hit("vz"))
                        counts[a + "_half_loss"] += int(hit("vz") and not hit(a))
                        counts[a + "_half_pure_white"] += int(
                            all(blank[j] for j in added)
                        )
                        counts[a + "_half_down"] += int(
                            any(j - 512 in cells for j in added)
                        )
                hard = not hit("rres") and not hit("question118")
                counts["hard"] += int(hard)
                counts["hard_ratio"] += int(hard and hit("ratio"))
                counts["hard_new"] += int(hard and hit("ratio") and not hit("vz"))
                counts["hard_lost"] += int(hard and not hit("ratio") and hit("vz"))
                counts["ratio_beats_upgrade"] += int(
                    hit("ratio") and not hit("question118")
                )
                counts["upgrade_beats_ratio"] += int(
                    not hit("ratio") and hit("question118")
                )
                if hard and hit("ratio") and not hit("vz") and hit("ring"):
                    examples.append((i, t, idx[i, t, "ring"]["add"], sorted(cells)))
        print(name, start, stop, dict(counts))
        for a, v in shifts.items():
            print(a, "all row offsets 0..31", v.tolist())
        print("hard new and ring correct", examples)
    if "--processor" in sys.argv:
        processor_check(folder, pages)


if __name__ == "__main__":
    for name in ("scan", "ratio"):
        audit(name)
