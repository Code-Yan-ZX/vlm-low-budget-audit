"""Freeze pixel-faithful target and distractor counterfactuals before generation."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import math
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS, MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

PRIOR = ROOT / "Qwen_vl/outputs/rres_repair/run_20261119"
FIELD = ROOT / "Qwen_vl/outputs/rres_field_readout/run_20261120_v3"
DOC = "rres_night_binding_prereg_20261120.md"
SUFFIX = "\nAnswer using only the requested text."
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FONT_SERIF = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf")
SIZE = (1008, 672)
EDITIONS = ("base", "target_edit", "distractor_edit")
ANCHORS = {
    15296: ("What four letters are printed inside the red star on the middle framed poster?", ["EZLN"], None),
    8187: ("What words are on the small bottom line of the blue sign above the doors?", ["LOTTERY FUNDED"], None),
    21889: ("What words are on the small line immediately below IWYT on the person at far left?",
            ["IT'S WHAT YOU THINK"], ("What four big letters are on the shirt of the person at far left?", ["IWYT"])),
    23333: ("What word is printed below the white stylized logo on the right as viewed on the runner's chest?",
            ["SPIUK"], ("What two large letters are on the white rectangular patch on the left as viewed?", ["ET"])),
}
YEARS = (
    ("1961", "1967", "1983", "1988"), ("1975", "1976", "2003", "2008"),
    ("1991", "1997", "2013", "2018"), ("1983", "1988", "1956", "1955"),
    ("1936", "1935", "2001", "2007"), ("1986", "1985", "2011", "2017"),
    ("1973", "1978", "1961", "1967"), ("1995", "1996", "1913", "1918"),
    ("2015", "2016", "2003", "2008"), ("1967", "1961", "1938", "1933"),
    ("2006", "2005", "1957", "1951"), ("1948", "1943", "1997", "1991"),
)


def raw_sha(img):
    import hashlib
    return hashlib.sha256(img.tobytes()).hexdigest()


def render_pair(index):
    font_size = (11, 15, 23, 29)[index % 4]
    ink_delta = (32, 82, 173)[index // 4]
    font = ImageFont.truetype(str(FONT if index % 3 else FONT_SERIF), font_size)
    paper = (232, 225, 206)
    blank = Image.new("RGB", SIZE, (112, 108, 105))
    drawer = ImageDraw.Draw(blank)
    start_y = [180 + (index * 31 % 100), 204 + (index * 29 % 100)]
    boxes = []
    left_is_target = (index % 2 == 0)
    for side, center in enumerate((280, 720)):
        y = start_y[side]
        is_target = (side == 0) == left_is_target
        drawer.rounded_rectangle((center - 116, y - 56, center + 116, y + 132),
                                 radius=12, fill=paper, outline=(60, 51, 50), width=3)
        if is_target:
            drawer.polygon(((center, y - 18), (center - 34, y + 41), (center + 34, y + 41)), fill=(36, 82, 173))
        else:
            drawer.ellipse((center - 28, y - 14, center + 28, y + 42), fill=(155, 38, 23))
        boxes.append((center - 60, y + 59, center + 60, y + 112))
    target_idx = 0 if left_is_target else 1
    distractor_idx = 1 - target_idx
    target, replacement_t, distractor, replacement_d = YEARS[index]
    text_pairs = ((target, distractor), (replacement_t, distractor), (target, replacement_d))
    originals = {}
    for edit, pair in zip(EDITIONS, text_pairs, strict=True):
        image = blank.copy()
        painter = ImageDraw.Draw(image)
        for side, value in ((target_idx, pair[0]), (distractor_idx, pair[1])):
            x0, y0, x1, y1 = boxes[side]
            painter.text(((x0 + x1) // 2, (y0 + y1) // 2), value, font=font,
                         anchor="mm", fill=tuple(channel - ink_delta for channel in paper))
        originals[edit] = image
    # A real, independently edited field lies within its declared mask.
    for variant, side in (("target_edit", target_idx), ("distractor_edit", distractor_idx)):
        base, edited = (np.asarray(originals[v]) for v in ("base", variant))
        mask = np.any(base != edited, axis=2)
        x0, y0, x1, y1 = boxes[side]
        if not mask.any() or mask.sum() != mask[y0:y1, x0:x1].sum():
            raise ValueError(f"Edit is empty or leaves its mask: {index}/{variant}")
    target_side = "left" if left_is_target else "right"
    distractor_side = "right" if left_is_target else "left"
    questions = dict(natural="What year is written on the card with the blue triangle?",
                     target=f"Read the four-digit year printed on the {target_side} card.",
                     distractor=f"Read the four-digit year printed on the {distractor_side} card.")
    metadata = dict(target_box=boxes[target_idx], distractor_box=boxes[distractor_idx],
                    font_size=font_size, ink_delta=ink_delta, target_side=target_side)
    negative = originals["base"].copy()
    negative.paste(blank.crop(boxes[target_idx]), boxes[target_idx][:2])
    for edition in EDITIONS[:2]:
        erased = originals[edition].copy()
        erased.paste(blank.crop(boxes[target_idx]), boxes[target_idx][:2])
        assert erased.tobytes() == negative.tobytes()
    return originals, dict(zip(EDITIONS, text_pairs, strict=True)), questions, metadata, negative


def native_views(image, smart_resize):
    width, height = image.size
    high_h, high_w = smart_resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    budget = math.ceil(high_h * high_w / 784 * .2) * 784
    low_h, low_w = smart_resize(height, width, factor=28, min_pixels=budget, max_pixels=budget)
    low = image.resize((low_w, low_h), Image.Resampling.BICUBIC)
    high = image.resize((high_w, high_h), Image.Resampling.BICUBIC)
    up = low.resize(high.size, Image.Resampling.BICUBIC)
    return {"low_frozen": low, "high": high, "low_up": up}


def write_views(run, identity, source, smart_resize):
    if isinstance(source, Path):
        original = source
        from qwen_vl_utils.vision_process import to_rgb
        with Image.open(source) as opened:
            rgb = to_rgb(opened)
    else:
        original = run / "images" / f"{identity}_original.png"
        source.save(original)
        rgb = source
    views = native_views(rgb, smart_resize)
    paths, records = {"low": str(original)}, {}
    for label, image in views.items():
        path = run / "images" / f"{identity}_{label}.png"
        image.save(path)
        paths[label] = str(path)
        records[label] = {"wh": list(image.size), "rgb_sha256": raw_sha(image)}
    return paths, records


def difference(a, b):
    a, b = [np.asarray(x.convert("L"), dtype=np.int16) for x in (a, b)]
    delta = np.abs(a - b)
    return dict(differing_pixels=int(np.count_nonzero(delta)), max_luma_delta=int(delta.max()),
                sum_absolute_luma_delta=int(delta.sum()))


def exposure_rows():
    scores = {row["id"]: row for row in map(json.loads, (FIELD / "analysis_v2/scores.jsonl").open())
              if row["role"] == "confirm"}
    selected = {f"TextVQA_TRAIN_{number}" for number in ANCHORS}
    return {identity: scores[identity] for identity in selected}, {
        "scope": "320 previously exposed TextVQA parents. Context for choosing anchors only.",
        "count": len(scores),
        "rres_imperfect": sum(row["scores"]["rres"] < 1 for row in scores.values()),
        "rres_zero": sum(row["scores"]["rres"] == 0 for row in scores.values()),
        "eligible": sum(bool(row["field_kind"]) for row in scores.values()),
        "selected_box": sum(bool(row["box"]) for row in scores.values()),
        "hr_metric_gains": sum(row["scores"]["local_hr"] > row["scores"]["rres"] for row in scores.values()),
        "hr_metric_harms": sum(row["scores"]["local_hr"] < row["scores"]["rres"] for row in scores.values()),
    }


def qualify(items, processor, process_info, smart_resize):
    checked = {}
    for item in items:
        if item["role"] == "negative":
            continue
        results = {}
        for view in ("low", "high", "low_up"):
            ref = item["views"]["low_frozen" if view == "low" else view]
            path = item["paths"][view]
            width, height = ref["wh"]
            budget = width * height
            if view == "low":
                with Image.open(path) as original:
                    original_wh = original.size
                high_h, high_w = smart_resize(original_wh[1], original_wh[0], factor=28,
                                               min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
                budget = math.ceil(high_h * high_w / 784 * .2) * 784
            messages = [{"role": "user", "content": [
                {"type": "image", "image": "file://" + path, "min_pixels": budget, "max_pixels": budget},
                {"type": "text", "text": item["questions"]["target"] + SUFFIX},
            ]}]
            images, videos = process_info([messages])
            if raw_sha(images[0]) != ref["rgb_sha256"]:
                raise ValueError(f"Mismatched actual resize for {item['id']}/{view}")
            prompt = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=prompt, images=images, videos=videos, padding=True, return_tensors="pt")
            grid = inputs.image_grid_thw.tolist()[0]
            if grid != [1, height // 14, width // 14]:
                raise ValueError(f"Unexpected processor grid for {item['id']}/{view}")
            results[view] = {"grid": grid, "ids": inputs.input_ids[0].tolist()}
        if results["high"] != results["low_up"]:
            raise ValueError("High/low-up prompt or grid differs")
        checked[item["id"]] = {label: {"grid": row["grid"]} for label, row in results.items()}
    return checked


def prepare(run):
    run = run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if any((run / name).exists() for name in ("freeze.json", "panel.json", "images")):
        raise FileExistsError(f"Existing run state preserved: {run}")
    (run / "images").mkdir()
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoProcessor
    import torch

    panel, private, audit = [], {}, {}
    files = {FONT, FONT_SERIF, FIELD / "panel.json", FIELD / "analysis_v2/scores.jsonl", PRIOR / "freeze.json"}
    for index in range(len(YEARS)):
        family = f"controlled_{index:02d}"
        images, values, questions, metadata, negative = render_pair(index)
        current = {}
        for edition, source in images.items():
            identity = f"{family}_{edition}"
            paths, views = write_views(run, identity, source, smart_resize)
            files.update(Path(path) for path in paths.values())
            row = {"id": identity, "parent": family, "role": "controlled", "edition": edition,
                   "dataset": "controlled", "paths": paths, "views": views, "questions": questions}
            panel.append(row)
            current[edition] = row
            target, distractor = values[edition]
            private[identity] = {"natural": [target], "target": [target], "distractor": [distractor]}
        audit[family] = metadata | {"edits": {}}
        for edition in EDITIONS[1:]:
            audit[family]["edits"][edition] = {}
            for view in ("high", "low_frozen"):
                with Image.open(current["base"]["paths"][view]) as a, Image.open(current[edition]["paths"][view]) as b:
                    audit[family]["edits"][edition][view] = difference(a, b) | {"rgb_equal": raw_sha(a) == raw_sha(b)}
                if audit[family]["edits"][edition]["high"]["rgb_equal"]:
                    raise ValueError("Edit disappeared even at the original high interface")
        if index in (0, 5, 10):
            identity = f"{family}_opaque"
            paths, views = write_views(run, identity, negative, smart_resize)
            files.update(Path(path) for path in paths.values())
            panel.append({"id": identity, "parent": family, "role": "negative", "edition": "opaque",
                          "dataset": "controlled", "paths": paths, "views": views,
                          "questions": {"target": questions["target"]}})
            private[identity] = {"target": [values["base"][0], values["target_edit"][0]]}
    anchor_rows, exposed = exposure_rows()
    exposed_items = {item["id"]: item for item in read(FIELD / "panel.json")["items"]}
    for number, (target_question, target_values, rival) in ANCHORS.items():
        identity = f"TextVQA_TRAIN_{number}"
        old = exposed_items[identity]
        paths, views = write_views(run, identity, Path(old["image_path"]), smart_resize)
        files.update(Path(path) for path in paths.values())
        questions = {"natural": old["question"], "target": target_question}
        original_gold = {"target": target_values}
        if number == 21889:
            original_gold["natural"] = ["IWYT IT'S WHAT YOU THINK", *target_values]
        else:
            original_gold["natural"] = target_values
        if rival:
            questions["distractor"], original_gold["distractor"] = rival
        panel.append({"id": identity, "parent": old["parent"], "role": "exposed", "edition": "base",
                      "dataset": "exposed", "paths": paths, "views": views, "questions": questions,
                      "original_prompt": old["prompt"]})
        private[identity] = original_gold
    thin = sum(x["edits"]["target_edit"]["low_frozen"]["max_luma_delta"] <= 48 for x in audit.values())
    if thin < 3:
        raise RuntimeError(f"Difficulty qualification failed: only {thin} weak low-pixel target edits")
    candidates = [x for x in panel if x["role"] == "exposed"
                  or x["id"] in ("controlled_00_base", "controlled_11_base")]
    checks = qualify(candidates, AutoProcessor.from_pretrained(MODEL, local_files_only=True),
                     process_vision_info, smart_resize)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized CUDA")

    from .study import roster
    requests = roster(panel)
    save(run / "panel.json", {"items": panel, "expected": dict(Counter(row[0] for row in requests)),
                              "post_load_seconds": 600, "hard_seconds": 720})
    save(run / "targets_private.json", private)
    save(run / "cpu_gates.json", {"native": checks, "controlled_edits": audit, "weak_target_edits": thin,
                                  "negative_identical_by_construction": 3, "torch_cuda_initialized": False})
    save(run / "exposed_context.json", {"population": exposed, "anchors": anchor_rows})
    files.update(run / name for name in ("panel.json", "targets_private.json", "cpu_gates.json", "exposed_context.json"))
    sources = [*Path(__file__).parent.glob("*.py"), ROOT / "docs" / DOC, ROOT / "docs/RESEARCH_CURRENT.md"]
    for path in sources:
        p = run / "snapshot" / path.relative_to(ROOT)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, p)
        files.add(p)
    inherited = {row["path"]: row for row in read(PRIOR / "freeze.json")["files"]
                 if any(Path(row["path"]).is_relative_to(p) for p in (UPSTREAM, MODEL, PRIOR / "snapshot/Qwen_vl"))}
    inherited.update({str(p): {"path": str(p), "sha256": sha(p)} for p in files})
    save(run / "freeze.json", {"schema": 1, "files": list(inherited.values())})
    print({"files": len(inherited), "freeze_sha256": verify_freeze(run),
           "expected": Counter(row[0] for row in requests), "weak_target_edits": thin})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    prepare(parser.parse_args().run)
