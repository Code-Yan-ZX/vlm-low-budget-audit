"""Select exact, original ChartQA bar lookup questions before optical measurement."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from shutil import copy2
import sys
from urllib.parse import quote
from xml.sax.saxutils import unescape
from zipfile import ZipFile
import zlib

from PIL import Image
import pyarrow.parquet as pq
import requests

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_night_uniform.common import plan_geometry
from scripts.rres_repair.common import UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import chartqa_field_ocr_reserve as archive


OUT = Path(__file__).resolve().parents[2] / "outputs/rres_glyph_order/cpu_chartqa_bar_precision_prereg_20261203"
ZIP = Path("/tmp/ccf_chartqa_official_anno_slice.zip")
ZIP_PREFIX = "ChartQA Dataset/train"
DATASET_REVISION = "af8b6f5c08c95085271561c2a3f9d15f2b5a9031"
GITHUB = "https://raw.githubusercontent.com/vis-nlp/ChartQA"
GITHUB_HEAD = "https://api.github.com/repos/vis-nlp/ChartQA/commits/main"
SOURCE = archive.SOURCE
LIMIT = 24
SALT = "chartqa-single-series-bar-direct-lookup-20261203-v1"
NUMBER = re.compile(r"([+-]?\d+(?:\.\d+)?)([%KMBkmb]?)\Z")
LOOKUP = re.compile(r"^(?:what (?:is|was|are|were|percentage|percent|share|proportion|number|value|rate|amount)\b|"
                    r"what['’]?s\b|find out\b|how (?:many|much)\b)", re.I)
PERCENT_WORD = re.compile(r"\b(?:percent|percentage|share|proportion)\b|%", re.I)
DERIVED = re.compile(r"\b(?:sum|average|mean|median|difference|combined|subtract|multiplied|highest|lowest|largest|smallest|"
                     r"minimum|maximum|tallest|shortest|most|least|increase|decrease|change|compare|compared|respectively|"
                     r"estimate|roughly|approximately|rank|divided|product|ratio between|between|more than|fewer than|"
                     r"greater than|less than|how many (?:countries|categories|bars|years))\b", re.I)


def number(value):
    text = str(value).strip().replace("−", "-").replace(",", "").replace(" ", "")
    match = NUMBER.fullmatch(text)
    if match:
        magnitude, suffix = match.groups()
        return Decimal(magnitude), suffix.lower()
    return None


def clean(text):
    return " ".join(re.findall(r"[^\W_]+", unescape(str(text)).casefold()))


def rank(*parts):
    return sha256("\0".join((SALT, *map(str, parts))).encode()).hexdigest()


def valid_box(box):
    return isinstance(box, dict) and all(isinstance(box.get(k), (int, float)) and math.isfinite(box[k])
                                        for k in ("x", "y", "w", "h")) and box["w"] > 0 and box["h"] > 0


def ticks_for(info, horizontal):
    pos, size, perp_pos, perp_size = ("x", "w", "y", "h") if horizontal else ("y", "h", "x", "w")
    valid = []
    for name in ("x_axis", "y_axis"):
        major = (info.get(name) or {}).get("major_labels") or {}
        boxes, values = major.get("bboxes"), major.get("values")
        if not isinstance(boxes, list) or not isinstance(values, list) or len(boxes) != len(values):
            continue
        entries = [(b, str(v), n) for b, v in zip(boxes, values) if valid_box(b) and (n := number(v))]
        if len(entries) < 3 or len({n[1] for _, _, n in entries}) != 1:
            continue
        p = [b[pos] + b[size] / 2 for b, _, _ in entries]
        ortho = [b[perp_pos] + b[perp_size] / 2 for b, _, _ in entries]
        values = [float(n[0]) for _, _, n in entries]
        span = max(p) - min(p)
        if span < 20 or span < 3 * (max(ortho) - min(ortho)) or max(values) == min(values):
            continue
        pmean, vmean = sum(p) / len(p), sum(values) / len(values)
        slope = sum((a - pmean) * (b - vmean) for a, b in zip(p, values)) / sum((a - pmean) ** 2 for a in p)
        if slope == 0 or (slope > 0) != horizontal:
            continue
        intercept = vmean - slope * pmean
        error = max(abs(v - (slope * q + intercept)) for q, v in zip(p, values)) / abs(slope)
        if error > max(1.5, .015 * span):
            continue
        valid.append({"annotation_key": name, "pixel_axis": pos, "unit": entries[0][2][1],
                      "slope_source": slope, "intercept_source": intercept, "max_tick_residual_source_px": error,
                      "ticks": [{"bbox": box, "literal": literal, "position_source_px": point}
                                for (box, literal, _), point in zip(entries, p)]})
    return valid[0] if len(valid) == 1 else None


def annotated_chart(data):
    chart_type = data.get("type")
    if chart_type not in ("v_bar", "h_bar") or len(models := data.get("models", [])) != 1:
        return None
    horizontal = chart_type == "h_bar"
    info = data.get("general_figure_info") or {}
    fit = ticks_for(info, horizontal)
    plot = (info.get("figure_info") or {}).get("bbox")
    if fit is None or not valid_box(plot):
        return None
    model, = models
    categories, values, boxes = [model.get(key) for key in ("x", "y", "bboxes")]
    if not all(isinstance(seq, list) for seq in (categories, values, boxes)) or not len(categories) == len(values) == len(boxes):
        return None
    support = []
    for idx, (category, literal, box) in enumerate(zip(categories, values, boxes)):
        value = number(literal)
        if not value or value[0] <= 0 or value[1] != fit["unit"] or not valid_box(box) or not clean(category):
            continue
        edge = box["x"] + box["w"] if horizontal else box["y"]
        geom = fit["slope_source"] * edge + fit["intercept_source"]
        tolerance = abs(fit["slope_source"]) * max(2, fit["max_tick_residual_source_px"] + 1)
        if abs(float(value[0]) - geom) <= tolerance:
            support.append({"mark_index": idx, "category": str(category), "literal": str(literal),
                            "bbox": box, "endpoint_source_px": edge})
    if support:
        category_axis = "x_axis" if fit["annotation_key"] == "y_axis" else "y_axis"
        category_boxes = ((info.get(category_axis) or {}).get("major_labels") or {}).get("bboxes", [])
        return {"chart_type": chart_type, "plot_bbox": plot, "numeric_axis": fit,
                "all_categories": list(map(str, categories)), "marks": support,
                "category_boxes": [box for box in (category_boxes or []) if valid_box(box)]}
    return None


def matching_mark(chart, question, answer):
    reference = number(answer)
    if not reference or not LOOKUP.search(question.strip()) or DERIVED.search(question):
        return None
    normalized = " " + clean(question) + " "
    mentioned = {idx for idx, label in enumerate(chart["all_categories"]) if clean(label)
                 and f" {clean(label)} " in normalized}
    if len(mentioned) != 1:
        return None
    (target,) = mentioned
    matches = []
    for mark in chart["marks"]:
        value = number(mark["literal"])
        # Keep author answers verbatim when the benchmark drops the chart's percent suffix.
        if (mark["mark_index"] == target and value[0] == reference[0]
                and (value[1] == reference[1] or (value[1] == "%" and not reference[1]))):
            unit_source = "author_answer" if value[1] == reference[1] else (
                "question" if PERCENT_WORD.search(question) else "chart_axis")
            matches.append({**mark, "answer_unit_source": unit_source})
    return matches[0] if len(matches) == 1 else None


def candidates(official):
    pool = defaultdict(list)
    columns = ["imgname", "query", "label", "type"]
    rows = pq.ParquetFile(SOURCE).read(columns=columns).to_pylist()
    counts = Counter(source_qa_rows=len(rows))
    for idx, row in enumerate(rows):
        if row["type"] == "human":
            pool[Path(row["imgname"]).stem].append((idx, row["query"], row["label"]))
            counts["human_qa_rows"] += 1
    exposure = NearIndex()
    names, exposure_records = archive.chart_exposures(exposure)
    prior = read(archive.OUTPUT / "report.json")
    pilot_names = {row["parent"].rsplit(":", 1)[-1] for row in prior["physical_identity_checks"]}
    older_paths = [archive.OUTPUT / "report.json"]
    trial = archive.OUTPUT.with_name("cpu_chartqa_human25_numeric_trial_roster_20261203") / "protocol_and_roster.json"
    if trial.exists():
        pilot_names |= {Path(row["image_name"]).stem for row in read(trial)["selected"]}
        older_paths.append(trial)

    found = []
    for stem, questions in pool.items():
        member = f"{ZIP_PREFIX}/annotations/{stem}.json"
        data = json.loads(official.read(member))
        if not (chart := annotated_chart(data)):
            continue
        counts["human_qa_parent_with_calibrated_single_series"] += 1
        matches = []
        for idx, question, answer in questions:
            if mark := matching_mark(chart, question, answer):
                matches.append({"source_row": idx, "question": question, "answer": answer, "mark": mark})
        if not matches:
            continue
        counts["metadata_exact_original_lookup_parent"] += 1
        if stem in names or stem in pilot_names:
            counts["excluded_existing_train_or_cpu_pilot_exposure"] += 1
            continue
        selected = min(matches, key=lambda row: rank(stem, row["question"]))
        counts["eligible_parent_before_source_bytes"] += 1
        counts[f"bound_unit_{selected['mark']['answer_unit_source']}"] += 1
        found.append({"stem": stem, "annotation_member": member, **chart, **selected, "rank": rank(stem)})
    return sorted(found, key=lambda row: row["rank"]), counts, exposure, [*map(Path, exposure_records), *older_paths]


def download_github(revision, member, official):
    item = official.getinfo(member)
    url = f"{GITHUB}/{revision}/{quote(member, safe='/')}"
    reply = requests.get(url, timeout=(8, 25))
    reply.raise_for_status()
    binary = reply.content
    if len(binary) != item.file_size or zlib.crc32(binary) != item.CRC:
        raise ValueError(f"Author GitHub member does not match the pinned HF archive CRC and length: {member}")
    return binary, {"member": member, "url": url, "crc32": f"{item.CRC:08x}", "size": item.file_size}


def freeze(out, official, found, counts, exposure, historical):
    head = requests.get(GITHUB_HEAD, timeout=(8, 12))
    head.raise_for_status()
    revision = head.json()["sha"]
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    out.mkdir(parents=True, exist_ok=False)
    runner = Path(copy2(__file__, out))
    plans = Path(plan_geometry.__code__.co_filename)
    resize = Path(smart_resize.__code__.co_filename)
    records, paths, exclusions = [], [runner, SOURCE, plans, resize, *historical], []
    with ThreadPoolExecutor(max_workers=8) as workers:
        initial = min(len(found), LIMIT + 8)
        tasks = [workers.submit(download_github, revision, f"{ZIP_PREFIX}/png/{row['stem']}.png", official)
                 for row in found[:initial]]
        for row_index, row in enumerate(found):
            stem = row["stem"]
            image_member = f"{ZIP_PREFIX}/png/{stem}.png"
            if row_index < initial:
                image, image_receipt = tasks[row_index].result()
            else:
                image, image_receipt = download_github(revision, image_member, official)
            identity = visual_identity(image)
            hit = exposure.match(identity["dhash64"], identity["image_size"])
            if hit:
                exclusions.append({"stem": stem, "reason": "possible_registered_or_panel_visual_match", "match": hit})
                continue
            exposure.add(identity["dhash64"], identity["image_size"], stem)
            with Image.open(BytesIO(image)) as loaded:
                dim = loaded.size
            full_tokens, g = plan_geometry(smart_resize, dim)
            low = g["rres20"]
            annotation = official.read(row["annotation_member"])
            table, table_receipt = download_github(revision, f"{ZIP_PREFIX}/tables/{stem}.csv", official)
            media_paths = {}
            for name, data in (("png", image), ("json", annotation), ("csv", table)):
                path = out / "source" / f"{stem}.{name}"
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(data)
                media_paths[name] = str(path)
                paths.append(path)
            records.append({**row, "source_size_wh": list(dim), "image_path": media_paths["png"],
                            "annotation_path": media_paths["json"], "source_csv": media_paths["csv"],
                            "image_sha256": sha256(image).hexdigest(), "annotation_sha256": sha256(annotation).hexdigest(),
                            "source_png_receipt": image_receipt, "source_table_receipt": table_receipt,
                            "direction": "right" if row["chart_type"] == "h_bar" else "up", "mark_bbox": row["mark"]["bbox"],
                            "tick_rows": [{"value": tick["literal"], "bbox": tick["bbox"]}
                                          for tick in row["numeric_axis"]["ticks"]],
                            "full_native_tokens": full_tokens, "rres20": low,
                            "rres20_pixels_wh": [low["grid"][2] * 14, low["grid"][1] * 14]})
            if len(records) == LIMIT:
                break
    counts["selected_parents"] = len(records)
    counts["physical_checks_excluded"] = len(exclusions)
    report = out / "manifest.json"
    save(report, {"counts": dict(counts), "limit": LIMIT, "seed": SALT, "items": records, "physical_exclusions": exclusions,
                  "official_split": "TRAIN human-authored QA",
                  "author_release": f"https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/{DATASET_REVISION}",
                  "author_github_sha": revision, "author_qa_parquet_sha256": sha(SOURCE),
                  "scope": ("Metadata-first one-series bars and original exact simple numeric author references. Physical RGB "
                            "supply is byte-checked, but target printed glyph presence and same-axis calibration accuracy "
                            "must be verified on the raster. No OCR or model outcomes are consulted in sampling."),
                  "gpu_requests": 0, "ocr_used": False})
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in sorted(set([report, *paths]))]})
    print(verify_freeze(out), dict(counts), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=ZIP)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    with ZipFile(args.zip) as official:
        found, counts, exposure, historical = candidates(official)
        print(dict(counts), flush=True)
        for row in found[:LIMIT]:
            print(row["stem"], row["question"], repr(row["answer"]), row["mark"]["category"], flush=True)
        if args.freeze:
            freeze(args.out.resolve(), official, found, counts, exposure, historical)
