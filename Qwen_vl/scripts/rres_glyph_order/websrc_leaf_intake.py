"""Freeze exact WebSRC author screenshots and one-literal DOM answer boxes on CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
from shutil import copy2
import sys
from urllib.parse import urlsplit
from zipfile import ZipFile

from bs4 import BeautifulSoup
import numpy as np
from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_night_uniform.common import plan_geometry
from scripts.rres_repair.common import UPSTREAM, ROOT as LEGACY, save, sha, verify_freeze


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
OUT = OUTPUTS / "rres_glyph_order/cpu_websrc_leaf_intake_20261203"
DATASET = "WebSRC_v1.0_TEST"
REVISION = "7aa0bc6efc7ef43f68c192e2091108541acbaf1a"
SOURCE = f"https://huggingface.co/datasets/X-LANCE/WebSRC_v1.0/resolve/{REVISION}"
ARCHIVE = "WebSRC_v1.0_test.zip"
ANSWERS = "WebSRC_v1.0_test_answers.json"
PINS = {
    ARCHIVE: "e85088f49499f77ce34825fa747b941d7643cdeefedadc902884ccf1c06b7501",
    ANSWERS: "4dafb088f4196bfe8d56fb40ba274106152e23d1e1d6f4787c96df29fb7d973b",
}
SALT = "rres-websrc-official-leaf-optics-20261203-v1"
BANDS = {"small": (5, 9), "shoulder": (9, 14), "guard": (14, 23)}
LIMITS = {"small": 52, "shoulder": 52, "guard": 24}
LIMIT_SITE = 20
LIMIT_TEMPLATE = 5
TOKEN = re.compile(r"(?=.*[A-Za-z0-9])[A-Za-z0-9$%+.,#-]{2,18}\Z")
WORDS = re.compile(r"[A-Za-z0-9$%+.,#-]+")
FONT = re.compile(r"([\d.]+)px")
COLOR = re.compile(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([\d.]+))?\s*\)\Z")


def rank(*parts):
    return sha256("\0".join((SALT, *map(str, parts))).encode()).hexdigest()


def text_words(text):
    return WORDS.findall(text.casefold())


def exact_tag_text(tag):
    return " ".join(tag.get_text(" ", strip=True).split())


def xyxy(rect, origin):
    left = rect["x"] - origin["x"]
    top = rect["y"] - origin["y"]
    return [left, top, left + rect["width"], top + rect["height"]]


def interior(box, width, height):
    x0, y0, x1, y1 = box
    return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


def geometry(resize, width, height):
    _, low = plan_geometry(resize, (width, height))
    native = low["rres20"]

    def higher(factor):
        pixels = math.ceil(native["pixels"] / 784 * factor) * 784
        hi, wi = resize(height, width, factor=28, min_pixels=pixels, max_pixels=pixels)
        return {"pixels": pixels, "grid": [1, hi // 14, wi // 14], "tokens": hi * wi // 784}

    return {"A": native, "plus18": higher(1.18), "double": higher(2.0)}


def native_rgb(blob):
    with Image.open(BytesIO(blob)) as image:
        if image.format != "PNG":
            raise ValueError("A published screenshot is not PNG")
        if image.mode != "RGBA":
            return image.convert("RGB")
        background = Image.new("RGB", image.size, "white")
        background.paste(image, mask=image.getchannel("A"))
        return background


def word_ink(image, leaf, metadata, length):
    font = FONT.search(metadata.get("font", ""))
    match = COLOR.fullmatch(metadata.get("color", ""))
    if not font or not match:
        return None
    point = float(font[1])
    if not 8 <= point <= 48 or (match[4] is not None and float(match[4]) < .95):
        return None
    x0, y0 = (math.ceil(value) for value in leaf[:2])
    x1, y1 = (math.floor(value) for value in leaf[2:])
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    ink = np.array([int(match[index]) for index in (1, 2, 3)], dtype=np.int16)
    region = np.asarray(image.crop((x0, y0, x1, y1)), dtype=np.int16)
    css_match = np.max(np.abs(region - ink), axis=2) <= 24
    if css_match.mean() > .52:
        return None
    # Reject large matching background or border areas before measuring the literal's ink.
    css_match[css_match.mean(axis=1) > .8] = False
    css_match[:, css_match.mean(axis=0) > .85] = False
    yi, xi = np.where(css_match)
    if len(xi) < 8:
        return None
    glyph_w = int(xi.max() - xi.min()) + 1
    glyph_h = int(yi.max() - yi.min()) + 1
    if not (max(3, point * .23 * length) <= glyph_w <= point * 1.03 * length + 3
            and .35 * point <= glyph_h <= 1.25 * point + 1):
        return None
    if len(xi) / (glyph_w * glyph_h) < .075:
        return None
    width, height = image.size
    bbox = [max(0, x0 + int(xi.min()) - 2), max(0, y0 + int(yi.min()) - 2),
            min(width, x0 + int(xi.max()) + 3), min(height, y0 + int(yi.max()) + 3)]
    return bbox, {"ink_height_source_px": glyph_h, "ink_width_source_px": glyph_w, "font_size_css": point,
                  "matched_core_pixels": len(xi), "author_css_font": metadata["font"], "author_css_color": metadata["color"]}


def index_questions(archive, release):
    answers = {row["id"]: row for domain in release["data"] for site in domain["websites"] for row in site["qas"]}
    grouped, csv_names, seen = defaultdict(list), [], set()
    for name in sorted(archive.namelist()):
        if not name.startswith("release_testset/") or not name.endswith("/dataset.csv"):
            continue
        csv_names.append(name)
        domain, site = name.split("/")[1:3]
        for row in DictReader(StringIO(archive.read(name).decode("utf-8-sig"))):
            uid = row["id"]
            if uid in seen or answers[uid]["question"] != row["question"] or not re.fullmatch(r"[a-z]{2}[0-9]{12}", uid):
                raise ValueError(f"Question does not bind the published answer to CSV: {uid}")
            seen.add(uid)
            (ref,) = answers[uid]["answers"]
            answer = ref["text"]
            if (ref["element_id"] >= 0 and ref["answer_start"] == 0 and TOKEN.fullmatch(answer)
                    and answer.casefold() not in text_words(row["question"])):
                grouped[(f"{domain}/{site}", uid[2:9])].append({"question_id": uid, "question": row["question"], "answer": answer,
                                                                "tag_id": str(ref["element_id"]), "answer_start": 0})
    if len(csv_names) != 10 or len(seen) != 40357 or set(answers) != seen:
        raise ValueError("Original TEST QA census or website identities changed")
    return grouped, csv_names


def page_candidates(archive, site, page, questions, resize, rejected):
    prefix = f"release_testset/{site}/processed_data/{page}"
    members = {ext: f"{prefix}.{ext}" for ext in ("html", "json", "png", "txt")}
    html = BeautifulSoup(archive.read(members["html"]), "lxml")
    meta = json.loads(archive.read(members["json"]))
    roots = [tag for tag in (html.body.find_all(recursive=False) if html.body else []) if tag.get("tid") in meta]
    if len(roots) != 1 or "rect" not in meta[roots[0]["tid"]]:
        rejected["ambiguous_segment_root"] += 1
        return []
    root = roots[0]
    origin = meta[root["tid"]]["rect"]
    image = native_rgb(archive.read(members["png"]))
    width, height = image.size
    if min(width, height) < 56 or abs(origin["width"] - width) > 1.01 or origin["height"] + 1.01 < height:
        rejected["segment_raster_geometry"] += 1
        return []
    grids = geometry(resize, width, height)
    if grids["A"]["tokens"] >= grids["plus18"]["tokens"] or grids["plus18"]["tokens"] >= grids["double"]["tokens"]:
        rejected["stock_higher_grid_did_not_increase"] += 1
        return []
    tags = {}
    visible_tokens = Counter()
    for tag in root.find_all(attrs={"tid": True}):
        tid = tag["tid"]
        rect = meta.get(tid, {}).get("rect")
        if not rect:
            continue
        leaf = xyxy(rect, origin)
        if not interior(leaf, width, height):
            continue
        direct = " ".join(tag.find_all(string=True, recursive=False))
        if "font" in meta[tid]:
            visible_tokens.update(text_words(direct))
        if not tag.find():
            if tid in tags:
                raise ValueError(f"A visible leaf ID occurs twice on page {page}")
            tags[tid] = exact_tag_text(tag), tag.name, leaf, rect

    candidates = []
    readings = {}
    one_per_template = set()
    for qa in sorted(questions, key=lambda row: rank(row["question_id"])):
        tid = qa["tag_id"]
        answer = qa["answer"]
        if tid not in tags or tags[tid][0] != answer or visible_tokens[answer.casefold()] != 1:
            rejected["literal_or_visible_occurrence"] += 1
            continue
        _, tag_name, leaf, rect = tags[tid]
        if tid not in readings:
            readings[tid] = word_ink(image, leaf, meta[tid], len(answer))
        support = readings[tid]
        if support is None:
            rejected["no_plausible_css_ink_support"] += 1
            continue
        bbox, ink = support
        projected = ink["ink_height_source_px"] * grids["A"]["grid"][1] * 14 / height
        band = next((key for key, bounds in BANDS.items() if bounds[0] <= projected < bounds[1]), None)
        if band is None:
            rejected["outside_projected_height_bands"] += 1
            continue
        template = f"{site}/slot-{qa['question_id'][9:]}"
        if template in one_per_template:
            continue
        one_per_template.add(template)
        candidates.append({**qa, "id": f"websrc_{qa['question_id']}", "parent": f"WebSRC:{site}:{page}",
                           "dataset": DATASET, "source_wh": [width, height], "gold": answer, "site": site,
                           "template_id": template, "candidate_band": band, "band_rank": rank(band, site, page, qa['question_id']),
                           "source_page_id": page, "bbox_xyxy": bbox,
                           "bbox_normalized_xyxy": [value / ([width, height][i % 2]) for i, value in enumerate(bbox)],
                           "leaf_bbox_xyxy": leaf, "leaf_rect_document": rect, "leaf_tag_name": tag_name,
                           "segment_root_tid": root["tid"], "segment_rect_document": origin,
                           "segment_top_left_document_xy": [origin["x"], origin["y"]],
                           "segment_crop_bottom_or_rounding_px": max(0., origin["height"] - height),
                           "projected_word_height_A": projected, **ink, "geometry": grids,
                           "grid_A": grids["A"]["grid"], "grid_plus18": grids["plus18"]["grid"],
                           "grid_2x": grids["double"]["grid"], "members": members})
    return candidates


def fingerprint(blob):
    info = visual_identity(blob)
    thumb = np.asarray(native_rgb(blob).convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.int16)
    return info, thumb


def historical_sources():
    boards = []
    for root in (OUTPUTS, LEGACY / "Qwen_vl/outputs"):
        tracked = [*root.glob("*/*screenqa*/raw"), *root.glob("*/*screenspot*/originals"),
                   *root.glob("*/*visualweb*/raw"), *root.glob("*/*websrc*/raw")]
        for directory in tracked:
            boards.extend(path for path in directory.rglob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    near, identities, pins = NearIndex(), set(), {}
    for path in sorted(set(boards)):
        blob = path.read_bytes()
        info = visual_identity(blob)
        digest = info["image_sha256"]
        pins[str(path)] = digest
        identities.update((digest, info["pixel_sha256"], info["qwen_rgb_pixel_sha256"]))
        near.add(info["dhash64"], info["image_size"], str(path))
    return near, identities, pins


def select(pool, archive, known, history):
    by_band_site = defaultdict(list)
    for row in pool:
        by_band_site[row["candidate_band"], row["site"]].append(row)
    for bucket in by_band_site.values():
        bucket.sort(key=lambda row: row["band_rank"], reverse=True)
    selected, audits, comparisons = [], [], []
    seen, site_count, host_count, template_count = set(), Counter(), Counter(), Counter()
    for band, max_count in LIMITS.items():
        kept = 0
        sites = sorted({site for region, site in by_band_site if region == band}, key=lambda site: rank(band, site))
        while kept < max_count and any(by_band_site[band, site] for site in sites):
            for site in sites:
                if kept >= max_count:
                    break
                bucket = by_band_site[band, site]
                while bucket and site_count[site] < LIMIT_SITE:
                    row = bucket.pop()
                    parent, template = row["parent"], row["template_id"]
                    if parent in seen or template_count[template] >= LIMIT_TEMPLATE:
                        continue
                    members = row["members"]
                    page_lines = archive.read(members["txt"]).decode("utf-8-sig").splitlines()
                    urls = [line for line in page_lines if line.startswith(("https://", "http://"))]
                    if len(urls) != 1 or not (hostname := urlsplit(urls[0]).hostname):
                        audits.append({"parent": parent, "reason": "unbound_page_url"})
                        continue
                    if host_count[hostname] >= LIMIT_SITE:
                        continue
                    blob = archive.read(members["png"])
                    info, thumb = fingerprint(blob)
                    digests = {info["image_sha256"], info["pixel_sha256"], info["qwen_rgb_pixel_sha256"]}
                    historical = known.match(info["dhash64"], info["image_size"])
                    near_duplicate = next((id_ for old, old_thumb, id_ in comparisons
                                           if abs(math.log((old["image_size"][0] / old["image_size"][1]) /
                                                           (info["image_size"][0] / info["image_size"][1]))) <= math.log(1.03)
                                           and (int(old["dhash64"], 16) ^ int(info["dhash64"], 16)).bit_count() <= 3
                                           and np.abs(old_thumb - thumb).mean() <= 1.5), None)
                    if digests & history or historical or near_duplicate:
                        audits.append({"parent": parent, "reason": "exact_or_perceptual_exposure", "historical": historical,
                                       "near_panel_duplicate": near_duplicate})
                        seen.add(parent)
                        continue
                    comparisons.append((info, thumb, parent))
                    history.update(digests)
                    seen.add(parent)
                    template_count[template] += 1
                    site_count[site] += 1
                    host_count[hostname] += 1
                    kept += 1
                    selected.append({**row, "image_sha256": info["image_sha256"], "source_visual_identity": info,
                                     "source_url": urls[0], "source_hostname": hostname})
                    break
                if site_count[site] >= LIMIT_SITE:
                    bucket.clear()
    return selected, audits


def intake(out):
    if (out / "freeze.json").exists():
        print(verify_freeze(out), flush=True)
        return
    sources = {key: out / "source_cache" / key for key in PINS}
    if any(sha(path) != PINS[key] for key, path in sources.items()):
        raise ValueError("The official archive or answer blob does not match the pinned release")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    from qwen_vl_utils import smart_resize

    known, history, exposures = historical_sources()
    excluded, pool, comparison_counts = Counter(), [], defaultdict(Counter)
    files = list(sources.values()) + [Path(copy2(__file__, out)), Path(smart_resize.__code__.co_filename),
                                     Path(plan_geometry.__code__.co_filename)]
    with ZipFile(sources[ARCHIVE]) as archive:
        questions, _ = index_questions(archive, json.loads(sources[ANSWERS].read_bytes()))
        for (site, page), qa in sorted(questions.items()):
            rows = page_candidates(archive, site, page, qa, smart_resize, excluded)
            pool.extend(rows)
            for band in {row["candidate_band"] for row in rows}:
                comparison_counts[site][band] += 1
        print("Geometry-eligible parents by site and band", dict(comparison_counts), flush=True)
        good, audit = select(pool, archive, known, history)
        for row in good:
            directory = out / "sources" / row["site"].replace("/", "_")
            directory.mkdir(parents=True, exist_ok=True)
            for suffix, member in row["members"].items():
                target = directory / f"{row['source_page_id']}.{suffix}"
                target.write_bytes(archive.read(member))
                files.append(target)
                row[{"png": "image_path", "html": "html_path", "json": "metadata_path", "txt": "page_receipt_path"}[suffix]] = str(target)
            if sha(Path(row["image_path"])) != row["image_sha256"]:
                raise ValueError("Source image changed during export")
    report = out / "manifest.json"
    save(report, {"dataset": DATASET, "revision": REVISION, "source_base_url": SOURCE, "archive_sha256": PINS[ARCHIVE],
                  "author_question_provenance": ("Publisher-provided human template rewrites transferred by the authors to "
                                                 "homologous real page segments. Group by site and numeric question slot "
                                                 "proxy, whose cross-site meaning is unspecified."),
                  "source_counts": {"site_ids": 10, "pages": 985, "questions": 40357, "candidate_parents": len({r['parent'] for r in pool}),
                                    "candidate_qa": len(pool), "selected": len(good)},
                  "geometry_candidate_parents_by_site_band": comparison_counts,
                  "selected_bands": dict(Counter(row["candidate_band"] for row in good)),
                  "selected_site_counts": dict(Counter(row["site"] for row in good)),
                  "selected_hostname_counts": dict(Counter(row["source_hostname"] for row in good)),
                  "scope": ("Blind to OCR and model outcomes. Exact author PNG, QA and DOM custody. The single visible DOM "
                            "literal has plausible native-pixel CSS foreground ink. This is a word-support proxy with "
                            "two pixel padding, pending independent open raster reading. Source boxes are crop-relative."),
                  "selection_seed": SALT, "band_limits": LIMITS, "bands_projected_ink_height_A": BANDS,
                  "max_per_site_or_page_hostname": LIMIT_SITE, "max_per_template_slot": LIMIT_TEMPLATE,
                  "registered_browser_mobile_reference_hashes": exposures,
                  "exclusion_counts": dict(excluded), "identity_audit_rejections": audit, "items": good,
                  "ocr_used": False, "gpu_requests": 0, "training": False})
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path)} for path in [report, *files]]})
    print("Frozen", verify_freeze(out), len(good), dict(Counter(row["site"] for row in good)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    intake(parser.parse_args().out.resolve())
