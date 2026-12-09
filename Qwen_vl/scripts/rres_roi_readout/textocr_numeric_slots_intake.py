"""Freeze an answer-outcome-blind TextOCR paired printed-digit slot roster."""

from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import combinations, product
from math import isfinite, log
from pathlib import Path
import re
from shutil import copy2
import unicodedata

from scripts.rres_repair.common import save, sha, verify_freeze
from scripts.rres_roi_readout import operational_confirm_candidates as operational
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as local
from scripts.rres_roi_readout import textvqa_dual_union_census as history
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = operational.RUN.with_name('cpu_textocr_numeric_slots_intake_20261203')
SALT = 'textocr-natural-two-numerals-slot-readout-86k-20261203'
LIMITS = (16, 24)
NUM = re.compile(r'(?<![\w\d.,])(?:[$€£])?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w\d.,/])')


def rank(*parts):
    return sha256('/'.join((SALT, *map(str, parts))).encode()).hexdigest()


def lexical(text):
    return unicodedata.normalize('NFKC', text).strip()


def coefficient(text):
    return Decimal(text.strip('$€£%').replace(',', ''))


def format_key(word):
    text = lexical(word['text'])
    if not NUM.fullmatch(text) or text[0] in '$€£':
        return None
    body = text.rstrip('%').replace(',', '')
    front, _, decimal = body.partition('.')
    if (not 2 <= len(front + decimal) <= 6 or len(front) > 1 and front.startswith('0')
            or not decimal and len(front) == 4 and 1700 <= int(front) <= 2199):
        return None
    return (len(front), len(decimal), text.endswith('%'), ',' in text)


def admissible_word(word, frame):
    x, y, w, h = word['bbox']
    polygon = word['points']
    return (w >= 7 and h >= 6 and .5 <= w / h <= 12 and 0 <= x < x + w <= frame[0] and 0 <= y < y + h <= frame[1]
            and len(polygon) >= 6 and len(polygon) % 2 == 0
            and all(isfinite(t) and 0 <= t <= frame[i % 2] for i, t in enumerate(polygon)))


def context(frame, renderer):
    # A stock Qwen3 canvas made of 32×32 merged-cell footprints, preserving the fixed 70-token budget.
    w, h = frame
    grids = [(k, 70 // k) for k in range(1, 71) if 70 % k == 0]
    cols, rows = min(grids, key=lambda rc: abs(log((rc[0] / rc[1]) / (w / h))))
    canvas = (32 * cols, 32 * rows)
    fitted = renderer.fitted_size(w, h, canvas)
    coverage = fitted[0] * fitted[1] / (canvas[0] * canvas[1])
    return {'grid_hw': [rows, cols], 'canvas_wh': canvas, 'fitted_wh': fitted,
            'origin_xy': [(outer - inside) // 2 for outer, inside in zip(canvas, fitted, strict=True)],
            'image_fraction': coverage, 'visual_k': 70}


def intersection(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def eligible_pair(parent, ocr, ann_ids, frame, global_layout, renderer, counts):
    words = [{'id': uid, 'text': ocr[uid]['utf8_string'], 'bbox': ocr[uid]['bbox'], 'points': ocr[uid]['points']}
             for uid in ann_ids if ocr[uid]['utf8_string'].strip() and all(isfinite(v) for v in ocr[uid]['bbox'])
             and min(ocr[uid]['bbox'][2:]) > 0]
    mentions = Counter(coefficient(m.group()) for word in words for m in NUM.finditer(lexical(word['text'])))
    choices = []
    for word in words:
        fmt = format_key(word)
        if fmt is None or not admissible_word(word, frame) or mentions[coefficient(lexical(word['text']))] != 1:
            continue
        height = word['bbox'][3] * global_layout['fitted_wh'][1] / frame[1]
        if not 2.0 <= height <= 10.0:
            continue
        choices.append({'id': word['id'], 'value': word, 'format': fmt, 'context_glyph_height': height})
    pairs = [(a, b) for a, b in combinations(choices, 2) if a['format'] == b['format']]
    if not pairs:
        counts['no_unique_same_format_pair_in_height_range'] += 1
        return None
    counts['has_distinct_same_format_metadata_pair'] += 1
    layouts = {word['id']: local.numeric_layouts(word, words, frame, renderer) for word in choices}
    for a, b in sorted(pairs, key=lambda pair: (rank(parent, pair[0]['id'], pair[1]['id']), pair[0]['id'], pair[1]['id'])):
        for left, right in product(layouts[a['id']], layouts[b['id']]):
            if not intersection(left['source_box'], right['source_box']):
                return [{**a, 'layout': left}, {**b, 'layout': right}]
    counts['same_format_without_two_clean_native_local_views'] += 1
    return None


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    _, groups, shard_pins, ocr = operational.load_metadata()
    registry, receipt = history.historical_registry(groups)
    renderer = frozen_renderer()
    counts = Counter()
    pool = []
    for parent, images in sorted(groups.items()):
        counts['textvqa_train_parents'] += 1
        if parent not in ocr['imgToAnns'] or parent not in ocr['imgs']:
            counts['no_textocr_annotations'] += 1
            continue
        counts['textvqa_train_parents_with_author_textocr'] += 1
        if registry.reason(parent):
            counts['parent_id_already_exposed_or_reserved'] += 1
            continue
        source = ocr['imgs'][parent]
        frame = [source['width'], source['height']]
        if min(frame) < 96 or max(frame) / min(frame) > 5 or source['set'] != 'train':
            counts['invalid_source_frame'] += 1
            continue
        layout = context(frame, renderer)
        if layout['image_fraction'] < .80:
            counts['whole70_canvas_under_80pct_content'] += 1
            continue
        pair = eligible_pair(parent, ocr['anns'], ocr['imgToAnns'][parent], frame, layout, renderer, counts)
        if pair is None:
            continue
        matching = sorted((row for row in images if [row['image_width'], row['image_height']] == frame),
                          key=lambda row: row['question_id'])
        if not matching:
            counts['official_photo_locator_dimensions_mismatch'] += 1
            continue
        pointer = matching[0]
        pool.append({'parent': f'TextOCR:TRAIN:{parent}', 'source_image_id': parent, 'source_rank': rank(parent),
                     'author_image_name': source['file_name'], 'source_wh': frame, 'context70': layout,
                     'source_locator_only': {key: pointer[key] for key in ('source_parquet', 'source_row', 'question_id')},
                     'words': pair})
    pool.sort(key=lambda row: (row['source_rank'], row['parent']))
    roster = [{**row, 'rank': index, 'metadata_panel': 'primary' if index <= LIMITS[0] else 'reserve'}
              for index, row in enumerate(pool[:LIMITS[1]], 1)]
    if len({row['parent'] for row in roster}) != len(roster):
        raise ValueError('Roster includes duplicated source parents')
    OUT.mkdir(exist_ok=False)
    report = OUT / 'report.json'
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    manifest = OUT / 'manifest.json'
    save(manifest, {'study': 'Real printed TextOCR numerals with explicit physical image-slot prompts',
                    'scope': 'Images in TextVQA TRAIN joined only as source byte locators. Neither original questions nor official QA answers determine membership or are posed. This is not an original-question generalization study.',
                    'source_rank_salt': SALT, 'fixed_metadata_primary_parents_max': LIMITS[0], 'fixed_total_parents_max': LIMITS[1],
                    'positional_prompt_template': 'The first image is the whole photo. Read the main printed numeral from the {second/third} image. Return only the numeral printed in that image.',
                    'eligibility': 'Distinct unique author-annotated values, identical signless digit/decimal/comma/percent format, no straightforward year, 2–10 projected pixels in real candidate context, disjoint clean fixed eight-token local layouts, no already registered parent ID. Unannotated duplicate text and raster exposure remain to be checked.',
                    'items': roster, 'vlm_requests': 0, 'image_column_reads': 0})
    save(report, {'history_metadata': receipt, 'metadata_shard_sha256_from_prior_source_contract': shard_pins,
                  'selection_stage_counts': dict(counts), 'eligible_metadata_parents': len(pool),
                  'fixed_candidate_parents': len(roster), 'fixed_primary_candidates': min(LIMITS[0], len(roster)),
                  'prior_exposure_stage': 'Checked registered parent IDs through inherited and current identity inventories before metadata eligibility; physical exact/near duplicates and whole-image word uniqueness still pending.',
                  'original_photo_reads': 0, 'model_output_reads': 0, 'gpu_requests': 0})
    files = (manifest, report, code, operational.pilot.OCR, operational.pilot.TRAIN_PIN, RENDERER,
             Path(operational.__file__), Path(history.__file__), Path(local.__file__))
    save(OUT / 'freeze.json', {'files': [pin(path) for path in files]})
    print(verify_freeze(OUT), len(pool), len(roster), dict(counts), flush=True)


if __name__ == '__main__':
    main()
