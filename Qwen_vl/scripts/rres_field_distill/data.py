"""Prepare fresh real-image TextVQA and source-localized TextOCR edits on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pyarrow.parquet as pq

from scripts.rres_repair.common import OLD_RUN as FULL_RUN, ROOT
from scripts.rres_repair.prepare import (
    PROMPT_SUFFIX, TEXT_REVISION, image_metadata, load_history, order, save, sha256, write_new,
)

RUN = ROOT / 'Qwen_vl/outputs/rres_field_distill/run_20261122'
TEXT = Path('/data/models/huggingface/hub/datasets--lmms-lab--TextVQA/snapshots') / TEXT_REVISION / 'data'
OCR_URL = 'https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_train.json'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
SEED = 20261122
COUNTS = dict(gate=32, train_field=80, train=192, validation=48, test=768, chart=384)
COLORS = re.compile(r'\b(?:red|blue|green|orange|yellow|purple|black|grey|gray|pink|colou?r)\b', re.I)
FIELD_QUERY = re.compile(r'\b(?:says?|read|written|printed|number|year|date|price|cost|brand|letters?|words?|name|text|label|address|telephone|phone|score|time|digit|code|expiration|expire)\b', re.I)
FIELD_EXCLUDE = re.compile(r'\b(?:how many|how much|difference|before|after|added|add together|subtract|divided|multiplied|contains the letter|begins with|starts with|ends with|spelled|spell|what colou?r|which colou?r|what kind|what type|gender|serial number|phone|telephone|address)\b', re.I)
WORD = re.compile(r'[A-Za-z]{2,12}\Z')
NUMBER = re.compile(r'[0-9]{1,8}(?:[.,:/-][0-9]{1,5}){0,2}\Z')
FORMAT = str.maketrans({**{char: 'a' for char in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'},
                        **{char: '9' for char in '0123456789'}})


def norm(text):
    return ' '.join(text.casefold().strip().split())


def parent_row(raw):
    return {'source_row': raw['source_row'], 'source_parquet': raw['source_parquet'],
            'dataset': 'TextVQA_TRAIN', 'source_image_id': raw['image_id'],
            'parent': 'TextVQA:image:' + raw['image_id'], 'id': 'TextVQA_TRAIN_' + str(raw['question_id']),
            'question': raw['question'], 'prompt': raw['question'] + PROMPT_SUFFIX,
            'answers': raw['answers'], 'training_answer': majority(raw['answers'])[0]}


def majority(answers):
    votes = Counter(norm(value) for value in answers)
    winner = min(votes, key=lambda value: (-votes[value], value))
    return winner, votes[winner]


def field_type(value):
    return 'numeric' if NUMBER.fullmatch(value) else 'word' if WORD.fullmatch(value) else None


def text_candidates(paths):
    result = defaultdict(list)
    for path in paths:
        rows = pq.ParquetFile(path).read(columns=[
            'image_id', 'question_id', 'question', 'answers', 'image_width', 'image_height', 'set_name']).to_pylist()
        for position, row in enumerate(rows):
            if row['set_name'] != 'train' or len(row['answers']) != 10:
                raise ValueError(f'Incorrect official TextVQA TRAIN source at {path}:{position}')
            if not all(isinstance(value, str) and value.strip() for value in row['answers']):
                continue
            row.update(source_parquet=str(path), source_row=position)
            result[row['image_id']].append(row)
    return result


def rect(annotation, width, height):
    x, y, w, h = annotation['bbox']
    return (max(0, math.floor(x)), max(0, math.floor(y)),
            min(width, math.ceil(x + w)), min(height, math.ceil(y + h)))


def area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def intersect(left, right):
    return area((max(left[0], right[0]), max(left[1], right[1]),
                 min(left[2], right[2]), min(left[3], right[3])))


def isolated_box(index, boxes, width, height):
    x0, y0, x1, y1 = boxes[index]
    w, h = x1 - x0, y1 - y0
    if not (13 <= w <= 0.25 * width and 8 <= h <= 0.10 * height and 0.66 <= w / h <= 13):
        return None
    pad = 1 if h < 24 else 2
    box = (x0-pad, y0-pad, x1+pad, y1+pad)
    if min(x0, y0, width-x1, height-y1) < pad + 3:
        return None
    if any(intersect(box, other) > 0 for j, other in enumerate(boxes) if j != index):
        return None
    return box


def horizontal_quad(annotation):
    polygon = np.asarray(annotation['points'], dtype=float).reshape((-1, 2))
    if len(polygon) != 4:
        return False
    width = float(annotation['bbox'][2])
    edge = np.roll(polygon, -1, axis=0) - polygon
    return sum(abs(x) >= 0.53 * width and abs(y) <= 0.29 * abs(x) for x, y in edge) == 2


def replacement_values(ocr):
    counts = Counter(annotation['utf8_string'] for annotation in ocr['anns'].values()
                     if field_type(annotation['utf8_string']))
    words = defaultdict(dict)
    for value, count in counts.items():
        if count >= 2:
            words[(field_type(value), value.translate(FORMAT))][norm(value)] = value
    return words


def choose_replacement(value, allowed, known, available):
    value_norm = norm(value)
    pool = available[(field_type(value), value.translate(FORMAT))]
    excluded = known | allowed | {value_norm}
    matches = []
    for index, previous in enumerate(value_norm):
        alphabet = '0123456789' if previous.isdigit() else 'abcdefghijklmnopqrstuvwxyz' if previous.isalpha() else ''
        for character in alphabet:
            label = value_norm[:index] + character + value_norm[index+1:]
            if label in pool and label not in excluded:
                matches.append(pool[label])
    if not matches:
        matches = [candidate for label, candidate in pool.items() if label not in excluded][:40]
    if not matches:
        return None
    replacement = min(matches, key=lambda candidate: order(SEED, 'replacement', value, candidate))
    if value.isupper():
        return replacement.upper()
    if value.islower():
        return replacement.lower()
    if value.istitle():
        return replacement.title()
    return replacement


def find_fields(groups, ocr):
    available = replacement_values(ocr)
    result = []
    for source_id, rows in groups.items():
        ann_ids = ocr['imgToAnns'].get(source_id, [])
        if len(ann_ids) < 2:
            continue
        dims = ocr['imgs'][source_id]
        width, height = dims['width'], dims['height']
        annotations = [ocr['anns'][ann_id] for ann_id in ann_ids]
        boxes = [rect(annotation, width, height) for annotation in annotations]
        values = [norm(annotation['utf8_string']) for annotation in annotations]
        known = set(values)
        for raw in rows:
            question = raw['question']
            lower = question.strip().casefold()
            if not lower.startswith(('what ', 'which ')) or not FIELD_QUERY.search(question) or FIELD_EXCLUDE.search(question):
                continue
            answer, votes = majority(raw['answers'])
            if votes < 8 or not field_type(answer) or values.count(answer) != 1 or re.search(r'\b' + re.escape(answer) + r'\b', lower):
                continue
            allowed = {norm(value) for value in raw['answers']}
            index = values.index(answer)
            target = isolated_box(index, boxes, width, height)
            if target is None or not horizontal_quad(annotations[index]):
                continue
            target_word = annotations[index]['utf8_string']
            replacement = choose_replacement(target_word, allowed, known, available)
            if replacement is None or re.search(r'\b' + re.escape(norm(replacement)) + r'\b', lower):
                continue
            distractors = []
            w, h = target[2]-target[0], target[3]-target[1]
            for j, word in enumerate(values):
                if j == index or word in allowed or field_type(word) != field_type(answer):
                    continue
                other = isolated_box(j, boxes, width, height)
                if other is None or not horizontal_quad(annotations[j]):
                    continue
                other_text = annotations[j]['utf8_string']
                if abs(len(other_text) - len(target_word)) > 2 or norm(other_text) == norm(replacement):
                    continue
                dw, dh = other[2]-other[0], other[3]-other[1]
                if not (0.55 <= dw/w <= 1.8 and 0.63 <= dh/h <= 1.57):
                    continue
                distance = math.hypot((other[2]+other[0]-target[2]-target[0])/2,
                                      (other[3]+other[1]-target[3]-target[1])/2)
                if distance > min(400, math.hypot(width, height)*0.42):
                    continue
                distractors.append((distance + 26*abs(math.log(dw/w)) + 26*abs(math.log(dh/h)), j, other))
            if not distractors:
                continue
            _, other_index, other_box = min(distractors)
            result.append((raw, {'target': {'box': target, 'text': target_word, 'ocr_id': ann_ids[index]},
                                 'distractor': {'box': other_box, 'text': annotations[other_index]['utf8_string'],
                                                'ocr_id': ann_ids[other_index]}, 'replacement': replacement,
                                 'type': field_type(answer), 'ocr_dims': [width, height], 'answer_votes': votes}))
    result.sort(key=lambda pair: order(SEED, 'field', pair[0]['image_id'], pair[0]['question_id']))
    return result


def source_payloads(rows):
    by_path = defaultdict(set)
    for row in rows:
        by_path[row['source_parquet']].add(row['source_row'])
    result = {}
    for path, positions in by_path.items():
        parquet = pq.ParquetFile(path)
        offset = 0
        for index in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(index).num_rows
            selected = positions.intersection(range(offset, offset + count))
            if selected:
                group = parquet.read_row_group(index, columns=['image']).column(0)
                for position in selected:
                    result[(path, position)] = group[position-offset].as_py()['bytes']
            offset += count
    return result


def identity(row, metadata):
    return row | {key: value for key, value in metadata.items() if key != 'suffix'}


def persist(data, row, payload, metadata):
    path = data/'images'/f'{metadata["image_sha256"]}{metadata["suffix"]}'
    write_new(path, payload)
    return identity(row, metadata) | {'image_path': str(path)}


def png(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format='PNG', compress_level=3)
    return buffer.getvalue()


def edit_pixels(rgb, box, replacement):
    """Use exactly the same renderer in both interventions and change one declared box."""
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    context_margin = min(6, x0, y0, rgb.shape[1]-x1, rgb.shape[0]-y1)
    context = rgb[y0-context_margin:y1+context_margin, x0-context_margin:x1+context_margin]
    mask = np.zeros(context.shape[:2], dtype=np.uint8)
    mask[context_margin:-context_margin, context_margin:-context_margin] = 255
    filled = cv2.inpaint(context, mask, 2, cv2.INPAINT_TELEA)
    patch = filled[context_margin:-context_margin, context_margin:-context_margin].copy()
    original = rgb[y0:y1, x0:x1]
    grayscale = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(float)
    bg_light = np.median(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY))
    low, high = np.quantile(grayscale, (0.16, 0.84))
    if max(bg_light-low, high-bg_light) < 20:
        return None
    bright = high-bg_light > bg_light-low
    ink_pixels = original[grayscale >= high] if bright else original[grayscale <= low]
    ink = tuple(map(int, np.median(ink_pixels, axis=0)))
    scale = 4
    font = ImageFont.truetype(str(FONT), 56)
    left, top, right, bottom = font.getbbox(replacement)
    glyph = Image.new('L', (right-left, bottom-top))
    ImageDraw.Draw(glyph).text((-left, -top), replacement, font=font, fill=255)
    margin = max(1, round(h*.09))
    glyph = glyph.resize(((w-2*margin)*scale, (h-2*margin)*scale), Image.Resampling.LANCZOS)
    overlay = Image.new('L', (w*scale, h*scale))
    overlay.paste(glyph, (margin*scale, margin*scale))
    alpha = np.asarray(overlay.resize((w,h), Image.Resampling.LANCZOS), dtype=float)[:, :, None]/255
    output = rgb.copy()
    output[y0:y1, x0:x1] = np.rint(patch*(1-alpha) + np.asarray(ink)*alpha).astype(np.uint8)
    support = np.any(output != rgb, axis=2)
    if not np.any(support) or int(support.sum()) != int(support[y0:y1,x0:x1].sum()):
        raise ValueError('Counterfactual edit has empty or out-of-box RGB support')
    return output, int(support.sum())


def edited_row(data, raw, payload, metadata, field, role):
    with Image.open(io.BytesIO(payload)) as image:
        if list(image.size) != field['ocr_dims'] or image.mode != 'RGB':
            return None
        source = np.asarray(image)
    edits = {}
    for variant, key in (('target_edit', 'target'), ('distractor_edit', 'distractor')):
        edition = edit_pixels(source, field[key]['box'], field['replacement'])
        if edition is None:
            return None
        edits[variant] = edition
    row = persist(data, parent_row(raw) | {'role': role}, payload, metadata)
    variants = {'base': row | {'id': row['id']+'__base', 'edit_kind': 'base'}}
    for variant, (rgb, changed) in edits.items():
        encoded = png(rgb)
        variant_row = persist(data, row | {'id': row['id']+'__'+variant,
            'edit_kind': variant, 'source_image_sha256': row['image_sha256'],
            'source_pixel_sha256': row['pixel_sha256'], 'source_pixels_changed': changed,
            'edited_box_xyxy': field['target' if variant == 'target_edit' else 'distractor']['box']},
            encoded, image_metadata(encoded))
        if variant == 'target_edit':
            variant_row.update(answers=[field['replacement']], training_answer=field['replacement'])
        variants[variant] = variant_row
    return row | {'variants': variants, 'field': field, 'source_wh': metadata['image_size']}


def note(message):
    print('[rres-field-distill data] ' + message, file=sys.stderr, flush=True)


def compose_charts():
    manifest = json.loads((FULL_RUN/'data/manifest.json').read_text())['items']
    labels = json.loads((FULL_RUN/'data/targets_private.json').read_text())['targets']
    rows = []
    for row in manifest:
        if row['dataset'] != 'ChartQA_TEST':
            continue
        target = labels[row['id']]
        split = target['source_annotation_fields']['split']
        answers = target['answers']
        rows.append(row | {'answers': answers, 'training_answer': answers[0], 'chart_split': split,
                           'chart_human_color': split == 'test_human' and bool(COLORS.search(row['question'])),
                           'source_wh': list(Image.open(row['image_path']).size)})
    if len(rows) != 2500 or sum(row['chart_human_color'] for row in rows) != 232:
        raise ValueError('ChartQA official reference or color population changed')
    rows.sort(key=lambda row: order(SEED, 'chart-qa', row['id']))
    return ([row | {'role': 'chart'} for row in rows[:COUNTS['chart']]],
            [row | {'role': 'chart_color'} for row in rows[COUNTS['chart']:] if row['chart_human_color']])


def audit_sheet(data, name, rows):
    """Small anonymous triplet views for independent pixel/label verification."""
    cell_w, cell_h = 132, 69
    columns = 4
    sheet = Image.new('RGB', (3*cell_w*columns, cell_h*math.ceil(len(rows)/columns)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        x, y = (i % columns)*cell_w*3, (i//columns)*cell_h
        field = row['field']
        target, distractor = field['target']['box'], field['distractor']['box']
        draw.text((x+2,y+2), f"{row['id'].rsplit('_',1)[-1]} {field['target']['text']}->{field['replacement']} alt {field['distractor']['text']}", fill='black')
        for j, variant in enumerate(('base','target_edit','distractor_edit')):
            with Image.open(row['variants'][variant]['image_path']) as image:
                for k, box in enumerate((target, distractor)):
                    patch = image.crop(box).convert('RGB')
                    patch.thumbnail((cell_w-4,25))
                    if patch.height < 15:
                        patch = patch.resize((min(cell_w-4,patch.width*2), min(25,patch.height*2)), Image.Resampling.BICUBIC)
                    sheet.paste(patch, (x+j*cell_w+2,y+16+25*k))
    stream = io.BytesIO()
    sheet.save(stream, format='PNG')
    write_new(data/f'{name}.png', stream.getvalue())


def build(run, estimate=False):
    data = run/'data'
    ocr_file = data/'source_cache/TextOCR_0.1_train.json'
    paths = sorted(TEXT.glob('train-*.parquet'))
    if len(paths) != 20:
        raise ValueError('Expected all 20 pinned official TRAIN shards')
    groups = text_candidates(paths)
    with ocr_file.open('rb') as stream:
        ocr = json.load(stream)
    candidates = find_fields(groups, ocr)
    del ocr
    note(f'{len(groups)} TextVQA TRAIN parents, {len(candidates)} eligible aligned field questions in '
         f'{len({raw["image_id"] for raw, _ in candidates})} parents, types '
         f'{dict(Counter(field["type"] for _, field in candidates))}')
    if estimate:
        return

    # Audit all accessible old manifests, including the separately reserved confirm roster.
    history, history_audit = load_history(ROOT/'Qwen_vl/outputs', [run.parent])
    if not any(Path(record['path']).match('*/research20/run_20261116/manifest.json')
               for record in history_audit['files']):
        raise RuntimeError('Preserved research20 confirmation roster was not audited')
    note(f'Historical exclusion index ready: {history.summary()}')
    manifest = {role: [] for role in ('train', 'validation', 'test', 'chart', 'chart_color', 'gate', 'timing')}
    used_bytes, used_pixels, used_parents = set(), set(), set()
    reject = Counter()

    def admissible(source, payload):
        if source['image_id'] in used_parents:
            reject['used_parent'] += 1
            return None
        metadata = image_metadata(payload)
        row = identity(parent_row(source), metadata)
        if row['image_sha256'] in used_bytes or row['pixel_sha256'] in used_pixels:
            reject['exact_duplicate'] += 1
            return None
        match = history.matches(row)
        if match:
            reject['historical'] += 1
            return None
        return metadata

    def take(source, metadata, role, row):
        used_parents.add(source['image_id'])
        used_bytes.add(metadata['image_sha256'])
        used_pixels.add(metadata['pixel_sha256'])
        manifest[role].append(row)

    # Fill the two field sets first. Use hashes assigned before prediction and never replay
    # a parent across the gate, optimizer, model selection or natural test.
    for start in range(0, len(candidates), 100):
        chunk = candidates[start:start+100]
        payloads = source_payloads([raw for raw, _ in chunk])
        for raw, field in chunk:
            role = 'gate' if len(manifest['gate']) < COUNTS['gate'] else 'train'
            if role == 'train' and len(manifest['train']) == COUNTS['train_field']:
                break
            payload = payloads[(raw['source_parquet'], raw['source_row'])]
            metadata = admissible(raw, payload)
            if metadata is None:
                continue
            row = edited_row(data, raw, payload, metadata, field, role)
            if row is None:
                reject['invalid_edit_or_registration'] += 1
                continue
            take(raw, metadata, role, row)
        if len(manifest['train']) == COUNTS['train_field']:
            break
    note(f'Field edits: gate {len(manifest["gate"])}, fit {len(manifest["train"])}, exclusions {dict(reject)}')
    if len(manifest['gate']) != COUNTS['gate'] or len(manifest['train']) != COUNTS['train_field']:
        raise RuntimeError('Insufficient eligible real field edit families for the fixed manifest')

    common = [min(rows, key=lambda raw: order(SEED, 'question', raw['question_id'])) for rows in groups.values()]
    common.sort(key=lambda raw: order(SEED, 'natural', raw['image_id']))
    for start in range(0, len(common), 320):
        chunk = common[start:start+320]
        payloads = source_payloads(chunk)
        for raw in chunk:
            role = next((role for role in ('train','validation','test') if len(manifest[role]) < COUNTS[role]), None)
            if role is None:
                break
            payload = payloads[(raw['source_parquet'], raw['source_row'])]
            metadata = admissible(raw, payload)
            if metadata is not None:
                row = parent_row(raw) | {'role': role, 'source_wh': metadata['image_size']}
                take(raw, metadata, role, persist(data, row, payload, metadata))
        if len(manifest['test']) == COUNTS['test']:
            break
    manifest['chart'], manifest['chart_color'] = compose_charts()
    for role in ('test','chart'):
        one_per_parent = {}
        for row in sorted(manifest[role], key=lambda row: order(SEED, f'timing-{role}', row['id'])):
            one_per_parent.setdefault(row['parent'], row['id'])
        manifest['timing'].extend(list(one_per_parent.values())[:12])
    actual = {role: len(rows) for role, rows in manifest.items()}
    for role in ('gate','train','validation','test','chart'):
        if actual[role] != COUNTS[role]:
            raise RuntimeError(f'Wrong {role} count: {actual[role]} instead of {COUNTS[role]}')
    if actual['timing'] != 24:
        raise RuntimeError('Wrong timing count')
    source_paths = [{'path': str(path), 'sha256': sha256(path)} for path in paths]
    audit_sheet(data, 'field_gate_contact', manifest['gate'])
    audit_sheet(data, 'field_train_contact', [row for row in manifest['train'] if 'variants' in row])
    save(data/'preparation_audit.json', {
        'counts': actual, 'source_textvqa_train': source_paths, 'source_textvqa_revision': TEXT_REVISION,
        'source_textocr': {'path': str(ocr_file), 'sha256': sha256(ocr_file), 'url': OCR_URL},
        'font': {'path': str(FONT), 'sha256': sha256(FONT)}, 'source_textvqa_parents': len(groups),
        'history': history_audit, 'rejected': reject,
        'field_counts': {role: Counter(row['field']['type'] for row in manifest[role] if 'field' in row)
                         for role in ('gate','train')},
        'notes': [
            'No VLM or CUDA called during data preparation. Gate and training edit sets enriched for single OCR literal and matched distractor.',
            'Source originals and natural answers are unchanged. Derived edits are renderer-authored on genuine photos using human TextOCR bounds, with the same replacement string attached to target or distractor. No answer, box or edit hint enters the model prompt.',
            'Visible seams are matched by using the same edit operation in both intervention conditions, and retained as a limitation. Original image always remains untouched.',
            'Text test is one original question per fresh project parent from the complete TRAIN pool after exact-history screening. Basemodel pretraining exposure, near-duplicate and unresolvable historical overlap are unknown.',
            'Overall ChartQA is a deterministic equal-probability hash sample of official question IDs. chart_color contains all other human color questions so the color subgroup can be reported on all 232 labeled questions.',
        ],
    })
    save(data/'manifest.json', manifest)
    note(f'Immutable data prepared: {actual}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, default=RUN)
    parser.add_argument('--estimate', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.run_dir.resolve(), args.estimate)
