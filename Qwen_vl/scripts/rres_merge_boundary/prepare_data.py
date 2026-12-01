"""Freeze real TextVQA and paired edited-year panels before generation."""

from __future__ import annotations

import argparse
from collections import Counter
import io
from pathlib import Path
import random
import re

from PIL import Image, ImageChops, ImageDraw, ImageFont
import pyarrow.parquet as pq

from scripts.rres_repair.common import read, sha
from scripts.rres_repair.prepare import (FULL_RUN, PROMPT_SUFFIX, RESERVED, TEXT_SOURCE, Registry, identity_rows,
                                         image_metadata, image_payloads, load_history, order, save, write_new)

from .common import BASE, CROP, DEFAULT_RUN, OUTPUTS, PANEL_COUNTS
from .phase import Layout


SEED = 2026112002
SOURCE = TEXT_SOURCE.with_name('train-00018-of-00020.parquet')
SOURCE_SHA = '24e6f08c2705487b879e43408deb2ae4d6dbf53421c5aa37a2be9b5c388e3bf2'
FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf')
TEXT_QUESTION = re.compile(r'\b(?:say|says|read|reads|written|spell|word|text|name|brand|letter|number|year|date)\b', re.I)
SINGLE_FIELD = re.compile(r'[a-z0-9][a-z0-9.\-]{1,19}', re.I)
SOURCE_SIDE = 1024
NATIVE_SIDE = 448


def select_train(run):
    if sha(SOURCE) != SOURCE_SHA:
        raise ValueError('The pinned TextVQA TRAIN shard differs from the recorded bytes')
    parquet = pq.ParquetFile(SOURCE)
    columns = ['image_id', 'question_id', 'question', 'set_name', 'answers', 'ocr_tokens']
    candidates = []
    for position, raw in enumerate(parquet.read(columns=columns).to_pylist()):
        votes = raw['answers']
        if raw['set_name'] != 'train' or len(votes) != 10:
            raise ValueError('Expected original TextVQA TRAIN ten-vote annotation')
        if not TEXT_QUESTION.search(raw['question']):
            continue
        counts = Counter(vote.strip().lower() for vote in votes)
        ocr = {word.strip().lower() for word in raw['ocr_tokens'] or []}
        if not any(count >= 3 and SINGLE_FIELD.fullmatch(word) and word in ocr for word, count in counts.items()):
            continue
        uid = f"TextVQA_TRAIN_{raw['question_id']}"
        pid = f"TextVQA_TRAIN:image:{raw['image_id']}"
        candidates.append(({
            'id': uid, 'parent': pid, 'source_image_id': raw['image_id'],
            'source_parquet': str(SOURCE), 'source_row': position,
            'prompt': raw['question'] + PROMPT_SUFFIX,
        }, votes))
    candidates.sort(key=lambda pair: order(SEED, pair[0]['parent'], pair[0]['id']))
    hard = Registry()
    for source in (FULL_RUN / 'data/inventory.json', RESERVED, BASE / 'data/train_manifest.json'):
        for row in identity_rows(read(source)):
            hard.add(row, str(source))
    history, coverage = load_history(OUTPUTS, [run, FULL_RUN])
    used = Registry()
    selected, rejections = [], []
    for start in range(0, len(candidates), 32):
        group = candidates[start:start + 32]
        payloads = image_payloads([item for item, _ in group])
        for item, votes in group:
            payload = payloads[(str(SOURCE), item['source_row'])]
            metadata = image_metadata(payload)
            identity = dict(item, **metadata)
            match = hard.matches(identity) or history.matches(identity) or used.matches(identity)
            if match:
                rejections.append({'id': item['id'], 'match': match})
                continue
            used.add(identity, item['id'])
            selected.append((item, votes, payload, metadata))
            if len(selected) == PANEL_COUNTS['train']:
                return selected, {'candidate_rows': len(candidates), 'rejected': rejections,
                                  'history': coverage, 'hard': hard.summary()}
    raise ValueError(f'Insufficient eligible TRAIN parents: {len(selected)}')


def render_numeric(run):
    layout = Layout(NATIVE_SIDE // 14, NATIVE_SIDE // 14, tuple(range((NATIVE_SIDE // 28) ** 2)))
    font_sizes = (29, 32, 35)
    items, labels, proofs = [], {}, []
    for index in range(PANEL_COUNTS['numeric'] // 2):
        rng = random.Random(f'rres-merge-edit-20261120:{index}')
        axis = 'left' if index % 2 == 0 else 'up'
        within = 'native' if index % 4 < 2 else axis
        across = axis if within == 'native' else 'native'
        side = 'left' if index % 8 < 4 else 'right'
        group = f'numeric_{index:02d}'
        years = [str(rng.randint(1901, 2026))]
        replacements = [str(i) for i in range(10) if str(i) != years[0][-1]]
        years.append(years[0][:-1] + rng.choice(replacements))
        other_year = str(rng.choice([i for i in range(1901, 2027) if str(i) not in years]))
        style = index // 8
        font = ImageFont.truetype(str(FONT), font_sizes[style])
        foreground, card_bg, paper_bg = [
            ('#222022', '#fbf4dc', '#7c776d'), ('#18333d', '#e9efec', '#626870'), ('#fff0cc', '#213b51', '#b9ad93'),
        ][style]
        board = Image.new('RGB', (SOURCE_SIDE, SOURCE_SIDE), paper_bg)
        draw = ImageDraw.Draw(board)
        # Keep field boxes and changed patches far from the cyclic outer seam.
        base_x = int(side == "right") * 224 + 84
        target_x = base_x + (14 if axis == 'left' and across == axis else 0)
        target_y = 224 + (14 if axis == 'up' and across == axis else 0)
        if axis == 'left':
            target_y += 7
        if axis == 'up':
            target_x += 7
        digit_box = font.getbbox('0', anchor='lt')
        scale = SOURCE_SIDE / NATIVE_SIDE
        digit_x = round(target_x * scale - (digit_box[0] + digit_box[2]) / 2)
        text_y = round(target_y * scale - (digit_box[1] + digit_box[3]) / 2)
        text_x = round(digit_x - font.getlength('000'))
        other_x = text_x + round(224 * scale) * (1 if side == 'left' else -1)
        for x0 in (text_x, other_x):
            draw.rounded_rectangle((x0 - 48, text_y - 39, x0 + 146, text_y + 60),
                                   radius=12, fill=card_bg, outline=foreground, width=2)
        draw.text((other_x, text_y), other_year, fill=foreground, font=font, anchor='lt')
        images = []
        question = (
            f'What year is printed on the {side} card?',
            f'Read the four-digit year from the {side} card.',
            f'What is the year shown in the card on the {side}?',
        )[style]
        for edit, year in enumerate(years):
            image = board.copy()
            ImageDraw.Draw(image).text((text_x, text_y), year, fill=foreground, font=font, anchor='lt')
            uid = f'{group}_{edit}'
            path = run / 'data/images' / f'{uid}.png'
            payload = io.BytesIO()
            image.save(payload, format='PNG')
            write_new(path, payload.getvalue())
            images.append(image)
            items.append({'id': uid, 'parent': group, 'panel': 'numeric',
                          'image_path': str(path), 'image_sha256': sha(path), 'prompt': question + PROMPT_SUFFIX})
            labels[uid] = {'answer': year}
        diff = ImageChops.difference(*images).getbbox()
        if diff is None or diff[0] < digit_x - 1 or diff[2] > digit_x + digit_box[2] + 1:
            raise ValueError(f'{group} changed outside the final digit: {diff}')
        bbox = [value / scale for value in diff]
        across_cut = layout.crossing(bbox, across)
        within_cut = layout.crossing(bbox, within)
        target_axis = int(axis == 'up')
        if within_cut[target_axis] or not across_cut[target_axis]:
            raise ValueError(f'{group} edit does not cross the intended merger boundary: {bbox}')
        proofs.append({'parent': group, 'glyph_bbox_source': diff, 'glyph_bbox_rres': bbox,
                       'within': within, 'across': across, 'changed_axis': axis,
                       'other_year_unchanged': other_year, 'quadrant': side})
    return items, labels, proofs


def prepare(run=DEFAULT_RUN):
    run = Path(run).resolve()
    selected, identity_audit = select_train(run)
    items, targets = [], {}
    for item, votes, payload, metadata in selected:
        path = run / 'data/images' / (metadata['image_sha256'] + metadata['suffix'])
        write_new(path, payload)
        uid = item['id']
        items.append({'id': uid, 'parent': item['parent'], 'image_path': str(path), 'panel': 'train',
                      'prompt': item['prompt'], 'image_sha256': metadata['image_sha256']})
        targets[uid] = {'answers': votes, 'answer_raw': repr(votes), 'options': {}}
    roi_items = read(CROP / 'panel.json')['items']
    roi_labels = read(CROP / 'targets_private.json')['targets']
    proofs = {'roi': {}, 'numeric': None}
    for row in roi_items:
        if row['dataset'] != 'TextVQA_VAL':
            continue
        path = Path(row['image_path'])
        if sha(path) != row['image_sha256']:
            raise ValueError('Existing ROI image bytes disagree with prior run')
        new_path = run / 'data/images' / (row['image_sha256'] + path.suffix)
        write_new(new_path, path.read_bytes())
        uid = row['id']
        items.append({'id': uid, 'parent': row['parent'], 'image_path': str(new_path), 'panel': 'roi',
                      'prompt': row['prompt'], 'image_sha256': row['image_sha256']})
        targets[uid] = roi_labels[uid]
        proofs['roi'][uid] = {'roi': row['roi'], 'context_wh': row['context_wh'], 'historical_role': row['role']}
    numeric, numeric_targets, proofs['numeric'] = render_numeric(run)
    items.extend(numeric)
    targets.update(numeric_targets)
    if Counter(item['panel'] for item in items) != PANEL_COUNTS:
        raise ValueError('Unexpected prepared panel counts')
    if len({item['id'] for item in items}) != len(items) or len({item['image_sha256'] for item in items}) != len(items):
        raise ValueError('Duplicate sample or image identity in the new panel')
    save(run / 'data/manifest.json', items)
    save(run / 'data/targets_private.json', targets)
    save(run / 'data/geometry_private.json', proofs)
    save(run / 'data/selection_audit.json', {
        **identity_audit, 'train_source': str(SOURCE), 'source_sha256': SOURCE_SHA,
        'font_path': str(FONT), 'font_sha256': sha(FONT), 'seed': SEED,
        'selected_train_rows': [dict(item, image_sha256=metadata['image_sha256'])
                                for item, _, _, metadata in selected],
    })
    print(f'Prepared {Counter(item["panel"] for item in items)}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    prepare(parser.parse_args().run)
