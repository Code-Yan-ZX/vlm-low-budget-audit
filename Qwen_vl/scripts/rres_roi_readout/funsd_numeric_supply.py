"""Freeze FUNSD field-linked numeral metadata and check exact native-pixel supply."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import re
from shutil import copy2
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image

from scripts.rres_keep_where.data import NearIndex, visual_identity
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import selective_digit_context_run as digit
from scripts.rres_roi_readout import tatdqa_numeric_only_intake as pilot
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = pilot.native.ROOT
PLAN = ROOT / 'cpu_funsd_numeric_prereg_20261203'
OUT = ROOT / 'cpu_funsd_numeric_optics_20261203'
DOC = Path(__file__).resolve().parents[3] / 'docs/rres_roi_funsd_numeric_supply_20261203.md'
URL = 'https://guillaumejaume.github.io/FUNSD/dataset.zip'
MAX_BYTES = 22_000_000
FILE = re.compile(r'dataset/(testing_data|training_data)/annotations/([a-zA-Z0-9_]+)\.json\Z')
NUMBER = re.compile(r'(?:\d{1,7}|\d{1,3}(?:,\d{3}){1,2})(?:\.\d{1,4})?%?\Z', re.ASCII)
NUMERIC_SPAN = re.compile(r'(?<![\w.,])(?:\d{1,3}(?:,\d{3}){1,2}|\d{1,7})(?:\.\d{1,4})?%?(?![\w.,])', re.ASCII)
EXCLUDED = re.compile(r'\b(?:id|identification|account|customer|telephone|phone|fax|zip|address|security|serial|'
                      r'code|date|year|cost|price|budget|currency|salary|revenue|amount due|deposit|payment)\b', re.I)
ROSTER_LIMIT = 16
CANVASES = [(h * 32, w * 32) for h, w in ((5, 14), (7, 10), (10, 7), (14, 5))]


def rank(key):
    return sha256(f'funsd-numeric-source-v1/{key}'.encode()).hexdigest()


def value(text):
    return Decimal(text.removesuffix('%').replace(',', '')), text.endswith('%')


def valid_value(text):
    return NUMBER.fullmatch(text) and not (len(text) == 4 and text.isdigit() and 1900 <= int(text) <= 2099)


def frame_box(box):
    x0, y0, x1, y1 = box
    return [x0, y0, x1 - x0, y1 - y0]


def signature(text):
    return (',' in text, text.endswith('%'), len(text.partition('.')[2].removesuffix('%')),
            sum(char.isdigit() for char in text))


def metadata_candidates(form, counts):
    own = {node['id']: node for node in form}
    links = defaultdict(set)
    for node in form:
        for one, other in node['linking']:
            if one in own and other in own and one != other:
                links[one].add(other)
                links[other].add(one)
    words = [{'id': f'{node["id"]}/{index}', 'text': word['text'], 'bbox': frame_box(word['box'])}
             for node in form for index, word in enumerate(node['words'])]
    occurrences = Counter(value(token) for node in form for token in NUMERIC_SPAN.findall(node['text']))
    labels = Counter(' '.join(node['text'].casefold().split()) for node in form if node['label'] == 'question')
    eligible = []
    for node in form:
        text = node['text'].strip()
        if node['label'] != 'answer' or not valid_value(text):
            continue
        counts['candidate_numeric_answers'] += 1
        if len(node['words']) != 1 or node['words'][0]['text'].strip() != text or len(links[node['id']]) != 1:
            counts['not_single_word_or_link'] += 1
            continue
        query = own[next(iter(links[node['id']]))]
        title = ' '.join(query['text'].split()).strip(' :?')
        if (query['label'] != 'question' or len(links[query['id']]) != 1 or not title or EXCLUDED.search(title)
                or labels[' '.join(query['text'].casefold().split())] != 1):
            counts['not_unique_general_numeric_field'] += 1
            continue
        if occurrences[value(text)] != 1:
            counts['no_full_page_unique_numeric_value'] += 1
            continue
        bbox = frame_box(node['words'][0]['box'])
        if min(bbox[2:]) <= 0:
            continue
        eligible.append({'id': str(node['id']), 'authored_label': title, 'label_entity': query['id'],
                         'label_box': query['box'], 'value': {'text': text, 'id': f'{node["id"]}/0', 'bbox': bbox}})
    pairs = [(one, two) for one, two in combinations(eligible, 2)
             if signature(one['value']['text']) == signature(two['value']['text'])
             and value(one['value']['text']) != value(two['value']['text'])
             and not pilot.native.intersection_area(*(pilot.native.box_from_xywh(field['value']['bbox']) for field in (one, two)))]
    return words, sorted(pairs, key=lambda pair: rank('/'.join(x['id'] for x in pair)))


def preregister(plan, source=None):
    if plan.exists():
        raise FileExistsError(plan)
    if source is None:
        with urlopen(URL, timeout=20) as response:
            body = response.read(MAX_BYTES + 1)
            last_modified = response.headers.get('Last-Modified')
            etag = response.headers.get('ETag')
    else:
        body = source.read_bytes()
        source_receipt = read(source.parent / 'receipt.json')
        if source_receipt['url'] != URL or source_receipt['archive_sha256'] != sha256(body).hexdigest():
            raise ValueError('Staged archive differs from the official transport receipt')
        last_modified = source_receipt['headers']['Last-Modified']
        etag = source_receipt['headers']['ETag']
    if len(body) > MAX_BYTES:
        raise ValueError('Original bounded FUNSD release unexpectedly expanded')
    all_rows, counts = [], defaultdict(Counter)
    with ZipFile(BytesIO(body)) as archive:
        names = set(archive.namelist())
        for member in sorted(names):
            match = FILE.fullmatch(member)
            if not match:
                continue
            split, parent = match.groups()
            stats = counts[split]
            stats['official_pages'] += 1
            data = archive.read(member)
            words, pairs = metadata_candidates(json.loads(data)['form'], stats)
            stats['pages_with_possible_pair'] += bool(pairs)
            if not pairs:
                continue
            image = f'dataset/{split}/images/{parent}.png'
            if image not in names:
                raise ValueError('Official annotated page lost its original image member')
            all_rows.append({'parent': f'FUNSD:{split}:{parent}', 'split': split, 'annotation': member,
                             'annotation_sha256': sha256(data).hexdigest(), 'archive_image': image,
                             'author_words': words, 'pair': pairs[0], 'metadata_pairs': len(pairs)})
    if {split: stats['official_pages'] for split, stats in counts.items()} != {'testing_data': 50, 'training_data': 149}:
        raise ValueError('Original 199 scanned form annotations missing or renamed')
    rows = sorted(all_rows, key=lambda row: (row['split'] != 'testing_data', rank(row['parent'])))[:ROSTER_LIMIT]
    plan.mkdir(exist_ok=False)
    release = plan / 'authors_dataset.zip'
    release.write_bytes(body)
    mp = plan / 'manifest.json'
    save(mp, {'authors_zip_url': URL, 'archive_size': len(body), 'archive_sha256': sha(release), 'etag': etag,
              'last_modified': last_modified, 'phase': 'metadata only, no images decoded', 'counts': dict(counts),
              'model_answers_read': 0, 'metadata_roster': rows,
              'flag': 'Author field labels and relations. Questions are mechanically derived and not an author VQA task.'})
    files = [release, mp, Path(copy2(__file__, plan / Path(__file__).name)), Path(copy2(DOC, plan / DOC.name))]
    if source is not None:
        files.append(source.parent / 'receipt.json')
    save(plan / 'freeze.json', {'files': [pin(path) for path in files]})
    print(dict(counts), len(rows), verify_freeze(plan), flush=True)


def acquisition_geometry(row, size, renderer):
    members = row['pair']
    options = [pilot.numeric_layouts(field, row['author_words'], size, renderer) for field in members]
    layouts = next(((a, b) for a, b in product(*options)
                    if not pilot.native.intersection_area(a['source_box'], b['source_box'])), None)
    if not layouts:
        return None, None, None
    aspect = size[0] / size[1]
    board = min(CANVASES, key=lambda wh: max((wh[0] / wh[1]) / aspect, aspect / (wh[0] / wh[1])))
    return board, renderer.fitted_size(*size, board), layouts


def optics(plan, out):
    pin_sha = verify_freeze(plan)
    roster = read(plan / 'manifest.json')['metadata_roster']
    if not hasattr(hashlib, 'file_digest'):
        hashlib.file_digest = pilot.compatibility.compat_file_digest
    info, broad, deps, _ = pilot.train.intake.old_identities()
    renderer = digit.native.frozen_renderer()
    model, ocr_deps = digit.ocr.model_files()
    reader = digit.ocr.recognizer(model)
    out.mkdir(exist_ok=False)
    items, near = [], NearIndex()
    with ZipFile(plan / 'authors_dataset.zip') as archive:
        for candidate in roster:
            payload = archive.read(candidate['archive_image'])
            identity = visual_identity(payload)
            path = out / f'{Path(candidate["archive_image"]).stem}_raw.png'
            parent = candidate['parent']
            witness = pilot.train.intake.historical_match({'parent': parent, 'source_image_id': Path(candidate['archive_image']).name,
                                                          'source_url': f'{URL}#{candidate["archive_image"]}'}, identity, info, broad)
            entry = {'parent': parent, 'split': candidate['split'], 'raw_identity': identity, 'fields': []}
            items.append(entry)
            if witness or near.match(identity['dhash64'], identity['image_size']):
                entry['rejection'] = 'project_or_cohort_identity_overlap'
                continue
            near.add(identity['dhash64'], identity['image_size'], parent)
            with Image.open(BytesIO(payload)) as original:
                raw = original.convert('RGB')
            board, fit, layouts = acquisition_geometry(candidate, raw.size, renderer)
            if not layouts:
                entry['rejection'] = 'no_two_disjoint_clean_native_crops'
                continue
            context, offset = renderer.canvas(raw, board, fit)
            whole_content = (*offset, offset[0] + fit[0], offset[1] + fit[1])
            for field, layout in zip(candidate['pair'], layouts, strict=True):
                ref = field['value']['text']
                source_box = digit.native.box_from_xywh(field['value']['bbox'])
                low_box = digit.native.project_box(source_box, (0, 0, *raw.size), fit, offset)
                raw_ocr = digit.ocr.witness.transcribe(*reader, raw.crop(digit.ocr.tight_box(source_box, (0, 0, *raw.size))))
                low_ocr = digit.ocr.witness.transcribe(*reader, context.crop(digit.ocr.tight_box(low_box, whole_content)))
                _, local, _ = digit.canvas(raw, context, fit, offset, layout, reader, ref, renderer)
                optical = (digit.ocr.trusted(ref, raw_ocr) and local['true_exact_confident'] and not local['sham_exact']
                           and local['moved_energy_fraction'] >= .75)
                strict = optical and not digit.ocr.exact(ref, low_ocr) and not digit.ocr.exact(ref, local['ocr']['anchor_low'])
                entry['fields'].append({'field_id': field['id'], 'registered_label': field['authored_label'], 'printed_numeric': ref,
                                        'source_bbox': source_box, 'canvas': layout, 'raw_ocr': raw_ocr, 'low_whole_ocr': low_ocr,
                                        'local_optics': local, 'qualified': optical, 'strict': strict})
            if all(field['qualified'] for field in entry['fields']):
                path.write_bytes(payload)
                entry['qualified'], entry['strict'] = True, all(field['strict'] for field in entry['fields'])
                entry['source_artifact'] = pin(path)
            else:
                entry['rejection'] = 'raw_or_local_mismatched_optics'
    report = out / 'report.json'
    save(report, {'plan': pin_sha, 'scope': 'Original author FUNSD scanned forms. Semantic links need individual blind page review.',
                  'visual_tokens': 86, 'counts': {'fixed_parents': len(items), 'physical_passed': sum(bool(x.get('qualified')) for x in items),
                                                 'strict_double_low_fail': sum(bool(x.get('strict')) for x in items)},
                  'model_requests': 0, 'rows': items})
    files = {report, plan / 'freeze.json', *ocr_deps, digit.native.RENDERER, *(path for path in out.glob('*.png')), *deps}
    save(out / 'freeze.json', {'files': [pin(path) for path in sorted(files)]})
    print(read(report)['counts'], verify_freeze(out), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('preregister', 'optics'))
    cli.add_argument('--plan', type=Path, default=PLAN)
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--source', type=Path)
    args = cli.parse_args()
    if args.action == 'preregister':
        preregister(args.plan.resolve(), args.source.resolve() if args.source else None)
    else:
        optics(args.plan.resolve(), args.out.resolve())
