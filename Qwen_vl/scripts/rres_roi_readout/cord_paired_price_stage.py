"""Verify and replay a frozen slice of CORD TRAIN price-pair candidates on CPU."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from math import isclose, prod
from pathlib import Path
import re
from shutil import copy2
import sys
from tempfile import TemporaryDirectory
from zlib import crc32

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.rres_repair.common import ROOT as LEGACY, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import read_the_object_field_stage as pristine
from scripts.rres_roi_readout.estvqa_receiver_ocr_pregate import RENDERER, renderer_functions
from scripts.rres_roi_readout.receiver_lattice_probe import context_grid
from scripts.rres_roi_readout.vizwiz_transfer_candidates import CODE_PINS, load_functions
from scripts.student_transfer.data import dhash64, pixel_sha256


QWEN = Path(__file__).resolve().parents[2]
BASE = QWEN / 'outputs/rres_roi_readout'
WIDE = BASE / 'cpu_cord_field_competition_wide16_20261202'
SQUARE = BASE / 'cpu_cord_field_competition_feasibility_20261202'
INTAKE = BASE / 'cpu_cord_ranged_archive_access_20261202'
OUTPUT = BASE / 'cpu_cord_paired_price_stage_20261202'
PROTOCOL = QWEN.parent / 'docs/rres_cord_price_binding_20261202.md'
ROSTER_PIN = 'a6febe780ded394a2638bf08422bd57867c7e6122368576d07add9eaa9fe600b'
SOURCE_PIN = 'c5e90321ac3665fcaa6245630a7d41be99b0a4f5586ff79a963f9dfefda2d658'
RECEIVER, LOCAL, LIMIT = (224, 56), 16, 6
HEX64 = re.compile(r'[0-9a-f]{64}')
ENCODED = {'image_sha256', 'source_image_sha256', 'raw_sha256', 'encoded_sha256'}
PIXELS = {'pixel_sha256', 'source_pixel_sha256', 'qwen_rgb_pixel_sha256', 'source_raster_sha256', 'rgb_sha256'}


def import_local(name, path):
    loader = spec_from_file_location(name, path)
    module = module_from_spec(loader)
    loader.loader.exec_module(module)
    return module


def load_inputs(intake, start=0, count=LIMIT):
    pins = {'wide': verify_freeze(WIDE), 'square': verify_freeze(SQUARE), 'publisher_intake': verify_freeze(intake)}
    if (pins['wide'], pins['square']) != (ROSTER_PIN, SOURCE_PIN):
        raise ValueError('The frozen CORD geometry or sparse-label source changed')
    roster = read(WIDE / 'roster.json')
    candidates = {row['id']: row for row in roster['rows']}
    ids = roster['train_screen_materialization_queue_ids'][start:start + count]
    inputs = read(intake / 'manifest.json')['items']
    items = {row['id']: row for row in inputs}
    if (start < 0 or count < 1 or len(ids) != count or len(items) != len(inputs) or len(set(ids)) != count
            or not items or not items.keys() <= set(ids) or not all(name.startswith('train/') for name in ids)):
        raise ValueError('Publisher inputs must be a unique subset of the specified registered train rows')
    receipts = read(SQUARE / 'source.json')['receipts']
    shards = {item['file']: item for item in receipts if item['split'] == 'train'}
    stored_rows = {}
    for name in {candidates[key]['publisher_file'] for key in items}:
        path = SQUARE / shards[name]['projection_path']
        with path.open(encoding='utf-8') as handle:
            stored_rows[name] = {src['row']: json.loads(src['ground_truth']) for src in map(json.loads, handle)}
    missing = [name for name in ids if name not in items]
    ready = []
    for rank, name in enumerate(ids, start + 1):
        if name not in items:
            continue
        row, receipt = candidates[name], items[name]
        path = (intake / receipt['raw_file']).resolve(strict=True)
        if (not path.is_relative_to(intake) or row['split'] != 'train' or not row['derived_questions']
                or (receipt['publisher_file'], receipt['publisher_v2_row'], receipt['raw_width_height']) != (
                    row['publisher_file'], row['publisher_row'], row['source_wh'])
                or any(not HEX64.fullmatch(receipt[key]) for key in ('raw_sha256', 'annotation_sha256'))
                or not receipt['v0_archive_member'] or not receipt['publisher_origin']
                or sha(path) != receipt['raw_sha256']):
            raise ValueError(f'The issuer receipt or raw bytes do not match the fixed publisher row at {name}')
        payload = path.read_bytes()
        checksum = receipt['crc32']
        if isinstance(checksum, str):
            checksum = int(checksum, 16)
        if crc32(payload) & 0xffffffff != checksum:
            raise ValueError(f'The extra archive-member CRC does not match at {name}')
        annotation = stored_rows[row['publisher_file']][row['publisher_row']]
        if str(annotation['meta']['image_id']) != name.split('/')[-1]:
            raise ValueError(f'Publisher author annotation id differs at {name}')
        ready.append((rank, row, receipt, path, annotation))
    return ready, missing, pins


def historical_rows(value):
    if isinstance(value, dict):
        if (value.keys() & (ENCODED | PIXELS | {'source_dhash64', 'dhash64'}) or isinstance(value.get('raw'), dict)):
            yield value
        for key, child in value.items():
            if key not in ('answer', 'answers', 'response', 'prediction', 'predictions', 'output'):
                yield from historical_rows(child)
    elif isinstance(value, list):
        for child in value:
            yield from historical_rows(child)


def history(intake, out):
    encoded, pixels, near = set(), set(), {}
    sources, skipped = {}, []
    for root in {QWEN / 'outputs', LEGACY / 'Qwen_vl/outputs'}:
        for path in sorted(root.rglob('*.json')):
            if (any(exclude in path.parents for exclude in (intake, out, WIDE, SQUARE))
                    or any(x in path.parts for x in ('snapshot', 'upstream'))
                    or not any(x in path.name for x in ('manifest', 'roster', 'panel', 'private_index', 'audit', 'queue'))):
                continue
            if path.stat().st_size > 16_000_000:
                skipped.append(str(path))
                continue
            packet = path.read_bytes()
            for row in historical_rows(json.loads(packet)):
                raw = row.get('raw') if isinstance(row.get('raw'), dict) else {}
                encoded.update(x for x in [*(row.get(key) for key in ENCODED), raw.get('sha256')] if isinstance(x, str) and HEX64.fullmatch(x))
                pixels.update(x for x in [*(row.get(key) for key in PIXELS), raw.get('rgb_sha256')] if isinstance(x, str) and HEX64.fullmatch(x))
                digest = row.get('source_dhash64', row.get('dhash64'))
                wh = row.get('source_wh') or row.get('original_wh') or row.get('image_size') or raw.get('wh')
                if (isinstance(digest, str) and re.fullmatch(r'[0-9a-fA-F]{16}', digest)
                        and isinstance(wh, list) and len(wh) == 2 and all(isinstance(x, int) and x > 0 for x in wh)):
                    near.setdefault((int(digest, 16), wh[0] / wh[1]), str(path))
            sources[str(path)] = sha256(packet).hexdigest()
    proof = {'metadata_hashes': sources, 'oversized_metadata_skipped': skipped, 'encoded_sha256_count': len(encoded),
             'decoded_rgb_sha256_count': len(pixels), 'portable_dhash_count': len(near), 'max_hamming_distance': 3,
             'max_aspect_factor': 1.03, 'coverage': 'Available historical image fingerprints only; old raw images were not reopened. No coverage of undocumented document exposures.'}
    return encoded, pixels, near, proof


def actual_geometry(row, wh, annotation, prior, renderer, resize):
    stock = resize['geometry_fields'](resize['smart_resize'], wh)
    cells = context_grid(stock['A_grid'], LOCAL)
    if cells is None:
        raise ValueError('The unchanged native lattice cannot fit the local view')
    slack, distortion, _, rows, cols = cells
    context_wh = cols * 28, rows * 28
    fit = renderer.fitted_size(*wh, context_wh)
    field_values = [json.loads(json.dumps(field)) for field in prior.verified_fields(annotation, wh)]
    a, b = row['fields']
    if (stock != row['stock_geometry'] or (rows, cols) != tuple(row['context_hw_cells'])
            or context_wh != tuple(row['context_wh']) or tuple(fit) != tuple(row['context_fit_wh'])
            or slack != row['native_slack'] or not 0 <= slack <= 3
            or not isclose(distortion, row['context_aspect_distortion']) or distortion > 1.1
            or tuple(row['receiver_wh']) != RECEIVER or row['receiver_tokens'] != LOCAL
            or a not in field_values or b not in field_values
            or not prior.comparable_pair(a, b, prior.all_price_centers(annotation, wh))):
        raise ValueError('Stock lattice or unique adjacent same-format price identity changed')
    boxes = [a['price_box'], b['price_box'], a['name_box'], b['name_box']]
    outer = prior.combine(boxes)
    pad_x, pad_y = max(map(prior.width, boxes[:2])) / 8, max(map(prior.height, boxes[:2])) / 8
    source = (max(0, outer[0] - pad_x), max(0, outer[1] - pad_y), min(wh[0], outer[2] + pad_x), min(wh[1], outer[3] + pad_y))
    patch = renderer.fitted_size(prior.width(source), prior.height(source), RECEIVER)
    origin = tuple((side - extent) // 2 for side, extent in zip(RECEIVER, patch, strict=True))
    support = [prior.fitted_support(box, source, origin, patch) for box in boxes]
    heights = [prior.height(box) * patch[1] / prior.height(source) for box in boxes]
    frozen = row['layout']
    if (source != tuple(frozen['source_box']) or tuple(patch) != tuple(frozen['crop_fit_wh'])
            or origin != tuple(frozen['crop_origin_xy']) or min(heights) < 8
            or not all(isclose(a, b) for a, b in zip(heights, frozen['projected_heights_prices_then_names'], strict=True))
            or any(all(a & b for a, b in zip(support[i], support[j], strict=True))
                   for i, j in combinations(range(4), 2) if i < 2)
            or [len(x) * len(y) for x, y in support[:2]] != frozen['edited_pixel_supports']):
        raise ValueError('The four field heights or the disjoint price edit-support geometry changed')
    return stock, context_wh, fit, source, patch, origin, heights


def render(stage, row, rank, receipt, raw, image, stock, context_wh, context_fit, box, crop_fit, crop_origin, heights, renderer, fetch):
    blind = 'CORD-' + sha256(f'cord-paired-price-screen/{row["id"]}'.encode()).hexdigest()[:10].upper()
    folder = Path('images') / blind
    (stage / folder).mkdir(parents=True)
    path = folder / ('author.png' if image.format == 'PNG' else 'author.jpg')
    copy2(raw, stage / path)
    source = image.convert('RGB')
    context, context_origin = renderer.canvas(source, context_wh, context_fit)
    normalized = [edge / source.size[i % 2] for i, edge in enumerate(box)]
    low_box = renderer.xyxy(normalized, context_fit, context_origin)
    local_source, high_origin = renderer.canvas(source, RECEIVER, crop_fit, box)
    local_low, low_origin = renderer.canvas(context, RECEIVER, crop_fit, low_box)
    if high_origin != crop_origin or low_origin != crop_origin:
        raise ValueError('Actual crop origins differ from the compiled field geometry')
    context_view = pristine.stamp(stage, folder / 'context.png', context, prod(context_wh))
    low_view = pristine.stamp(stage, folder / 'crop_low.png', local_low, prod(RECEIVER))
    source_view = pristine.stamp(stage, folder / 'crop_source.png', local_source, prod(RECEIVER))
    whole = {}
    for arm, tag in (('native', 'A'), ('question_uniform118', 'C')):
        requested = stock[f'{tag}_pixels']
        canvas = fetch({'image': str(stage / path), 'min_pixels': requested, 'max_pixels': requested})
        view = pristine.stamp(stage, folder / f'{arm}.png', canvas, requested)
        if view['grid'] != stock[f'{tag}_grid']:
            raise ValueError(f'Actual whole-image visual grid differs at {arm}')
        whole[arm] = pristine.arm(view)
    arms = {**whole, 'context_lowcrop': pristine.arm(context_view, low_view),
            'context_sourcecrop': pristine.arm(context_view, source_view)}
    if (low_view['grid'] != [1, 4, 16] or low_view['rgb_sha256'] == source_view['rgb_sha256']
            or [arm['actual_visual_k'] for arm in arms.values()] != [row['native_tokens'], row['uniform118_tokens'],
                row['combined_actual_tokens'], row['combined_actual_tokens']]):
        raise ValueError('Actual local pair budged from the 16-token and stock matched-context budgets')
    questions = [{'id': f"{row['id']}/q{i}", 'question': f['question'], 'prompt': f['question'],
                  'answer': f['price'], 'name': f['name']} for i, f in enumerate(row['fields'], 1)]
    return {**row, 'parent': f"CORD-v0-author:{row['id']}", 'rank_in_screen': rank, 'blind_id': blind,
            'questions': questions, 'publisher_intake': receipt,
            'raw': {'path': str(path), 'wh': list(image.size), 'format': image.format, 'sha256': sha(stage / path),
                    'rgb_sha256': sha256(source.tobytes()).hexdigest()}, 'arms': arms,
            'source_raster_sha256': pixel_sha256(source), 'source_dhash64': f'{dhash64(source):016x}',
            'crop_status': {'source_box': box, 'context_box': low_box, 'crop_fit_wh': crop_fit, 'crop_origin_xy': crop_origin,
                            'context_fit_wh': context_fit, 'context_origin_xy': context_origin,
                            'observed_projected_heights_prices_then_names': heights}}


def review_sheets(out, rows):
    directory = out / 'review/sheets'
    directory.mkdir(parents=True)
    font = ImageFont.truetype(str(pristine.FONT_PATH), 21)
    public = []
    for offset in range(0, len(rows), 2):
        photos = rows[offset:offset + 2]
        sheet = Image.new('RGB', (1440, 532 * len(photos)), 'white')
        draw = ImageDraw.Draw(sheet)
        path = Path('sheets') / f'sheet_{offset // 2 + 1:03}.jpg'
        for index, row in enumerate(photos):
            y = 532 * index
            draw.text((20, y + 15), row['blind_id'], font=font, fill='black')
            for n, question in enumerate(row['questions'], 1):
                draw.text((20, y + 15 + n * 28), f"Q{n} {question['question']}", font=font, fill='black')
            with Image.open(out / row['raw']['path']) as image:
                image = image.convert('RGB')
                photo = ImageOps.contain(image, (355, 406))
                x0, y0, x1, y1 = row['crop_status']['source_box']
                pad = (y1 - y0) * .8
                neighborhood = ImageOps.contain(image.crop((0, max(0, y0 - pad), image.width, min(y1 + pad, image.height))), (520, 160))
            sheet.paste(photo, (20, y + 95))
            sheet.paste(neighborhood, (381, y + 113))
            draw.text((381, y + 86), 'Original row neighborhood', font=font, fill='black')
            for n, (arm, title) in enumerate((('context_sourcecrop','Source local canvas'), ('context_lowcrop','Actual low local canvas'))):
                with Image.open(out / row['arms'][arm]['views'][1]['path']) as image:
                    crop = image.resize((560, 140), Image.Resampling.NEAREST)
                sheet.paste(crop, (855, y + 116 + 193 * n))
                draw.text((855, y + 86 + 193 * n), title, font=font, fill='black')
            draw.line((0, y + 530, 1440, y + 530), fill='#ddd', width=2)
            public.append({'blind_id': row['blind_id'], 'sheet': str(path), 'row': index + 1,
                           'questions': [question['question'] for question in row['questions']]})
        sheet.save(out / 'review' / path, quality=95, subsampling=0)
    save(out / 'review/stimuli.json', {'items': public,
        'review': 'Independently read both questioned prices in source and low, and verify the product names and row assignments. No answer labels are pictured aside from the raw printed fields.'})


def stage(intake, out, *, start=0, count=LIMIT, protocol=PROTOCOL):
    if out.exists():
        raise FileExistsError(f'Preserving {out}')
    cases, missing, pins = load_inputs(intake, start, count)
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    from qwen_vl_utils import fetch_image

    prior = import_local('cord_source_label_rules', SQUARE / 'census.py')
    renderer, resize = renderer_functions(), load_functions()
    prior_bytes, prior_pixels, prior_dhash, history_proof = history(intake, out)
    staged_bytes, staged_pixels, staged_near = set(), set(), {}
    qualified, failed = [], [{'id': name, 'reason': 'publisher_intake_missing'} for name in missing]
    with TemporaryDirectory(dir=out.parent, prefix='.cord-paired-price-') as scratch:
        build = Path(scratch) / 'stage'
        build.mkdir()
        for rank, row, receipt, raw, annotation in cases:
            try:
                with Image.open(raw) as image:
                    if (image.format not in ('PNG','JPEG') or list(image.size) != row['source_wh']
                            or image.getexif().get(274, 1) != 1):
                        raise ValueError('Author image header or orientation differs from the registered CORD annotation frame')
                    pixel, decoded = pixel_sha256(image), sha256(image.convert('RGB').tobytes()).hexdigest()
                    digest, aspect = dhash64(image), image.width / image.height
                    duplicate_index = {**prior_dhash, **staged_near}
                    near = next((witness for (ref, ratio), witness in duplicate_index.items()
                                 if (ref ^ digest).bit_count() <= 3 and 1 / 1.03 <= ratio / aspect <= 1.03), None)
                    if (receipt['raw_sha256'] in prior_bytes | staged_bytes
                            or {pixel, decoded} & (prior_pixels | staged_pixels) or near):
                        raise ValueError(f'Encoded, decoded, or perceptual duplicate: {near or "exact"}')
                    geometry = actual_geometry(row, image.size, annotation, prior, renderer, resize)
                    work = render(build, row, rank, receipt, raw, image, *geometry, renderer, fetch_image)
            except (ValueError, OSError) as error:
                failed.append({'id': row['id'], 'reason': str(error)})
                continue
            staged_bytes.add(receipt['raw_sha256'])
            staged_pixels.update((pixel, decoded))
            staged_near[digest, aspect] = row['id']
            qualified.append(work)
        if len(qualified) + len(failed) != count:
            raise ValueError('The bounded intake totals should cover the entire registered slice')
        review_sheets(build, qualified)
        copy2(protocol, build / 'protocol.md')
        copy2(Path(__file__), build / 'stage.py')
        save(build / 'private_index.json', {'items': qualified, 'source_freezes': pins, 'holdout_materialized': 0})
        save(build / 'physical_audit.json', {'stage': 'awaiting_blind_review', 'candidate_photos': count,
            'first_rank': start + 1, 'last_rank': start + count,
            'prequalified_photos': len(qualified), 'excluded': failed, 'source_freezes': pins, 'gpu_requests': 0,
            'id_note': 'Publisher v0 author asset with separately checked v2 label correspondence. No claim about v2 image-column byte identity.',
            'stock_native_tokens': Counter(row['native_tokens'] for row in qualified),
            'matched_local_total_tokens': Counter(row['combined_actual_tokens'] for row in qualified),
            'unconditional_uniform118_tokens': Counter(row['uniform118_tokens'] for row in qualified),
            'holdout_materialized': 0, 'historical_image_registry': history_proof})
        pins_to_write = [pristine.entry(path, out / path.relative_to(build)) for path in sorted(build.rglob('*')) if path.is_file()]
        dependencies = [intake / 'manifest.json', intake / 'freeze.json', WIDE / 'freeze.json', SQUARE / 'freeze.json',
                        RENDERER, *CODE_PINS, Path(pristine.__file__).resolve(), pristine.FONT_PATH]
        save(build / 'freeze.json', {'files': pins_to_write + [pristine.entry(path) for path in dependencies]})
        build.rename(out)
    print(f'{len(qualified)} CORD receipts staged for blind review; freeze {verify_freeze(out)}', flush=True)
    if qualified:
        pristine.processor_replay(out)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--intake', type=Path, default=INTAKE)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--start', type=int, default=0, help='Zero-based offset into the frozen TRAIN order.')
    parser.add_argument('--count', type=int, default=LIMIT)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    options = parser.parse_args()
    stage(options.intake.resolve(strict=True), options.out.resolve(), start=options.start, count=options.count,
          protocol=options.protocol.resolve(strict=True))
