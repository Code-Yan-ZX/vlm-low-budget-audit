"""Stage the ten metadata-screen Read the Object photographs for blind review."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from math import prod
from pathlib import Path
import re
from shutil import copy2
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.rres_natural_boundary.worker import load_cpu_processor
from scripts.rres_repair.common import MODEL, ROOT as LEGACY, UPSTREAM, read, save, sha, verify_freeze
from scripts.rres_roi_readout import stvqa_dual_union_worker as dual
from scripts.rres_roi_readout.estvqa_receiver_ocr_pregate import RENDERER, renderer_functions, write_view
from scripts.rres_roi_readout.stvqa_paired_field_preflight import raster_pair
from scripts.rres_roi_readout.vizwiz_transfer_candidates import CODE_PINS, load_functions


QWEN = Path(__file__).resolve().parents[2]
OUTPUT = QWEN / 'outputs/rres_roi_readout'
CENSUS = OUTPUT / 'cpu_read_the_object_field_feasibility_20261202'
DEFAULT = OUTPUT / 'cpu_read_the_object_field_stage_20261202'
PROTOCOL = QWEN.parent / 'docs/rres_read_the_object_field_causality_20261202.md'
CENSUS_PIN = 'd8b9fcae10e5426065a97589eaac792988b85f3da54b4235a6eec798be86a96a'
REVISION = '5c4c2933ebf73e05e83e3410b297c5a9a5bf1126'
BASE = f'https://huggingface.co/datasets/act13/read_the_object/resolve/{REVISION}/nuscenes/'
IMAGE_NAME = re.compile(r'(n[\w+\-]+)__CAM_[A-Z_]+__(\d{16})\.jpg')
IMAGE_WH, CONTEXT_WH, CROP_WH = (1600, 900), (700, 364), (140, 140)
CAP_BYTES = 2_000_000
FRAME_DISTANCE = 20_000_000
FONT_PATH = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')


def entry(path, destination=None):
    return {'path': str(destination or path), 'sha256': sha(path), 'size': path.stat().st_size}


def roster():
    if verify_freeze(CENSUS) != CENSUS_PIN:
        raise ValueError('The blind metadata census has changed')
    source = read(CENSUS / 'roster.json')
    if source['revision'] != REVISION:
        raise ValueError('The author dataset revision has changed')
    groups = defaultdict(list)
    for photo in source['route_separated_queue']:
        groups[photo['assignment']].append(photo)
    if {key: len(rows) for key, rows in groups.items()} != {'screen': 10, 'holdout': 12}:
        raise ValueError('The frozen screen and holdout scopes have changed')
    pending = groups['screen']
    visited = defaultdict(list)
    if {row['prefix'] for row in pending} & {row['prefix'] for row in groups['holdout']}:
        raise ValueError('A drive recording crosses the frozen screen and holdout scopes')
    for photo in pending:
        name = Path(photo['image']).name
        match = IMAGE_NAME.fullmatch(name)
        if (not match or photo['image'] != f'images/{name}' or photo['source_url'] != BASE + photo['image']
                or match.group(1) != photo['prefix'] or int(match.group(2)) != photo['capture_epoch_us']
                or any(abs(photo['capture_epoch_us'] - time) < FRAME_DISTANCE for time in visited[photo['prefix']])):
            raise ValueError('An author path or frame separation no longer matches the approved screen')
        visited[photo['prefix']].append(photo['capture_epoch_us'])
    return pending


def download(photo):
    request = Request(photo['source_url'], headers={'Accept-Encoding': 'identity'})
    for attempt in range(1, 3):
        try:
            with urlopen(request, timeout=25) as response:
                destination = urlsplit(response.geturl())
                kind = response.headers.get_content_type()
                length = int(response.headers.get('Content-Length', '0'))
                etag = response.headers.get('ETag', '').strip('"')
                if (response.status != 200 or destination.scheme != 'https'
                        or not (destination.hostname == 'huggingface.co' or destination.hostname.endswith('.hf.co'))
                        or kind != 'image/jpeg' or not 0 < length <= CAP_BYTES
                        or response.headers.get('Content-Encoding', 'identity') != 'identity'):
                    raise ValueError('The author revision did not serve a bounded original JPEG')
                payload = response.read(length + 1)
            digest = sha256(payload).hexdigest()
            if (len(payload) != length or not payload.startswith(b'\xff\xd8\xff')
                    or not re.fullmatch(r'[a-f0-9]{64}', etag) or etag != digest):
                raise ValueError('The original JPEG disagrees with the publisher content length or SHA-256 ETag')
            return payload, {'source_url': photo['source_url'], 'served_host': destination.hostname,
                             'publisher_content_sha256': etag, 'encoded_bytes': length, 'attempts': attempt}
        except (OSError, ValueError) as error:
            if attempt == 2:
                return None, {'source_url': photo['source_url'], 'reason': f'{type(error).__name__}: {error}',
                              'attempts': attempt}


def history():
    from scripts.rres_keep_where.data import NearIndex
    from scripts.rres_repair.prepare import BYTE_KEYS, PIXEL_KEYS, identity_rows

    encoded, rgb, near, recordings = set(), set(), NearIndex(), defaultdict(set)
    sources, skipped = {}, []
    raw_image_pattern = re.compile(rb'n[\w+\-]+__CAM_[A-Z_]+__\d{16}\.jpg')
    for root in {LEGACY / 'Qwen_vl/outputs', QWEN / 'outputs'}:
        for path in sorted(root.rglob('*.json')):
            if (CENSUS in path.parents or DEFAULT in path.parents or 'snapshot' in path.parts
                    or 'upstream' in path.parts
                    or not any(key in path.name for key in ('manifest', 'roster', 'panel', 'private_index', 'queue', 'audit'))):
                continue
            if path.stat().st_size > 16_000_000:
                skipped.append(str(path))
                continue
            packet = path.read_bytes()
            for image in raw_image_pattern.findall(packet):
                match = IMAGE_NAME.fullmatch(image.decode())
                recordings[match.group(1)].add(int(match.group(2)))
            for row in identity_rows(read(path)):
                raw = row.get('raw')
                raw = raw if isinstance(raw, dict) else {}
                fingerprints = [row.get(key) for key in BYTE_KEYS] + [raw.get('sha256')]
                pixels = [row.get(key) for key in (*PIXEL_KEYS, 'source_raster_sha256')] + [raw.get('rgb_sha256')]
                encoded.update(value for value in fingerprints if isinstance(value, str))
                rgb.update(value for value in pixels if isinstance(value, str))
                digest = row.get('source_dhash64', row.get('dhash64'))
                size = row.get('original_wh') or row.get('source_wh') or row.get('image_size') or raw.get('wh')
                if isinstance(digest, str) and isinstance(size, (list, tuple)) and len(size) == 2:
                    near.add(digest, size, f"{path}#{row.get('id', 'row')}")
            sources[str(path)] = sha256(packet).hexdigest()
    return encoded, rgb, near, recordings, {'recorded_identity_metadata': sources, 'oversize_metadata_skipped': skipped,
                'encoded_sha256_count': len(encoded), 'rgb_sha256_count': len(rgb), 'dhash_count': len(near.records),
                'previous_recording_count': len(recordings), 'max_hamming_distance': 3, 'max_aspect_factor': 1.03,
                'minimum_recording_separation_us': FRAME_DISTANCE,
                'scope': 'Manifested historical hashes and usable perceptual fingerprints; no old image or model answer accessed'}


def stamp(output, relative, image, requested):
    view = write_view(output / relative, image, output)
    return {**view, 'grid': [1, image.height // 14, image.width // 14], 'requested_pixels': requested}


def arm(*views):
    grids = [view['grid'] for view in views]
    packed = sum(map(prod, grids))
    return {'views': list(views), 'image_slots': len(views), 'grid_thw': grids,
            'packed_vision_rows': packed, 'actual_visual_k': packed // 4}


def render(out, row, rank, payload, receipt, identity, stock_functions, renderer, fetch_image):
    from scripts.rres_repair.prepare import PROMPT_SUFFIX

    uid = f"RTO_{row['pair_id'].replace(':', '_')}"
    blind = 'RTO-' + sha256(f"rto-field-review-20261202/{row['pair_id']}".encode()).hexdigest()[:10].upper()
    base = Path('images') / blind
    raw = base / 'author.jpg'
    (out / base).mkdir(parents=True)
    (out / raw).write_bytes(payload)
    with Image.open(BytesIO(payload)) as jpeg:
        if jpeg.format != 'JPEG' or jpeg.size != IMAGE_WH or jpeg.getexif().get(274, 1) != 1:
            raise ValueError('Publisher JPEG header or annotation orientation differs from the registered frame')
        image = jpeg.convert('RGB')
    native, uniform = [], []
    geo = stock_functions['geometry_fields'](stock_functions['smart_resize'], image.size)
    for name, target, key, expected in (('native', native, 'A', [1, 28, 50]), ('uniform118', uniform, 'C', [1, 30, 54])):
        pixels = geo[f'{key}_pixels']
        actual = fetch_image({'image': str(out / raw), 'min_pixels': pixels, 'max_pixels': pixels})
        spec = stamp(out, base / f'{name}.png', actual, pixels)
        if spec['grid'] != expected or geo[f'{key}_grid'] != expected or actual.mode != 'RGB':
            raise ValueError(f'The actual stock processor produced a different {name} grid')
        target.append(spec)
    context_fit = renderer.fitted_size(*IMAGE_WH, CONTEXT_WH)
    context, context_origin = renderer.canvas(image, CONTEXT_WH, context_fit)
    source_box = row['geometry']['source_box']
    relative = [coord / IMAGE_WH[axis % 2] for axis, coord in enumerate(source_box)]
    low_box = renderer.xyxy(relative, context_fit, context_origin)
    x0, y0, x1, y1 = source_box
    crop_fit = renderer.fitted_size(x1 - x0, y1 - y0, CROP_WH)
    low, crop_origin = renderer.canvas(context, CROP_WH, crop_fit, low_box)
    source, source_origin = renderer.canvas(image, CROP_WH, crop_fit, source_box)
    if (list(crop_fit) != row['geometry']['crop_fit_wh'] or list(crop_origin) != row['geometry']['crop_origin_xy']
            or source_origin != crop_origin or not row['geometry']['disjoint_one_pixel_transition']):
        raise ValueError('Actual JPEG projection departed from the registered union geometry')
    context_view = stamp(out, base / 'context.png', context, prod(CONTEXT_WH))
    low_view = stamp(out, base / 'crop_low.png', low, prod(CROP_WH))
    source_view = stamp(out, base / 'crop_source.png', source, prod(CROP_WH))
    arms = {'native': arm(*native), 'question_uniform118': arm(*uniform),
            'context_lowcrop': arm(context_view, low_view), 'context_sourcecrop': arm(context_view, source_view)}
    if ([spec['actual_visual_k'] for spec in arms.values()] != [350, 405, 350, 350]
            or context_view['grid'] != [1, 26, 50] or low_view['grid'] != [1, 10, 10]
            or low_view['rgb_sha256'] == source_view['rgb_sha256']):
        raise ValueError('The 350 = 325 + 25 token identity or registered pixel intervention failed')
    questions = []
    for i, (question, field) in enumerate(zip(row['questions'], row['fields'], strict=True), 1):
        x0, y0, x1, y1 = field['box']
        questions.append({'id': f'{uid}/q{i}', 'question': question, 'prompt': question + PROMPT_SUFFIX,
                          'ocr_bbox_xywh': [x0, y0, x1 - x0, y1 - y0], 'answer': field['text']})
    return {**row, 'id': uid, 'parent': row['image'], 'rank_in_screen': rank, 'blind_id': blind, 'questions': questions,
            'raw': {'path': str(raw), 'sha256': receipt['publisher_content_sha256'], 'wh': list(image.size),
                    'rgb_sha256': sha256(image.tobytes()).hexdigest()}, 'arms': arms, 'http': receipt,
            'source_dhash64': identity['dhash64'], 'source_raster_sha256': identity['pixel_sha256'],
            'crop_status': {'source_box': source_box, 'context_box': low_box, 'crop_fit_wh': crop_fit,
                            'crop_origin_xy': crop_origin, 'context_fit_wh': context_fit, 'context_origin_xy': context_origin}}


def review_sheets(out, rows):
    pages = out / 'review/sheets'
    pages.mkdir(parents=True)
    regular = ImageFont.truetype(str(FONT_PATH), 21)
    small = ImageFont.truetype(str(FONT_PATH), 17)
    public = []
    for offset in range(0, len(rows), 2):
        chunk = rows[offset:offset + 2]
        canvas = Image.new('RGB', (1480, 562 * len(chunk)), 'white')
        draw = ImageDraw.Draw(canvas)
        path = Path('sheets') / f'sheet_{offset // 2 + 1:03}.jpg'
        for line, row in enumerate(chunk):
            y = line * 562
            draw.text((15, y + 14), row['blind_id'], font=regular, fill='black')
            for i, question in enumerate(row['questions'], 1):
                draw.text((15, y + 16 + i * 28), f"Q{i} {question['question']}", font=regular, fill='black')
            with Image.open(out / row['raw']['path']) as image:
                full = ImageOps.contain(image.convert('RGB'), (800, 442))
                boxes = [field['carrier'] for field in row['fields']]
                x0, y0 = (min(box[i] for box in boxes) for i in (0, 1))
                x1, y1 = (max(box[i] for box in boxes) for i in (2, 3))
                pad_x, pad_y = (x1 - x0) * .15, (y1 - y0) * .15
                detail = image.crop((max(0, x0 - pad_x), max(0, y0 - pad_y), min(image.width, x1 + pad_x), min(image.height, y1 + pad_y)))
                detail = ImageOps.contain(detail, (310, 420))
            canvas.paste(full, (15, y + 99))
            canvas.paste(detail, (830, y + 99))
            draw.text((15, y + 530), 'Whole original photo', font=small, fill='black')
            draw.text((830, y + 530), 'Carrier neighborhood', font=small, fill='black')
            for i, key in enumerate(('context_sourcecrop', 'context_lowcrop')):
                spec = row['arms'][key]['views'][1]
                with Image.open(out / spec['path']) as image:
                    crop = image.resize((202, 202), Image.Resampling.NEAREST)
                canvas.paste(crop, (1150, y + 94 + i * 224))
                draw.text((1359, y + 104 + i * 224), ('Source' if i == 0 else 'Low'), font=small, fill='black')
            draw.line((0, y + 558, 1480, y + 558), fill='#ddd', width=2)
            public.append({'blind_id': row['blind_id'], 'sheet': str(path), 'row': line + 1,
                           'questions': [question['question'] for question in row['questions']]})
        canvas.save(out / 'review' / path, quality=95, subsampling=0)
    save(out / 'review/stimuli.json', {'items': public, 'scope': 'Screen only; labels and annotation boxes withheld'})


def replay(out, rows):
    from transformers import AutoConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
    import torch
    from qwen_vl_utils import fetch_image

    processor = load_cpu_processor(MODEL, UPSTREAM)
    cfg = AutoConfig.from_pretrained(str(MODEL), local_files_only=True)
    signatures = {}
    for row in rows:
        loaded = {**row, 'raw_path': str(out / row['raw']['path'])}
        values = {item['id']: {name: dual.cpu_arm(item, name, processor, cfg, Qwen2_5_VLModel, torch, fetch_image,
                    pair_loader=(lambda subject, key: raster_pair(out, subject, key)) if name in dual.PAIRS else None)
                    for name in dual.ARMS} for item in dual.question_items(loaded)}
        dual.verify_family(values)
        signatures.update(values)
    return signatures


def prepare(out):
    from scripts.rres_keep_where.data import NearIndex, visual_identity

    if out.exists():
        raise FileExistsError(f'Preserving the existing image stage: {out}')
    pending = roster()
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    from qwen_vl_utils import fetch_image

    with TemporaryDirectory(dir=out.parent, prefix='.rto-field-stage-') as scratch, ThreadPoolExecutor(max_workers=7) as pool:
        stage = Path(scratch) / 'stage'
        stage.mkdir()
        futures = [pool.submit(download, row) for row in pending]
        renderer, stock = renderer_functions(), load_functions()
        historical_encoded, historical_rgb, historical_near, historical_recordings, audit = history()
        copy2(PROTOCOL, stage / 'protocol.md')
        copy2(Path(__file__), stage / 'stage.py')
        current_sha, current_rgb, current_near = set(), set(), NearIndex()
        rows, rejected, transfers = [], [], []
        for i, (row, future) in enumerate(zip(pending, futures, strict=True), 1):
            payload, receipt = future.result()
            candidate = {'rank_in_screen': i, 'pair_id': row['pair_id'], 'image': row['image']}
            transfers.append({**candidate, **receipt})
            if payload is None:
                rejected.append({**candidate, 'reason': receipt['reason']})
                continue
            identity = visual_identity(payload)
            with Image.open(BytesIO(payload)) as image:
                rgb = sha256(image.convert('RGB').tobytes()).hexdigest()
            source_sha, size, digest = identity['image_sha256'], identity['image_size'], identity['dhash64']
            old_near = historical_near.match(digest, size)
            same_recording = any(abs(row['capture_epoch_us'] - time) < FRAME_DISTANCE
                                 for time in historical_recordings[row['prefix']])
            if (source_sha in historical_encoded or identity['pixel_sha256'] in historical_rgb or rgb in historical_rgb
                    or old_near or same_recording or source_sha in current_sha or rgb in current_rgb
                    or current_near.match(digest, size)):
                rejected.append({**candidate, 'reason': 'photo identity or recording proximity',
                                 'prior_dhash_match': old_near, 'prior_same_recording_within_20_seconds': same_recording})
                continue
            try:
                staged = render(stage, row, i, payload, receipt, identity, stock, renderer, fetch_image)
            except (OSError, ValueError) as error:
                rejected.append({**candidate, 'reason': f'{type(error).__name__}: {error}'})
                continue
            current_sha.add(source_sha)
            current_rgb.add(rgb)
            current_near.add(digest, size, staged['blind_id'])
            rows.append(staged)
        review_sheets(stage, rows)
        save(stage / 'private_index.json', {'study_kind': 'rto_field_causality_screen_v1', 'items': rows,
             'model_qa_exposed': False, 'questions_are_geometry_templates': True, 'holdout_materialized': 0})
        save(stage / 'physical_audit.json', {'candidate_freeze_sha256': CENSUS_PIN, 'publisher_revision': REVISION,
             'candidate_parents': len(pending), 'admitted_to_blind_review': len(rows), 'excluded': rejected,
             'holdout_materialized': 0, 'separate_holdout_header_only_probes': 1, 'actual_gpu_requests': 0,
             'qa_model_outcomes_accessed': False, 'transfers': transfers,
             'screen_recordings': dict(Counter(row['prefix'] for row in rows)), 'history': audit})
        save(stage / 'review_freeze.json', {'files': [entry(path, out / path.relative_to(stage))
             for path in sorted((stage / 'review').rglob('*')) if path.is_file()]})
        files = [entry(path, out / path.relative_to(stage)) for path in sorted(stage.rglob('*')) if path.is_file()]
        deps = [CENSUS / 'freeze.json', CENSUS / 'roster.json', RENDERER, *CODE_PINS,
                Path(dual.__file__).resolve(), Path(__file__).resolve(), FONT_PATH]
        files.extend(entry(path) for path in deps)
        save(stage / 'freeze.json', {'files': files})
        stage.rename(out)
    print(f'{len(rows)} images staged for blind review; freeze {verify_freeze(out)}', flush=True)


def processor_replay(out):
    verify_freeze(out)
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    prepared = read(out / 'private_index.json')['items']
    replay_out = out / 'processor_replay'
    if replay_out.exists():
        raise FileExistsError(f'Preserving the existing processor replay: {replay_out}')
    signatures = replay(out, prepared)
    save(replay_out / 'report.json', {'stage': 'cpu_processor_replayed', 'physical_freeze_sha256': verify_freeze(out),
         'parents': len(prepared), 'questions': len(signatures), 'inputs_verified': 4 * len(signatures),
         'gpu_requests': 0, 'resolved_questions': signatures})
    save(replay_out / 'freeze.json', {'files': [entry(path) for path in (replay_out / 'report.json', out / 'freeze.json')]})
    print(f'{len(signatures) * 4} CPU inputs verified; replay freeze {verify_freeze(replay_out)}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    (processor_replay if args.replay_only else prepare)(args.out.resolve())
