"""CPU-only full official TSV materialization; no selection and no model loading.

Run --inventory-only first to disclose reserved-identity overlap before preparing
targets. Then --from-inventory prepares every official row in original order.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import string
import struct
import sys
import time

import pandas as pd
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/hawk_full/run_20261118'
DATA = RUN / 'data'
KIT = Path('/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval')
VISION = KIT.parent / 'qwen_vl_utils/vision_process.py'
RESERVED = ROOT / 'Qwen_vl/outputs/research20/run_20261116/manifest.json'
SOURCES = {
    'TextVQA_VAL': ('b233b31f551bbf4056f2f955da3a92cd', 5000, 'image_vqa.py', 'ImageVQADataset'),
    'ChartQA_TEST': ('c902e0aa9be5582a7aad6dcf52734b42', 2500, 'image_vqa.py', 'ImageVQADataset'),
    'RealWorldQA': ('4de008f55dc4fd008ca9e15321dc44b7', 765, 'image_mcq.py', 'ImageMCQDataset'),
}
MIN_PIXELS, MAX_PIXELS = 1280 * 784, 16384 * 784


def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    body = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise FileExistsError(f'Preserving existing different file: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding='utf-8')


def smart_resize_ast():
    tree = ast.parse(VISION.read_text(encoding='utf-8'))
    names = {'round_by_factor', 'ceil_by_factor', 'floor_by_factor', 'smart_resize'}
    nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    ns = {'math': math, 'IMAGE_FACTOR': 28, 'MIN_PIXELS': 4 * 784,
          'MAX_PIXELS': 16384 * 784, 'MAX_RATIO': 200}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(VISION), 'exec'), ns)
    return ns['smart_resize']


def prompt_classes():
    ns = {'pd': pd, 'string': string, 'toliststr': lambda v: v if isinstance(v, list) else [v]}
    evidence = []
    for filename, name in [('image_base.py', 'ImageBaseDataset'),
                           ('image_vqa.py', 'ImageVQADataset'),
                           ('image_mcq.py', 'ImageMCQDataset')]:
        path = KIT / 'dataset' / filename
        tree = ast.parse(path.read_text(encoding='utf-8'))
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == name)
        method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'build_prompt')
        cls.body, cls.decorator_list = [method], []
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), 'exec'), ns)
        evidence.append({'path': str(path), 'sha256': digest(path), 'class': name,
                         'method_start': method.lineno, 'method_end': method.end_lineno})
    return ns, evidence


def reserved_identities():
    # The reserved branch contains identity fields only. No reserved targets or
    # answers are accessed, joined, copied, or used for selecting official rows.
    rows = json.loads(RESERVED.read_text(encoding='utf-8'))['confirmation_identity_only']
    allowed = {'dataset', 'image_sha256', 'item_id', 'parent_id', 'pixel_sha256'}
    assert len(rows) == 240 and all(set(r) <= allowed for r in rows)
    return rows


def materialize(raw, resize):
    sha = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        width, height = image.size
        rgb = image.convert('RGB')
        pixel = hashlib.sha256(struct.pack('>II', width, height) + rgb.tobytes()).hexdigest()
        # qwen-vl-utils uses a white background for RGBA; retain both identities.
        if image.mode == 'RGBA':
            native_rgb = Image.new('RGB', image.size, (255, 255, 255))
            native_rgb.paste(image, mask=image.split()[3])
            native_pixel = hashlib.sha256(struct.pack('>II', width, height) + native_rgb.tobytes()).hexdigest()
        else:
            native_pixel = pixel
        image_format, image_mode = image.format, image.mode
        extension = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp', 'GIF': '.gif',
                     'BMP': '.bmp', 'TIFF': '.tiff'}.get(image_format, '.img')
    path = DATA / 'source_images' / (sha + extension)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert digest(path) == sha
    else:
        path.write_bytes(raw)  # Original decoded source bytes; never PIL.save.
    h, w = resize(height, width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    n = h * w // 784
    return {'image_path': str(path.resolve()), 'image_sha256': sha, 'pixel_sha256': pixel,
            'qwen_rgb_pixel_sha256': native_pixel, 'width': width, 'height': height,
            'image_mode': image_mode, 'image_format': image_format, 'encoded_bytes': len(raw),
            'resized_height': h, 'resized_width': w, 'native_visual_tokens': n,
            'image_grid_thw': [1, h // 14, w // 14]}


def inventory():
    resize = smart_resize_ast()
    reserved = reserved_identities()
    reserved_bytes = {r['image_sha256'] for r in reserved}
    reserved_pixels = {r['pixel_sha256'] for r in reserved}
    datasets = {}
    for name, (expected_md5, expected_count, _, _) in SOURCES.items():
        source = Path('/media/disk2/YZX/LMUData') / (name + '.tsv')
        sh, md5 = digest(source), digest(source, 'md5')
        assert md5 == expected_md5, (name, md5, expected_md5)
        direct, refs, order, fields = {}, {}, [], None
        with source.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f, delimiter='\t')
            fields = reader.fieldnames
            for line_no, row in enumerate(reader, 2):
                idx = row['index']
                assert idx not in refs and idx not in direct, (name, idx)
                order.append({'source_id': idx, 'source_line': line_no})
                image = row['image']
                if len(image) <= 64:
                    refs[idx] = image
                else:
                    raw = base64.b64decode(image, validate=True)
                    direct[idx] = materialize(raw, resize)
        assert len(order) == expected_count, (name, len(order), expected_count)
        resolved = []
        for row in order:
            idx, chain = row['source_id'], [row['source_id']]
            while idx not in direct:
                assert idx in refs, (name, idx, 'unresolved image reference')
                idx = refs[idx]
                assert idx not in chain, (name, chain, idx, 'cycle')
                chain.append(idx)
            info = dict(direct[idx])
            info.update(row, image_source_index=idx, image_reference_chain=chain)
            info['reserved_byte_match'] = info['image_sha256'] in reserved_bytes
            info['reserved_pixel_match'] = info['pixel_sha256'] in reserved_pixels
            resolved.append(info)
        byte_matches = [r for r in resolved if r['reserved_byte_match']]
        pixel_matches = [r for r in resolved if r['reserved_pixel_match']]
        datasets[name] = {'source_tsv': str(source), 'source_tsv_sha256': sh,
            'source_tsv_md5': md5, 'official_md5': expected_md5, 'official_md5_matches': True,
            'source_url': f'https://opencompass.openxlab.space/utils/VLMEval/{name}.tsv',
            'fields': fields, 'rows': len(resolved), 'image_anchor_rows': len(direct),
            'image_reference_rows': len(refs), 'unique_encoded_images': len({r['image_sha256'] for r in resolved}),
            'unique_rgb_parents': len({r['pixel_sha256'] for r in resolved}),
            'reserved_byte_matching_rows': len(byte_matches), 'reserved_pixel_matching_rows': len(pixel_matches),
            'reserved_byte_matching_parents': len({r['image_sha256'] for r in byte_matches}),
            'reserved_pixel_matching_parents': len({r['pixel_sha256'] for r in pixel_matches}),
            'reserved_matching_source_ids': [r['source_id'] for r in resolved if r['reserved_byte_match'] or r['reserved_pixel_match']],
            'items': resolved}
        print(json.dumps({'dataset': name, **{k: v for k, v in datasets[name].items()
              if k in ['rows', 'image_anchor_rows', 'image_reference_rows', 'unique_encoded_images',
                       'unique_rgb_parents', 'reserved_byte_matching_rows', 'reserved_pixel_matching_rows']}}), flush=True)
    result = {'schema': 1, 'datasets': datasets, 'reserved_roster': str(RESERVED),
              'reserved_roster_count': 240, 'reserved_access': 'confirmation_identity_only; no answers',
              'policy': 'Every official TSV row retained; overlap disclosed, never silently excluded',
              'raw_image_materialization': 'base64 decode to original bytes without image re-encoding',
              'geometry_method': 'AST-executed qwen-vl-utils0.0.11 smart_resize; no vision encoder or CUDA',
              'geometry_source': {'path': str(VISION), 'sha256': digest(VISION)},
              'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS}
    save(DATA / 'inventory.json', result)
    return result


def prepare(inv):
    namespace, prompt_evidence = prompt_classes()
    items, targets = [], {}
    annotation_checks = {}
    for name, (_, expected_count, _, prompt_class) in SOURCES.items():
        src = inv['datasets'][name]
        assert digest(src['source_tsv']) == src['source_tsv_sha256']
        # This is the author's pandas missing-value policy, independent of the
        # earlier answer-free image identity pass. Image strings need not stay.
        frame = pd.read_csv(src['source_tsv'], sep='\t', dtype={'index': str},
                            usecols=lambda c: c != 'image')
        assert len(frame) == expected_count
        infos = {r['source_id']: r for r in src['items']}
        counts = Counter()
        option_counts = Counter()
        for ordinal, (_, row) in enumerate(frame.iterrows()):
            source_id = str(row['index'])
            image = infos[source_id]
            uid = f'{name}_{source_id}'
            assert uid not in targets
            obj = namespace[prompt_class].__new__(namespace[prompt_class])
            obj.meta_only = True
            prompt_row = row.copy()
            prompt_row['image_path'] = image['image_path']
            built = obj.build_prompt(prompt_row)
            assert len(built) == 2 and built[0]['type'] == 'image' and built[1]['type'] == 'text'
            assert built[0]['value'] == image['image_path']
            options = {c: str(row[c]) for c in string.ascii_uppercase if c in row and pd.notna(row[c])}
            hint = str(row['hint']) if 'hint' in row and pd.notna(row['hint']) else None
            item = {'id': uid, 'dataset': name, 'parent': 'pixel_' + image['pixel_sha256'],
                    'source_id': source_id, 'source_line': image['source_line'], 'source_ordinal': ordinal,
                    'image_source_index': image['image_source_index'], 'image_path': image['image_path'],
                    'image_sha256': image['image_sha256'], 'pixel_sha256': image['pixel_sha256'],
                    'question': str(row['question']), 'prompt': built[1]['value'],
                    'native_visual_tokens': image['native_visual_tokens'], 'image_grid_thw': image['image_grid_thw']}
            if options:
                item['options'] = options
            if hint is not None:
                item['hint'] = hint
            annotation = {k: (None if pd.isna(v) else (v.item() if hasattr(v, 'item') else v)) for k, v in row.items()}
            assert annotation['answer'] is not None
            raw_answer = annotation['answer']
            if isinstance(raw_answer, str):
                try:
                    answers = ast.literal_eval(raw_answer)
                except (ValueError, SyntaxError):
                    answers = raw_answer
            else:
                answers = raw_answer
            if not isinstance(answers, list):
                answers = [str(answers)]
            # ChartQA has ten rows with literal numeric lists (e.g. [2014,2016]);
            # preserve their annotation types. The official relaxed scorer itself
            # converts each element to str. TextVQA votes must remain strings.
            assert answers and all(isinstance(a, (str, int, float)) for a in answers), (uid, answers)
            if name == 'TextVQA_VAL':
                assert len(answers) == 10 and all(isinstance(a, str) for a in answers), (uid, answers)
            if name == 'RealWorldQA':
                assert 2 <= len(options) <= 4 and answers[0] in options, (uid, options, answers)
                option_counts[len(options)] += 1
            counts[len(answers)] += 1
            items.append(item)
            targets[uid] = {'dataset': name, 'source_id': source_id, 'source_line': image['source_line'],
                            'answers': answers, 'answer_raw': raw_answer,
                            'options': options, 'source_annotation_fields': annotation,
                            'metric': 'official_ms_vlmeval_0.0.18_native_local'}
        annotation_checks[name] = {'all_answers_present': True,
            'answer_list_length_histogram': {str(k): v for k, v in sorted(counts.items())},
            'option_count_histogram': {str(k): v for k, v in sorted(option_counts.items())},
            'all_source_rows_in_original_order': True, 'rows': expected_count}
    assert len(items) == 8265 and len(targets) == 8265
    forbidden = {'answer', 'answers', 'answer_raw', 'target', 'targets', 'source_annotation_fields', 'metric'}
    assert all(not (forbidden & set(r)) for r in items)
    save(DATA / 'manifest.json', {'schema': 1, 'items': items,
         'dataset_counts': {n: x['rows'] for n, x in inv['datasets'].items()},
         'selection': 'No sampling, filtering, deduplication of questions, or prediction-based selection; every source TSV row in original order',
         'exposure': 'Full public official TSV benchmarks; previously exposed rows included; not independent confirmation',
         'profile': 'HAWK author native resolution, ms-vlmeval0.0.18 task prompts, no custom prompt',
         'reserved_overlap': {n: {k: v for k, v in x.items() if k.startswith('reserved_')} for n, x in inv['datasets'].items()}})
    save(DATA / 'targets_private.json', {'schema': 1, 'targets': targets})
    timing = []
    for name in SOURCES:
        candidates = sorted((r for r in items if r['dataset'] == name),
                            key=lambda r: hashlib.sha256((r['question'] + '\0' + r['parent']).encode('utf-8')).hexdigest())
        parents = set()
        for row in candidates:
            if row['parent'] in parents:
                continue
            timing.append(row)
            parents.add(row['parent'])
            if len(parents) == 8:
                break
        assert len(parents) == 8
    save(DATA / 'timing_manifest.json', {'schema': 1, 'items': timing,
        'selection': 'Per dataset first 8 distinct RGB parents by SHA256(question NUL parent); no answers or predictions used',
        'dataset_counts': {n: 8 for n in SOURCES}, 'parent_count': 24,
        'main_manifest_ids': [r['id'] for r in timing]})
    geometry = {}
    for name, src in inv['datasets'].items():
        rows = src['items']
        n = sorted(r['native_visual_tokens'] for r in rows)
        maximum = max(n)
        geometry[name] = {'questions': len(rows), 'distinct_rgb_parents': src['unique_rgb_parents'],
            'native_visual_tokens_min': n[0], 'native_visual_tokens_max': maximum,
            'native_visual_tokens_mean': sum(n) / len(n),
            'native_visual_tokens_quantiles_nearest_rank': {str(p): n[max(0, math.ceil(p * len(n)) - 1)] for p in [.5, .9, .95, .99]},
            'native_visual_tokens_histogram': {str(k): v for k, v in sorted(Counter(n).items())},
            'maximum_rows': [{k: r[k] for k in ['source_id', 'source_line', 'width', 'height', 'resized_height', 'resized_width',
                             'native_visual_tokens', 'image_grid_thw', 'image_path', 'image_sha256']} for r in rows if r['native_visual_tokens'] == maximum],
            'maximum_cpu_pixel_values_float32_bytes': maximum * 4 * 1176 * 4,
            'maximum_decoder_image_kv_bf16_bytes_estimate': maximum * 28 * 2 * 4 * 128 * 2,
            'resource_estimate_scope': 'pixel_values=[4N,1176] float32 and 28layer/4kvhead/128dim BF16 decoder image KV only; excludes prompt/output KV, model weights, vision attention/intermediates, scorer, allocator, runtime; not a measured GPU peak'}
    save(DATA / 'geometry.json', {'schema': 1, 'datasets': geometry, 'min_pixels': MIN_PIXELS,
        'max_pixels': MAX_PIXELS, 'method': inv['geometry_method'], 'geometry_source': inv['geometry_source'],
        'all_rows': [{k: r[k] for k in ['id', 'dataset', 'source_id', 'parent', 'native_visual_tokens', 'image_grid_thw']} for r in items]})
    save(DATA / 'provenance.json', {'schema': 1, 'sources': {n: {k: v for k, v in x.items() if k != 'items'} for n, x in inv['datasets'].items()},
        'annotation_checks': annotation_checks, 'prompt_builders': prompt_evidence,
        'reserved_roster_read': 'Only confirmation_identity_only branch; 240 identity records, no reserved answers',
        'all_official_rows_retained': True, 'manifest_gold_free': True,
        'physical_image_dedup_only': 'Images named by original encoded SHA256; all questions retained',
        'image_bytes': 'Original TSV base64 decoded bytes, no PIL re-encoding; all decoded with Pillow and RGB identity hashed',
        'source_version_scope': 'Local TSVs exactly match pinned ms-vlmeval0.0.18 official MD5; not proven identical to every HF/author historical materialization',
        'preparation_script': str(Path(__file__).resolve()), 'preparation_script_sha256': digest(__file__),
        'preparation_runtime': {'python': sys.version, 'pandas': pd.__version__, 'Pillow': PIL.__version__},
        'torch_imported': 'torch' in sys.modules})
    print(json.dumps({'status': 'prepared', 'questions': len(items), 'targets': len(targets),
                      'native_N_max': {n: x['native_visual_tokens_max'] for n, x in geometry.items()},
                      'torch_imported': 'torch' in sys.modules}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inventory-only', action='store_true')
    p.add_argument('--from-inventory', action='store_true')
    args = p.parse_args()
    csv.field_size_limit(sys.maxsize)
    inv = json.loads((DATA / 'inventory.json').read_text(encoding='utf-8')) if args.from_inventory else inventory()
    if not args.inventory_only:
        prepare(inv)


if __name__ == '__main__':
    main()
