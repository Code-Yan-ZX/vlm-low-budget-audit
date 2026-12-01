"""Freeze a small panel and execute the author's pinned prompt builders on CPU."""
from __future__ import annotations

import ast
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import string
import struct
import sys
from types import SimpleNamespace

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118'
OLD = ROOT / 'Qwen_vl/outputs/official_reproduction/run_20261117/data'
KIT = Path('/media/disk2/YZX/research/envs/hawk_cvpr2026/lib/python3.10/site-packages/vlmeval')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    body = json.dumps(obj, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != body:
            raise FileExistsError(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding='utf-8')


def prompt_classes():
    namespace = {'pd': pd, 'string': string,
                 'toliststr': lambda value: value if isinstance(value, list) else [value]}
    evidence = []
    for filename, name in [('image_base.py', 'ImageBaseDataset'),
                           ('image_vqa.py', 'ImageVQADataset'),
                           ('image_mcq.py', 'ImageMCQDataset')]:
        path = KIT / 'dataset' / filename
        tree = ast.parse(path.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'build_prompt')
        cls.body = [method]
        cls.decorator_list = []
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        exec(compile(module, str(path), 'exec'), namespace)
        evidence.append({'path': str(path), 'sha256': sha(path), 'class': name,
                         'method_start': method.lineno, 'method_end': method.end_lineno})
    return namespace, evidence


def main():
    out = RUN / 'data'
    public = json.loads((OLD / 'manifest.json').read_text())['items']
    targets_old = json.loads((OLD / 'targets_private.json').read_text())['targets']
    items, targets, provenance = [], {}, []
    for dataset in ['TextVQA_VAL', 'ChartQA_TEST']:
        candidates = [x for x in public if x['dataset'] == dataset]
        candidates.sort(key=lambda x: hashlib.sha256((x['question'] + '\0' + x['parent']).encode()).hexdigest())
        for item in candidates[:32]:
            row = dict(item)
            original = Path(row['image_path'])
            dest = out / 'source_images' / original.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copyfile(original, dest)
            assert sha(dest) == row['image_sha256'] == sha(original)
            row['image_path'] = str(dest.resolve())
            items.append(row)
            targets[row['id']] = targets_old[row['id']]
            provenance.append({'id': row['id'], 'source': str(original), 'sha256': sha(dest)})

    broad = json.loads((ROOT / 'Qwen_vl/outputs/student_broad/run_20261113_v2/manifest.json').read_text())
    source = broad['datasets']['RealWorldQA']
    reserved = json.loads((ROOT / 'Qwen_vl/outputs/research20/run_20261116/manifest.json').read_text())['confirmation_identity_only']
    reserved_hashes = {v for x in reserved for k, v in x.items() if 'sha256' in k and isinstance(v, str)}
    candidates = sorted(source['items'], key=lambda x: hashlib.sha256((x['question'] + '\0' + x['parent_id']).encode()).hexdigest())
    selected, parents, pixels = [], set(), set()
    for x in candidates:
        hashes = {x.get(k) for k in ['image_sha256', 'source_image_sha256', 'pixel_sha256', 'source_pixel_sha256']}
        if hashes & reserved_hashes or x['parent_id'] in parents or x['source_pixel_sha256'] in pixels:
            continue
        selected.append(x)
        parents.add(x['parent_id'])
        pixels.add(x['source_pixel_sha256'])
        if len(selected) == 32:
            break
    assert len(selected) == 32
    by_id = {x['source_id']: x for x in selected}
    anchors = {x['image_source_index'] for x in selected}
    raw_images, annotations = {}, {}
    csv.field_size_limit(sys.maxsize)
    tsv = Path(source['source_tsv'])
    assert sha(tsv) == source['source_tsv_sha256']
    with tsv.open(encoding='utf-8', newline='') as f:
        rows = 0
        for row in csv.DictReader(f, delimiter='\t'):
            rows += 1
            if row['index'] in anchors:
                raw_images[row['index']] = base64.b64decode(row['image'], validate=True)
            if row['index'] in by_id:
                annotations[row['index']] = {k: v for k, v in row.items() if k != 'image'}
        assert rows == 765
    for x in selected:
        raw = raw_images[x['image_source_index']]
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == x['source_image_sha256']
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert('RGB')
            pixel = hashlib.sha256(struct.pack('>II', *rgb.size) + rgb.tobytes()).hexdigest()
            assert pixel == x['source_pixel_sha256']
            extension = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp'}[image.format]
        dest = out / 'source_images' / (digest + extension)
        if not dest.exists():
            dest.write_bytes(raw)
        assert sha(dest) == digest
        ann = annotations[x['source_id']]
        assert ann['question'] == x['question'] and ann['answer'] == x['answers'][0]
        item = {'id': x['item_id'], 'dataset': 'RealWorldQA', 'parent': x['parent_id'],
                'image_path': str(dest.resolve()), 'image_sha256': digest, 'question': x['question'],
                'options': x['options'], 'hint': x['hint']}
        items.append(item)
        targets[item['id']] = {'dataset': 'RealWorldQA', 'source_id': x['source_id'],
                               'answers': x['answers'], 'options': x['options'],
                               'source_annotation_fields': ann}
        provenance.append({'id': item['id'], 'source': str(tsv), 'sha256': digest,
                           'pixel_sha256': pixel, 'image_source_index': x['image_source_index']})

    namespace, prompt_evidence = prompt_classes()
    for item in items:
        name = 'ImageMCQDataset' if item['dataset'] == 'RealWorldQA' else 'ImageVQADataset'
        obj = namespace[name].__new__(namespace[name])
        obj.meta_only = True
        row = dict(targets[item['id']]['source_annotation_fields'], image_path=item['image_path'])
        # Match pandas' default missing-value policy used by the author TSV loader.
        row = pd.Series({k: (float('nan') if v == '' else v) for k, v in row.items()})
        prompt = obj.build_prompt(row)
        assert len(prompt) == 2 and prompt[0]['type'] == 'image' and prompt[1]['type'] == 'text'
        item['prompt'] = prompt[1]['value']
        assert item['question'] in item['prompt']
    assert len(items) == 96 and len({x['id'] for x in items}) == 96
    save(out / 'manifest.json', {'schema': 1, 'items': items, 'per_dataset': 32,
         'selection': 'SHA256(question NUL parent), distinct parent and source pixel; no predictions used',
         'exposure': 'Previously evaluated public panels; not confirmation or unseen data',
         'recipe': 'Author native-resolution preprocessing and prompts; local original TSV bytes, not proven identical HF materialization'})
    save(out / 'targets_private.json', {'targets': targets})
    save(out / 'provenance.json', {'images': provenance, 'prompt_builders': prompt_evidence,
         'reserved_roster_read': 'identity hashes only', 'reserved_count': len(reserved)})
    print(json.dumps({'items': len(items), 'datasets': sorted({x['dataset'] for x in items})}))


if __name__ == '__main__':
    main()
