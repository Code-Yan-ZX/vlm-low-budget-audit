"""Freeze the oracle panel and exercise the native processor on CPU."""

from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace

from .common import ARMS, MODEL, PRIOR_FREEZE, REFERENCE_RUN, ROOT, UPSTREAM, read, save, sha
from .inputs import dimensions, plan_geometry, pair_request, digest


def ordered(items, label):
    return sorted(items, key=lambda item: sha256(f'{label}:{item["id"]}'.encode()).digest())


def source_panel(annotations):
    manifest = {x['id']: x for x in read(REFERENCE_RUN / 'data/manifest.json')['items']}
    ids = [x['id'] for x in annotations]
    if not 1 <= len(ids) <= 24 or len(ids) != len(set(ids)) or not set(ids) <= set(manifest):
        raise ValueError('Expected up to 24 unique frozen reference questions')
    uri = (REFERENCE_RUN / 'results.sqlite3').as_uri() + '?mode=ro'
    placeholders = ','.join('?' for _ in ids)
    query = f"SELECT id,payload_json FROM records WHERE kind='qa' AND arm='rres20' AND id IN ({placeholders})"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        previous = {i: json.loads(payload) for i, payload in db.execute(query, ids)}
    if set(previous) != set(ids):
        raise ValueError('Historical R-res records are incomplete')
    items, reference = [], {}
    for annotation in annotations:
        i = annotation['id']
        row, old = manifest[i], previous[i]
        if (row['image_path'] != old['image_path'] or row['prompt'] != old['prompt'] or
                sha(row['image_path']) != row['image_sha256']):
            raise ValueError('Historical prompt/image identity drift: ' + i)
        item = {k: row[k] for k in ('id', 'dataset', 'parent', 'image_path', 'image_sha256', 'prompt')}
        item.update(roi=annotation['roi'], role=annotation['role'], source_wh=old['source_image_size'],
                    context_wh=list(dimensions(old['image_grid_thw'][0])),
                    native_visual_tokens=row['native_visual_tokens'])
        items.append(item)
        reference[i] = {k: old[k] for k in ('output_token_ids', 'input_ids_sha256')}
    if len({x['parent'] for x in items}) != len(items):
        raise ValueError('Use one question per parent in the diagnostic panel')
    return items, reference


def cpu_qualification(items, identity):
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    import torch
    from PIL import Image
    from qwen_vl_utils import process_vision_info, smart_resize
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    engine = SimpleNamespace(Image=Image, processor=processor, process_vision_info=process_vision_info)
    rope = SimpleNamespace(config=AutoConfig.from_pretrained(str(MODEL), local_files_only=True))

    def encode(item, pixels):
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': 'file://' + item['image_path'], 'min_pixels': pixels, 'max_pixels': pixels},
            {'type': 'text', 'text': item['prompt']},
        ]}]
        text = engine.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        images, videos = engine.process_vision_info([messages])
        result = engine.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
        return text, result

    audits = {}
    for item in items:
        name = item['id']
        geom = item['geometry'] = plan_geometry(item, smart_resize)
        requested = ((item['native_visual_tokens'] + 4) // 5) * 784
        baseline_text, baseline = encode(item, requested)
        assert digest(baseline.input_ids.contiguous().numpy().tobytes()) == identity[name]['input_ids_sha256'], name
        assert list(dimensions(baseline.image_grid_thw[0].tolist())) == item['context_wh'], name
        pairs = []
        for original in (False, True):
            with pair_request(engine, item, original, True) as (images, _):
                text, encoded = encode(item, requested)
                positions = Qwen2_5_VLModel.get_rope_index(
                    rope, input_ids=encoded.input_ids, image_grid_thw=encoded.image_grid_thw,
                    attention_mask=encoded.attention_mask)
                pixels = (digest(images['context'].tobytes()), digest(images['crop'].tobytes()))
            pairs.append((text, encoded, positions, pixels))
        left, right = (pairs[0][1], pairs[1][1])
        assert pairs[0][0] == pairs[1][0] and baseline_text != pairs[0][0], name
        assert all(torch.equal(left[k], right[k]) for k in ('input_ids', 'attention_mask', 'image_grid_thw')), name
        assert all(torch.equal(a, b) for a, b in zip(pairs[0][2], pairs[1][2])), name
        assert [list(dimensions(x)) for x in left.image_grid_thw.tolist()] == [item['context_wh'], geom['crop_wh']], name
        n = len(baseline.pixel_values)
        assert torch.equal(left.pixel_values[:n], baseline.pixel_values), name
        assert torch.equal(right.pixel_values[:n], baseline.pixel_values), name
        assert not torch.equal(left.pixel_values[n:], right.pixel_values[n:]), name
        assert pairs[0][3][0] == pairs[1][3][0] and pairs[0][3][1] != pairs[1][3][1], name
        uniform_text, uniform = encode(item, geom['uniform_requested_pixels'])
        assert uniform_text == baseline_text, name
        assert [list(dimensions(x)) for x in uniform.image_grid_thw.tolist()] == [geom['uniform_wh']], name
        audits[name] = {'checks_passed': True, 'context_rgb_sha256': pairs[0][3][0],
                        'lr_crop_rgb_sha256': pairs[0][3][1], 'hr_crop_rgb_sha256': pairs[1][3][1]}
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU preflight initialized CUDA')
    return audits


def main(run, annotations_path):
    run = run.resolve()
    if (run / 'freeze.json').exists() or (run / 'launch.json').exists():
        raise FileExistsError('Existing frozen or launched probe preserved')
    items, identity = source_panel(read(annotations_path)['items'])
    audits = cpu_qualification(items, identity)
    counts = Counter(x['dataset'] for x in items)
    gates, timings = [], []
    for dataset in sorted(counts):
        examples = [x for x in items if x['dataset'] == dataset]
        gates.extend(x['id'] for x in ordered(examples, 'gate')[:1])
        timings.extend(x['id'] for x in ordered(examples, 'timing')[:2])
    panel = {'items': items, 'counts_by_dataset': dict(counts), 'gate_ids': gates, 'timing_ids': timings,
             'timing_repeats': 3, 'arms': list(ARMS), 'source_run': str(REFERENCE_RUN)}
    targets = read(REFERENCE_RUN / 'data/targets_private.json')['targets']
    artifacts = {'panel.json': panel, 'cpu_gates.json': audits, 'identity_reference.json': identity,
                 'targets_private.json': {'targets': {x['id']: targets[x['id']] for x in items}},
                 'runtime_config.json': {'queue_wait_seconds': 43200, 'worker_hard_seconds': 1200,
                                         'post_load_seconds': 900}}
    files = []
    for name, value in artifacts.items():
        save(run / name, value)
        files.append(run / name)
    docs = run / 'snapshot/docs'
    docs.mkdir(parents=True, exist_ok=True)
    for name in ('rres_crop_probe_20261120.md', 'rres_scene_analysis_20261120.md', 'RESEARCH_CURRENT.md'):
        files.append(Path(shutil.copyfile(ROOT / 'docs' / name, docs / name)))
    files.append(Path(shutil.copyfile(annotations_path, run / 'snapshot/panel_annotations.json')))
    files.extend(sorted((run / 'snapshot/Qwen_vl/scripts/rres_crop_probe').glob('*.py')))
    files.extend(Path(x['image_path']) for x in items)
    save(run / 'freeze.json', {'prior_freeze_sha256': PRIOR_FREEZE, 'files': [
        {'path': str(path.relative_to(run) if path.is_relative_to(run) else path), 'sha256': sha(path)}
        for path in files]})
    print(f'{len(audits)} CPU image/position gates. {len(items)*len(ARMS)} new QA, {len(timings)*12} timed calls.')


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    cli = parser.parse_args()
    main(cli.run, cli.annotations)
