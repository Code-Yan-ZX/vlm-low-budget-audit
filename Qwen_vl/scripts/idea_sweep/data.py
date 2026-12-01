"""Input-only TRAIN panels; no model output participates in selection.

Fresh parents and decoded images are screened against recorded project inputs.
Discovery and confirmation are disjoint; confirmation is never a training or
checkpoint-selection source. Fixed released shards define a convenience panel,
not a uniform corpus sample or evidence of absence from model pretraining.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from scripts.detail_allocation import data as detail
from scripts.paired_pruning import data as doc
from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.student_transfer.data import materialize_image, pixel_sha256, dhash64

QWEN = Path(__file__).resolve().parents[2]
SIZES = dict(dev=2, fit=48, val=12, screen=24, confirm=48)
SEED = 2026111501
HISTORY = tuple(detail.EXCLUSION_MANIFESTS) + (
    QWEN / 'outputs/detail_allocation/run_20261114/manifest.json',
)


def split_rows(rows, sizes=SIZES):
    if len(rows) != sum(sizes.values()):
        raise ValueError('Explicit panel counts must all be filled')
    result, offset = {}, 0
    for role, size in sizes.items():
        result[role] = [dict(r, role=role, role_rank=j) for j,r in enumerate(rows[offset:offset+size])]
        offset += size
    return result


def history_rows(path):
    raw = json.loads(Path(path).read_text())
    if 'datasets' in raw:
        return [row for d in raw['datasets'].values() for field in ('items','dev') for row in d.get(field, [])]
    return detail._all_rows(raw)


def info_source():
    # Pin the exact revision already used by the project. Store downloads on
    # the research volume, rather than filling the system/home partition.
    path = detail.DEFAULT_INFO_SOURCE.with_name('train-00001-of-00024.parquet')
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download('lmms-lab/DocVQA', 'InfographicVQA/train-00001-of-00024.parquet',
                        repo_type='dataset', revision=detail.INFO_REVISION,
                        local_dir=str(path.parent.parent),
                        cache_dir=str(QWEN / 'outputs/idea_sweep_sources/hf_cache'))
        downloaded = path.parent.parent / 'InfographicVQA/train-00001-of-00024.parquet'
        if downloaded.exists() and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(downloaded)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def build_doc(run, byte_hashes, pixels, refs, sources, need):
    old = json.loads((HISTORY[0]).read_text())
    parents = set(old['exclusions']['parent_ids'])
    for path in HISTORY:
        for row in history_rows(path):
            if row.get('parent_id'):
                parents.add(str(row['parent_id']))
    shards = sorted((doc.TRAIN / 'train_fetch_001/shards').glob('*.parquet'))
    pages, inventory = doc._annotations(shards)
    candidates = [p for p in pages.values() if p['parent_id'] not in parents]
    candidates.sort(key=lambda p: (doc.stable_order(SEED, 'sweep_doc', p['parent_id'], p['page_id']), p['page_id']))
    chosen, rejected, selected_parents = [], [], set()
    for start in range(0, len(candidates), 64):
        for page, raw in doc._image_payloads(candidates[start:start+64]):
            if page['parent_id'] in selected_parents:
                continue
            content_hash = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as image:
                raster = pixel_sha256(image)
                metadata = dict(dhash64=f'{dhash64(image):016x}', image_size=list(image.size))
            near = detail._near_matches(metadata, refs)
            if content_hash in byte_hashes or raster in pixels or near:
                rejected.append(dict(parent_id=page['parent_id'], page_id=page['page_id'], near=near))
                continue
            metadata.update(materialize_image(raw, Path(page['page_id']).suffix, run))
            q = min(page['questions'], key=lambda q: doc.stable_order(SEED, 'qa', q['question_id']))
            row = dict(dataset='DocVQA_TRAIN', item_id='sweep_doc_'+q['question_id'],
                       parent_id=page['parent_id'], question=q['question'], answers=q['answers'],
                       original_split='train', original_questions=page['questions'],
                       source_parquet=page['source']['parquet'], source_row=page['source']['row'], **metadata)
            chosen.append(row); selected_parents.add(page['parent_id'])
            byte_hashes.update((content_hash, row['image_sha256'])); pixels.update((raster,row['pixel_sha256']))
            refs.append(dict(identity=row['item_id'],dataset='DocVQA_TRAIN',**{k:row[k] for k in ('dhash64','image_size')}))
            if len(chosen) == need:
                for path in {r['source_parquet'] for r in chosen}:
                    sources[path] = sha256(path)
                return split_rows(chosen), dict(inventory=inventory, rejected=rejected,
                                               excluded_parent_count=len(parents))
    raise ValueError(f'Only {len(chosen)} clean fresh DocVQA parents; need {need}')


def verify(raw):
    seen = {key:set() for key in ('parent_id','pixel_sha256','image_sha256','item_id')}
    for name, splits in raw['datasets'].items():
        for role, rows in splits.items():
            if len(rows) != raw['sizes'][role]:
                raise ValueError('Panel size mismatch')
            for row in rows:
                if row['role'] != role or row['dataset'] != name or row['original_split'] != 'train':
                    raise ValueError('Role/source mismatch')
                if sha256(row['image_path']) != row['image_sha256']:
                    raise ValueError('Frozen image changed')
                with Image.open(row['image_path']) as image:
                    if pixel_sha256(image) != row['pixel_sha256']:
                        raise ValueError('Frozen raster changed')
                for key, values in seen.items():
                    if row[key] in values:
                        raise ValueError(f'Duplicate across split/dataset: {key}')
                    values.add(row[key])
    return raw


def build(run):
    run = Path(run).resolve(); target=run/'manifest.json'
    if target.exists():
        return verify(json.loads(target.read_text()))
    run.mkdir(parents=True, exist_ok=True)
    # detail._exclusions omits dev in datasets-shaped historical manifests;
    # append those input identities explicitly below before any sampling.
    byte_hashes, pixels, refs, sources, inventory = detail._exclusions(HISTORY)
    for path in HISTORY:
        for row in history_rows(path):
            if not row.get('has_image',True): continue
            byte_hashes.update(row[k] for k in ('image_sha256','source_image_sha256') if row.get(k))
            pixels.update(row[k] for k in ('pixel_sha256','source_pixel_sha256') if row.get(k))
            if row.get('dhash64'):
                refs.append(dict(identity=str(row.get('item_id',row.get('page_id'))),
                                 dataset=row.get('dataset','DocVQA_TRAIN'),
                                 dhash64=row['dhash64'],image_size=row['image_size']))
    datasets, scopes = {}, {}; need=sum(SIZES.values())
    datasets['DocVQA_TRAIN'], scopes['DocVQA_TRAIN'] = build_doc(run,byte_hashes,pixels,refs,sources,need)
    for name, path in [('TextVQA_TRAIN',detail.DEFAULT_TEXT_SOURCE.with_name('train-00001-of-00020.parquet')),
                       ('InfoVQA_TRAIN',info_source())]:
        data=detail._build_dataset(path,name,run,need-2,2,SEED,byte_hashes,pixels,refs)
        datasets[name]=split_rows(data['dev']+data['items'])
        scopes[name]=data['source_scope']; sources[str(path)]=sha256(path)
    raw=dict(schema=1, seed=SEED, sizes=SIZES, datasets=datasets,
             source_scopes=scopes, sources=sources, history_inventory=inventory,
             selection_uses_model_outputs=False,
             scope='Input-selected fresh TRAIN panel; project-disjoint by recorded identities; not proof of pretraining absence or uniform complete-TRAIN sampling.')
    verify(raw); atomic_json(target,raw,frozen=True)
    return raw


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    args=parser.parse_args(); result=build(args.run_dir)
    print(json.dumps(dict(sizes=result['sizes'],datasets=list(result['datasets'])),ensure_ascii=False))
