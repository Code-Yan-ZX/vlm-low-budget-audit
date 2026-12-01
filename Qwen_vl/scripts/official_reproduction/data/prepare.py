"""Freeze a bounded, outcome-blind panel from existing official source TSVs.

Only preexisting identity metadata participates in selection. Selected source
image bytes are decoded from local base64 TSVs without PIL re-encoding. The
reserved 240-image roster is read for identities only; its images/answers are
never opened. No old predictions or model weights are loaded.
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
from pathlib import Path
import statistics
import struct
import sys

from PIL import Image, __version__ as PIL_VERSION

try:
    from . import helpers
except ImportError:
    import helpers

REPO = Path(__file__).resolve().parents[4]
OUTPUT = REPO / 'Qwen_vl/outputs/official_reproduction/run_20261117/data'
TRANSFER = REPO / 'Qwen_vl/outputs/student_transfer/run_20261112/manifest.json'
BROAD = REPO / 'Qwen_vl/outputs/student_broad/run_20261113_v2/manifest.json'
RESERVED = REPO / 'Qwen_vl/outputs/research20/run_20261116/manifest.json'
COUNTS = {'TextVQA_VAL': 5000, 'DocVQA_VAL': 5349, 'ChartQA_TEST': 2500}


def pixel_sha(image):
    rgb = image.convert('RGB')
    return hashlib.sha256(struct.pack('>II', *rgb.size) + rgb.tobytes()).hexdigest()


def write_once(path, value):
    path = Path(path)
    payload = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError('Refusing to overwrite different frozen content: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(payload)


def parse_answers(text, dataset):
    if dataset == 'ChartQA_TEST':
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            parsed = text
        return [str(x) for x in parsed] if isinstance(parsed, list) else [text]
    parsed = ast.literal_eval(text)
    if isinstance(parsed, str):
        parsed = [parsed]
    if not isinstance(parsed, list) or not parsed or not all(isinstance(x, str) for x in parsed):
        raise ValueError('Invalid native labels')
    if dataset == 'TextVQA_VAL' and len(parsed) != 10:
        raise ValueError('Original ten votes required')
    return parsed


def select_identities(items, count, reserved):
    # Deliberately do not consult answers, old predictions, scores, student
    # recovery, difficulty, truncation, image dimensions, or candidate tokens.
    candidates, excluded = [], Counter()
    for item in items:
        parent = item['parent_id']
        hashes = {item.get(k) for k in ('image_sha256', 'source_image_sha256',
                                       'pixel_sha256', 'source_pixel_sha256')}
        if (item['dataset'].startswith('DocVQA') and parent in reserved['doc_parents']) or hashes & reserved['hashes']:
            excluded['reserved_identity_overlap'] += 1
            continue
        key = hashlib.sha256((item['question'] + '\0' + parent).encode()).hexdigest()
        candidates.append((key, item['item_id'], item))
    selected, parents, source_pixels = [], set(), set()
    for key, _, item in sorted(candidates):
        if item['parent_id'] in parents or item['source_pixel_sha256'] in source_pixels:
            excluded['already_selected_parent_or_source_pixel'] += 1
            continue
        selected.append(dict(item, selection_sha256=key))
        parents.add(item['parent_id'])
        source_pixels.add(item['source_pixel_sha256'])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError('Insufficient distinct eligible parents')
    return selected, dict(excluded)


def source_panel(dataset, selected, source_tsv, out):
    csv.field_size_limit(sys.maxsize)
    selected_by_id = {x['source_id']: x for x in selected}
    anchors = {x['image_source_index'] for x in selected}
    annotations, raw_images = {}, {}
    row_count = 0
    with Path(source_tsv).open(newline='', encoding='utf-8') as stream:
        for position, row in enumerate(csv.DictReader(stream, delimiter='\t')):
            row_count += 1
            index = row['index']
            if index in selected_by_id:
                old = selected_by_id[index]
                if row['question'] != old['question'] or parse_answers(row['answer'], dataset) != old['answers']:
                    raise ValueError('Source question/labels do not match identity index')
                annotations[index] = {k: v for k, v in row.items() if k != 'image'}
                annotations[index]['source_row'] = position
            if index in anchors:
                if len(row['image']) <= 50:
                    raise ValueError('Index anchor unexpectedly references another row')
                raw_images[index] = base64.b64decode(row['image'], validate=True)
    if row_count != COUNTS[dataset] or set(annotations) != set(selected_by_id) or set(raw_images) != anchors:
        raise ValueError('Source count or selected coverage mismatch')
    public, targets, sources = [], {}, []
    for item in selected:
        index = item['source_id']
        raw = raw_images[item['image_source_index']]
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item['source_image_sha256']:
            raise ValueError('Embedded source image SHA mismatch')
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            dimensions, raster = list(image.size), pixel_sha(image)
            mode, fmt = image.mode, image.format
        if dimensions != item['image_size'] or raster != item['source_pixel_sha256']:
            raise ValueError('Embedded source image pixel identity changed')
        extension = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp', 'TIFF': '.tif'}.get(fmt)
        if extension is None:
            raise ValueError('Unsupported original image format: ' + str(fmt))
        path = out / 'source_images' / (digest + extension)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if helpers.sha256(path) != digest:
                raise ValueError('Existing source-byte image changed')
        else:
            with path.open('xb') as stream:
                stream.write(raw)
        existing = Path(item['image_path'])
        if helpers.sha256(existing) != item['image_sha256']:
            raise ValueError('Existing legacy materialized input changed')
        with Image.open(existing) as image:
            image.load()
            if list(image.size) != dimensions or pixel_sha(image) != item['pixel_sha256']:
                raise ValueError('Existing materialized input pixels changed')
        iid = item['item_id']
        public.append(dict(id=iid, dataset=dataset, parent=item['parent_id'],
                           image_path=str(path.resolve()), image_sha256=digest,
                           question=item['question']))
        annotation = annotations[index]
        targets[iid] = dict(dataset=dataset, source_id=index,
                            answers=parse_answers(annotation['answer'], dataset),
                            source_answer_text=annotation['answer'],
                            metric=helpers.metric_name(dataset),
                            source_annotation_fields=annotation)
        sources.append(dict(id=iid, source_id=index, source_row=annotation['source_row'],
                            image_source_index=item['image_source_index'],
                            source_image_sha256=digest, source_pixel_sha256=raster,
                            image_size=dimensions, image_mode=mode, image_format=fmt,
                            selection_sha256=item['selection_sha256'],
                            existing_materialized_image_path=str(existing.resolve()),
                            existing_materialized_image_sha256=item['image_sha256'],
                            existing_materialized_pixel_sha256=item['pixel_sha256'],
                            source_and_existing_bytes_identical=digest == item['image_sha256']))
    return public, targets, sources


def prepare(output_dir, per_dataset=96, token_model=None):
    out = Path(output_dir).resolve()
    old_transfer = json.loads(TRANSFER.read_text())
    old_broad = json.loads(BROAD.read_text())
    reserved_rows = json.loads(RESERVED.read_text())['confirmation_identity_only']
    if len(reserved_rows) != 240:
        raise ValueError('Unexpected protected identity roster size')
    reserved = {'doc_parents': {x['parent_id'] for x in reserved_rows if x['dataset'].startswith('DocVQA')},
                'hashes': {x[k] for x in reserved_rows for k in ('image_sha256', 'pixel_sha256')}}
    all_public, all_targets, all_sources, dataset_info = [], {}, [], {}
    source_files = {str(p): helpers.sha256(p) for p in (TRANSFER, BROAD, RESERVED)}
    for dataset in helpers.DATASETS:
        index = (old_broad if dataset == 'ChartQA_TEST' else old_transfer)['datasets'][dataset]
        source_tsv = Path(index['source_tsv'])
        if helpers.sha256(source_tsv) != index['source_tsv_sha256']:
            raise ValueError('Frozen original source TSV changed')
        source_files[str(source_tsv)] = index['source_tsv_sha256']
        if len(index['items']) != COUNTS[dataset]:
            raise ValueError('Identity-index dataset count changed')
        selected, excluded = select_identities(index['items'], per_dataset, reserved)
        public, targets, sources = source_panel(dataset, selected, source_tsv, out)
        if helpers.sha256(source_tsv) != index['source_tsv_sha256']:
            raise ValueError('Original source TSV changed during parsing')
        all_public.extend(public); all_targets.update(targets); all_sources.extend(sources)
        dataset_info[dataset] = dict(source_tsv=str(source_tsv.resolve()),
                                    source_tsv_sha256=index['source_tsv_sha256'],
                                    source_rows=COUNTS[dataset], selected=len(public),
                                    unique_parents=len({x['parent'] for x in public}),
                                    unique_source_pixels=len({x['source_pixel_sha256'] for x in sources}),
                                    excluded=excluded,
                                    width_range=[min(x['image_size'][0] for x in sources),max(x['image_size'][0] for x in sources)],
                                    height_range=[min(x['image_size'][1] for x in sources),max(x['image_size'][1] for x in sources)])
        print(dataset, len(public), 'source-byte images prepared', flush=True)
    allowed = {'id', 'dataset', 'parent', 'image_path', 'image_sha256', 'question'}
    if any(set(x) != allowed for x in all_public):
        raise ValueError('Unexpected public field; possible label leakage')
    if len({x['id'] for x in all_public}) != len(all_public):
        raise ValueError('Duplicate public IDs')
    manifest = dict(schema=1, role='bounded official-source reproduction panel; publicly exposed; not independent confirmation',
                    items=all_public, per_dataset=per_dataset,
                    selection='Per dataset sort SHA256(UTF8(original_question + NUL + parent)), item_id tie-break; greedily take one per parent and exact source-pixel raster, excluding protected240 identity overlap. No gold/prediction/difficulty selection.',
                    image_policy='Exact embedded original bytes decoded from existing local TSVs; never PIL-saved/re-encoded; prior materialized image paths kept separately in provenance.')
    recipes = dict(schema=1, prompt_profiles=list(helpers.PROFILES),
                   qzoom_official_lmms=dict(source_commit='ff84b1188933a75b8b49b3dc4a7c8cffdf602329',
                    task_defaults_and_chat_wrapper=True,
                    chartqa_chat_suffix_appended_after_task_suffix=True,
                    system_message='ROI-on branch inserts You are a helpful assistant.; ROI-off does not force this system. Runner must record branch behavior.',
                    note='LMU source TSVs are reused; no claim established that this is byte-identical to the pinned HF dataset revision in author lmms-eval.'),
                   vlmevalkit_qwen3_adaptation=dict(note='Hi-Lo pinned code has a single-image example, no released benchmark harness. This is an explicit local evaluation adaptation, not a complete paper-recipe reproduction.'),
                   datasets={d:{p:dict(prompt_transform='TextVQA.capitalize only for Q-Zoom; source original question retained in manifest',
                        example_final_user_text=helpers.prompt_text(d,next(x['question'] for x in all_public if x['dataset']==d),p),
                        generation_kwargs=helpers.generation_kwargs(d,p),metric=helpers.metric_name(d,p)) for p in helpers.PROFILES} for d in helpers.DATASETS},
                   metric_source_files=helpers.source_metadata(),
                   chartqa_list_label_policy='Q-Zoom profile compares original scalar source_answer_text, including list-shaped strings; VLMEvalKit profile treats successfully parsed lists as alternatives. Both are retained; no silent conversion between profiles.')
    token_info = {'status':'not_requested','model_weights_loaded':False,'GPU_calls':0}
    if token_model:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(token_model, local_files_only=True)
        token_info = {'status':'complete','tokenizer_path':str(Path(token_model).resolve()),'model_weights_loaded':False,'GPU_calls':0,'datasets':{}}
        for d in helpers.DATASETS:
            items = [x for x in all_public if x['dataset']==d]
            row = {}
            for profile in helpers.PROFILES:
                values = [len(tokenizer(helpers.prompt_text(d,x['question'],profile),add_special_tokens=False)['input_ids']) for x in items]
                row[profile] = {'min':min(values),'median':statistics.median(values),'max':max(values),'per_item':{x['id']:n for x,n in zip(items,values)}}
            token_info['datasets'][d] = row
        token_info['boundary'] = 'User-text tokens only; excludes chat-template, system and visual placeholder tokens. Tokenizer is local Qwen3-VL-8B, not a claim of Q-Zoom-4B tokenizer identity.'
    write_once(out/'manifest.json', manifest)
    write_once(out/'targets_private.json', dict(schema=1, role='CPU scoring only; never pass this file to model generation',targets=all_targets))
    write_once(out/'input_provenance.json', dict(schema=1, sources=source_files, datasets=dataset_info, items=all_sources,
               reserved240=dict(identity_roster=str(RESERVED),identities_only=True,count=240,protected_images_opened=0,protected_answers_read=False),
               label_selection=False, old_predictions_read=False, PIL_reencoding=False, pillow_version=PIL_VERSION))
    write_once(out/'recipe_profiles.json', recipes)
    write_once(out/'text_token_lengths.json', token_info)
    freeze_sources = dict(source_files)
    for p in helpers.source_paths()+[Path(__file__).resolve(),Path(helpers.__file__).resolve(),Path(__file__).parent/'__init__.py']:
        freeze_sources[str(p)] = helpers.sha256(p)
    images = {x['image_path']:x['image_sha256'] for x in all_public}
    generated = {str(out/n):helpers.sha256(out/n) for n in ['manifest.json','targets_private.json','input_provenance.json','recipe_profiles.json','text_token_lengths.json']}
    freeze = dict(schema=1, source_files=freeze_sources, images=images, artifacts=generated,
                  scope='CPU data preparation only; no model inference/training',image_count=len(images),selected_questions=len(all_public))
    write_once(out/'freeze.json', freeze)
    report = dict(status='complete', questions=len(all_public),datasets=dataset_info, source_image_bytes_preserved=True,
                  all_images_readable=True,all_source_labels_verified=True,public_manifest_has_no_gold=True,
                  protected_images_opened=0,old_predictions_read=False,model_weights_loaded=False,GPU_calls=0,
                  manifest_path=str(out/'manifest.json'),targets_private_path=str(out/'targets_private.json'),
                  freeze_path=str(out/'freeze.json'),token_length_status=token_info['status'])
    write_once(out/'preparation_report.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    parser.add_argument('--per-dataset',type=int,default=96)
    parser.add_argument('--token-model',type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output_dir,args.per_dataset,args.token_model),ensure_ascii=False,indent=2))
