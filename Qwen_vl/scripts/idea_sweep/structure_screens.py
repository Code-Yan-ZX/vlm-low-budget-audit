"""Input-derived structural selectors on TRAIN and native MCQ/yes-no panels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import re
import time
import traceback

from PIL import Image
import torch

from scripts.paired_pruning.artifacts import atomic_json,sha256
from scripts.student_broad import runtime as broad
from scripts.student_broad.metrics import score_item as broad_score
from . import runtime
from .annotations import build_structure_metadata
from .student import select_atomic_groups,select_supported_fields,select_connected_paths,select_negative_coverage

QWEN=Path(__file__).resolve().parents[2]


def build_side_manifest(run_dir):
    """Public benchmark inputs were previously observed; this is not a blind set."""
    path=Path(run_dir)/'side_manifest.json'
    if path.exists():return json.loads(path.read_text())
    source=QWEN/'outputs/student_broad/run_20261113_v2/manifest.json'
    old=json.loads(source.read_text());datasets={}
    for dataset,count in (('AI2D_TEST',32),('POPE',64)):
        data=old['datasets'][dataset]['items'];parents=set();chosen=[]
        order=sorted(data,key=lambda r:hashlib.sha256(('2026111502:'+str(r['item_id'])).encode()).hexdigest())
        for row in order:
            parent=row.get('pixel_sha256',row['image_sha256'])
            if parent in parents:continue
            parents.add(parent);chosen.append(dict(row,role='side',parent_id=parent))
            if len(chosen)==count:break
        if len(chosen)!=count:raise ValueError('Insufficient independent side-panel images')
        datasets[dataset]=chosen
    result=dict(schema=1,datasets=datasets,source=str(source),source_sha256=sha256(source),
        selection='Fixed input-ID hash; one question per image; no answer/prediction selection',
        scope='Native-task diagnostic from previously observed public benchmarks. No side-panel training or checkpoint selection.')
    atomic_json(path,result,frozen=True);return result


def public(item):
    return runtime.public_item(item) if item['dataset'].endswith('_TRAIN') else broad.public_item(item)


def prepare(engine,item):
    return runtime.prepare_context(engine,public(item)) if item['dataset'].endswith('_TRAIN') else broad.prepare(engine,public(item))


def score(item,text):
    return runtime.score_item(item,text) if item['dataset'].endswith('_TRAIN') else float(
        broad_score(item['dataset'],text,item['answers'],metadata=item))


def metadata(engine,item):
    clean=runtime.public_item(item)
    # Geometry is the common FixedRes input path. The original dataset prompt
    # does not alter image sizing; OCR/connector extraction reads image pixels.
    image,affine=runtime.stock_image(engine,clean)
    return build_structure_metadata(item,affine)


def select_structure(scores,meta,kind,question,k=256):
    fallback=None
    groups=meta.get('atomic_groups',[])
    try:
        if kind=='atomic':
            keep=select_atomic_groups(scores,groups,k)
        elif kind=='random_atomic':
            permutation=list(range(len(scores)));random.Random(20261115).shuffle(permutation)
            keep=select_atomic_groups(scores,[[permutation[i] for i in g] for g in groups],k)
        elif kind=='field':keep=select_supported_fields(scores,meta.get('field_bundles',[]),k)
        elif kind=='paths':keep=select_connected_paths(scores,meta.get('connector_paths',[]),k)
        elif kind=='negative':
            n=len(scores);side=int(n**.5)
            y=torch.arange(n,device=scores.device)//side;x=torch.arange(n,device=scores.device)%side
            regions=((y*4//side)*4+x*4//side).long()
            needs=bool(re.search(r'\b(is|are|does|do|any|exist|present|without|not)\b',question.casefold()))
            keep=select_negative_coverage(scores,regions,k,needs,quota=4)
        else:raise ValueError('Unknown structure selector')
    except ValueError as exc:
        # A declared input-only fallback is part of this actual deployable
        # policy. Never drop the failed image from the accuracy denominator.
        fallback=str(exc);keep=runtime.score_keep(scores,k)
    return keep,dict(fallback=fallback,groups=len(groups),fields=len(meta.get('field_bundles',[])),
        paths=len(meta.get('connector_paths',[])),annotation_scope='input-derived silver; no gold semantic relation claim')


def infer_structure(engine,item,model,kind,cap=128,fixed=False):
    runtime.sync();start=time.perf_counter();ctx=prepare(engine,item)
    # Raising the unused bag length guard changes no trainable tensor.
    if not model.config['ordered']:model.config['max_question_tokens']=4096
    with torch.no_grad():scores=runtime.scorer_output(model,ctx)['scores'].reshape(-1)
    meta=metadata(engine,item)
    keep,audit=select_structure(scores,meta,kind,item['question'])
    result=runtime.generate(engine,ctx,keep,cap,fixed)
    result['elapsed_ms']=1000*(result.pop('generation_ready_perf_counter')-start)
    result.update(structure=audit,source_visual_count=ctx['prep']['n_vis'],extraction_cost_included=True)
    return result


def run_structure_screens(engine,run_dir,manifest,models,store,progress=None):
    kinds=('atomic','random_atomic','field','paths','negative')
    for dataset,splits in manifest['datasets'].items():
        for item in splits['screen']:
            for kind in kinds:
                for seed in (11,23,37):
                    arm=f'structure_{kind}__seed_{seed}'
                    if store.has('screen',item['item_id'],arm):continue
                    result=infer_structure(engine,item,models[f'bag{seed}'],kind)
                    result.update(score=score(item,result['text']),dataset=dataset,parent_id=item['parent_id'])
                    store.put('screen',item['item_id'],arm,result)
                    if progress:progress(phase='structure_screen',item=item['item_id'],arm=arm)
        # Formal fresh end-to-end timing retains every extraction/knapsack cost.
        for item in splits['dev']:
            for kind in kinds:
                arm=f'structure_{kind}__seed_11'
                for cap in (1,16):
                    if all(store.has('structure_timing',item['item_id'],arm,cap,b) for b in range(3)):continue
                    for _ in range(2):infer_structure(engine,item,models['bag11'],kind,cap,True)
                    for block in range(3):
                        if store.has('structure_timing',item['item_id'],arm,cap,block):continue
                        result=infer_structure(engine,item,models['bag11'],kind,cap,True)
                        result.update(dataset=dataset,parent_id=item['parent_id'])
                        store.put('structure_timing',item['item_id'],arm,result,cap,block)
    side=build_side_manifest(run_dir)
    for dataset,items in side['datasets'].items():
        kind='paths' if dataset=='AI2D_TEST' else 'negative'
        for item in items:
            for seed in (11,23,37):
                for chosen in ('bag',kind):
                    arm=f'side_{chosen}__seed_{seed}'
                    if store.has('side',item['item_id'],arm):continue
                    if chosen=='bag':
                        ctx=prepare(engine,item);model=models[f'bag{seed}'];model.config['max_question_tokens']=4096
                        with torch.no_grad():keep=runtime.score_keep(runtime.scorer_output(model,ctx)['scores'])
                        result=runtime.generate(engine,ctx,keep,128)
                        result.pop('generation_ready_perf_counter',None)
                    else:result=infer_structure(engine,item,models[f'bag{seed}'],kind)
                    result.update(score=score(item,result['text']),dataset=dataset,parent_id=item['parent_id'])
                    store.put('side',item['item_id'],arm,result)
                    if progress:progress(phase='native_side',item=item['item_id'],arm=arm)
    summary=dict(status='screened',ideas=[21,22,23,24],train_n=72,side_counts={k:len(v) for k,v in side['datasets'].items()},
                 limitation='Heuristic OCR/connector structures; native side images were previously observed by the project.')
    atomic_json(Path(run_dir)/'structure_summary.json',summary);return summary


def evaluate_role_side(engine,run_dir,store=None,progress=None,*,side_manifest=None,k=256):
    """Diagnostic-only native AI2D evaluation of trained role and matched control.

    All available preregistered seeds are run; absent jobs stay pending. Native
    options enter the original broad prompt and the role encoder. Gold labels
    enter only the official scorer after generation. This historically exposed
    public side panel never selects a checkpoint or promotes a candidate.
    """
    from .features import inference_inputs
    from .student_training import forward_student,load_trained_student,VARIANT_IDEAS
    from scripts.paired_pruning.models import select_keep
    from scripts.student_broad.metrics import aggregate_metrics
    from .storage import Store
    run=Path(run_dir);ledger_path=run/'training/ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(jobs={})
    side=build_side_manifest(run) if side_manifest is None else side_manifest
    items=side.get('datasets',{}).get('AI2D_TEST',[])
    if not items:raise ValueError('Native role diagnostic requires an AI2D_TEST side panel')
    if any(len(item.get('options',{}))<2 for item in items):
        raise ValueError('Native role diagnostic requires actual public AI2D options')
    owns_store=store is None
    if owns_store:store=Store(run/'results.sqlite')
    summary=dict(status='running',scope='previously observed native AI2D diagnostic; no training, selection or promotion',
        native_options_preserved=True,selection_uses_side_results=False,jobs={},n_expected=len(items),seeds=[11,23,37])
    try:
        for variant in ('role_options','role_options_subset_control'):
            for seed in (11,23,37):
                key=f'{variant}__seed_{seed}';arm='side_'+key;job=ledger.get('jobs',{}).get(key)
                if not job or job.get('status')!='trained':
                    summary['jobs'][arm]=dict(status='pending_training',reason='Required matched synthetic-MCQ training job is unavailable')
                    continue
                if sha256(job['checkpoint'])!=job['checkpoint_sha256']:
                    raise ValueError('Native role diagnostic checkpoint changed')
                model,metadata=load_trained_student(job['checkpoint'],engine.model.device)
                model.eval().requires_grad_(False)
                learner=job['learner'];idea=VARIANT_IDEAS[learner]
                # An unordered bag never reads positional buffers; extending
                # its length guard changes no learned tensor or short input.
                if idea==0 and not model.config['ordered']:
                    model.config['max_question_tokens']=max(4096,model.config['max_question_tokens'])
                for item in items:
                    if store.has('side',item['item_id'],arm):continue
                    try:
                        runtime.sync();started=time.perf_counter()
                        public_input=broad.public_item(item)
                        ctx=broad.prepare(engine,public_input)
                        # features' public schema intentionally omits the
                        # broad text-only-control flag; every side item here
                        # has an image. Keep question/options/hint intact.
                        role_public={name:value for name,value in public_input.items() if name!='has_image'}
                        batch=inference_inputs(engine,role_public,ctx,'role_options' if idea==16 else 0)
                        with torch.no_grad():
                            output=forward_student(model,batch,idea,k)
                            keep=select_keep(output,k)[0]
                        result=runtime.generate(engine,ctx,keep,128,False)
                        result['elapsed_ms']=1000*(result.pop('generation_ready_perf_counter')-started)
                        if result['actual_visual_count']!=k or result['ds_lengths']!=[k]*3 or not result['audit']['positions_preserved']:
                            raise ValueError('Native role side budget/DeepStack/position audit failed')
                        result.update(score=score(item,result['text']),dataset='AI2D_TEST',parent_id=item['parent_id'],
                            native_options_count=len(public_input['options']),checkpoint_sha256=job['checkpoint_sha256'],
                            diagnostic_only=True,source_visual_count=ctx['prep']['n_vis'])
                    except Exception:
                        result=dict(text='',token_ids=[],score=0.,truncated=False,error=traceback.format_exc(),
                            dataset='AI2D_TEST',parent_id=item['parent_id'],diagnostic_only=True,
                            checkpoint_sha256=job['checkpoint_sha256'])
                    store.put('side',item['item_id'],arm,result)
                    if progress:progress(phase='role_native_side',job=key,item=item['item_id'],error='error' in result)
                records={row['item']:row for row in store.rows('side') if row['arm']==arm}
                metric=aggregate_metrics('AI2D_TEST',items,records)
                errors=sum(bool(row.get('error')) for row in records.values())
                summary['jobs'][arm]=dict(status='complete_with_errors' if errors else 'complete',
                    actual=len(records),expected=len(items),errors=errors,metric=metric,
                    checkpoint_sha256=job['checkpoint_sha256'],training_scope=metadata.get('subset_audit'))
                atomic_json(run/'role_side_summary.json',summary)
                del model
    finally:
        if owns_store:store.close()
    states=[row['status'] for row in summary['jobs'].values()]
    summary['status']=('complete' if all(state=='complete' for state in states) else
                       'complete_with_errors' if all(state in ('complete','complete_with_errors') for state in states) else 'partial')
    atomic_json(run/'role_side_summary.json',summary)
    return summary
