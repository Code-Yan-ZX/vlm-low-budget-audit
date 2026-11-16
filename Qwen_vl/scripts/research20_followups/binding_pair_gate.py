"""Three frozen real-pixel counterfactual pairs, 24 natural QA calls.

This is an opportunity diagnostic, not the proposed learned relation encoder.
Prepare never loads a model. Run is explicitly opt-in and requires source-bound
CPU gates. All examples descend from exposed screen parents, never confirmation.
"""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image

from scripts.paired_pruning.artifacts import atomic_json, sha256

ARMS = ('full1024', 'grid_mean256')
CAP = 128
SUFFIX = '\nPlease answer concisely with short words or phrases when possible.'
QWEN = Path(__file__).resolve().parents[2]
DEFAULT_RUN = QWEN/'outputs/research20/run_20261116'
DEFAULT_SPEC = DEFAULT_RUN/'audits/round3_training_space_v1/binding_pixel_pair_gate_spec.json'
DEFAULT_OUT = DEFAULT_RUN/'followups/binding_pair_gate_v1'


def now(): return datetime.now(timezone.utc).isoformat()


def digest_json(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def pixels_sha(x):
    return hashlib.sha256(str((x.shape, str(x.dtype))).encode()+x.tobytes()).hexdigest()


def boxes_valid(boxes, size):
    if len(boxes) != 2: raise ValueError('Exactly two rectangles required')
    w, h = size
    for b in boxes:
        if len(b) != 4 or any(type(v) is not int for v in b): raise ValueError('Integer xyxy required')
        x0,y0,x1,y1 = b
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h): raise ValueError('Rectangle outside image')
    a,b = boxes
    if (a[2]-a[0], a[3]-a[1]) != (b[2]-b[0], b[3]-b[1]): raise ValueError('No resizing: equal dimensions required')
    if max(a[0],b[0]) < min(a[2],b[2]) and max(a[1],b[1]) < min(a[3],b[3]):
        raise ValueError('Overlapping swap rectangles forbidden')


def swap_pixels(rgb, boxes):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8: raise ValueError('Decoded RGB uint8 required')
    boxes_valid(boxes, (rgb.shape[1],rgb.shape[0]))
    a,b = boxes
    out = rgb.copy()
    out[a[1]:a[3],a[0]:a[2]] = rgb[b[1]:b[3],b[0]:b[2]]
    out[b[1]:b[3],b[0]:b[2]] = rgb[a[1]:a[3],a[0]:a[2]]
    return out


def png_frozen(path, array):
    buffer = io.BytesIO(); Image.fromarray(array).save(buffer, format='PNG')
    encoded = buffer.getvalue(); path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != encoded: raise ValueError('Existing image differs: '+str(path))
    else:
        with path.open('xb') as f: f.write(encoded); f.flush(); os.fsync(f.fileno())


def exact_dates(text):
    """Fixed English-month/numeric date parser; no model or reference lookup."""
    text = text.lower(); found = []
    months = {name:i for i,name in enumerate(('january','february','march','april','may','june','july','august','september','october','november','december'),1)}
    def add(y,m,d):
        try:
            y=int(y); y = y+1900 if y < 100 else y
            found.append(date(y,int(m),int(d)).isoformat())
        except ValueError: found.append('INVALID_DATE')
    names = '|'.join(months)
    for m in re.finditer(r'\b('+names+r')\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{2,4})\b',text):
        add(m[3],months[m[1]],m[2])
    for m in re.finditer(r'(?<!\d)(\d{1,2})\s*[/\-]\s*(\d{1,2})\s*[/\-]\s*(\d{2,4})(?!\d)',text):
        add(m[3],m[1],m[2])
    for m in re.finditer(r'(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)',text):
        add(m[1],m[2],m[3])
    return sorted(set(found))


def score_prediction(text, metric, answers):
    if not isinstance(text,str): raise ValueError('Raw text required')
    if metric == 'date_set':
        expected = sorted(set(d for a in answers for d in exact_dates(a)))
        return float(bool(expected) and exact_dates(text) == expected)
    if metric == 'number':
        # Accept concise surrounding prose/percent but reject conflicting numbers.
        values = re.findall(r'(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\w.])',text.strip().rstrip('.'))
        target = float(answers[0].rstrip('%'))
        return float(len(values)==1 and abs(float(values[0])-target) < 1e-8)
    if metric == 'religion':
        values = {'hindus':'hindu','hindu':'hindu','hinduism':'hindu',
                  'muslim':'muslim','muslims':'muslim','islam':'muslim'}
        normalized = re.sub(r'[^a-z]','',text.lower())
        return float(values.get(normalized,'UNKNOWN') == values.get(answers[0].lower(),'INVALID'))
    raise ValueError('Unknown metric')


def mean_streams(streams):
    """Fixed 2x2 mean, top-left original receiver, shared across four streams."""
    import torch
    if len(streams) != 4 or any(x.ndim != 2 or x.shape != streams[0].shape for x in streams):
        raise ValueError('Exactly four equal [1024,D] native streams required')
    if streams[0].shape[0] != 1024: raise ValueError('Only native 32x32 supported')
    if not all(bool(torch.isfinite(x).all()) for x in streams): raise ValueError('Nonfinite stream')
    keep = (torch.arange(0,32,2,device=streams[0].device)[:,None]*32+
            torch.arange(0,32,2,device=streams[0].device)[None,:]).flatten()
    compressed = [x.float().reshape(16,2,16,2,-1).mean((1,3)).reshape(256,-1).to(x.dtype) for x in streams]
    return keep, compressed


def prepare_data(original, spec_path, out):
    original, spec_path, out = map(lambda p:Path(p).resolve(), (original,spec_path,out))
    spec = json.loads(spec_path.read_text()); source_manifest = json.loads((original/'manifest.json').read_text())
    if spec['planned_natural_calls'] != 24 or len(spec['pairs']) != 3: raise ValueError('Fixed three-pair design required')
    exposed = {x['item_id']:x for d in source_manifest['datasets'].values() for x in d.get('screen',[])}
    reserved = {x['parent_id'] for x in source_manifest['confirmation_identity_only']}
    items, edits = [], []
    for p in spec['pairs']:
        source = Path(p['source_path']); original_sha = sha256(source)
        old = exposed[p['parent_item_id']]
        if p['parent_id'] in reserved or old['parent_id'] != p['parent_id']: raise ValueError('Wrong/excluded parent')
        if original_sha != p['source_sha256'] or original_sha != old['image_sha256']: raise ValueError('Changed original')
        with Image.open(source) as im:
            mode = im.mode; rgb = np.array(im.convert('RGB')); size = im.size
        if list(size) != p['original_size']: raise ValueError('Image size changed')
        edited = swap_pixels(rgb,p['boxes_xyxy']); reverted=swap_pixels(edited,p['boxes_xyxy'])
        if not np.array_equal(reverted,rgb): raise AssertionError('Swap is not exactly involutive')
        mask = np.any(rgb != edited,axis=2); union=np.zeros(mask.shape,dtype=bool)
        for x0,y0,x1,y1 in p['boxes_xyxy']: union[y0:y1,x0:x1]=True
        if np.any(mask & ~union) or not mask.any(): raise AssertionError('Empty/out-of-scope pixel changes')
        derived = out/'data/images'/p['planned_derived_basename']
        mask_path = out/'data/masks'/f"{p['parent_item_id']}_changed_pixels.png"
        png_frozen(derived,edited); png_frozen(mask_path,mask.astype(np.uint8)*255)
        with Image.open(derived) as check:
            if not np.array_equal(np.array(check),edited): raise AssertionError('PNG roundtrip changed pixels')
        if sha256(source) != original_sha: raise AssertionError('Original file mutated')
        edits.append(dict(parent_item_id=p['parent_item_id'],parent_id=p['parent_id'],source_path=str(source),
            source_sha256_before=original_sha,source_sha256_after=sha256(source),source_mode=mode,
            decoded_rgb_sha256=pixels_sha(rgb),derived_path=str(derived),derived_sha256=sha256(derived),
            derived_rgb_sha256=pixels_sha(edited),boxes_xyxy=p['boxes_xyxy'],size=list(size),
            mask_path=str(mask_path),mask_sha256=sha256(mask_path),changed_pixels=int(mask.sum()),
            changed_rgb_bytes=int(np.count_nonzero(rgb != edited)),rectangle_union_pixels=int(union.sum()),
            inverse_exact=True,outside_union_exact=True,padding_added=False,resampling=False,
            edit_description=p['edit_description'],pixel_conversion='Source decoded with PIL.convert(RGB); exact pixel exchange, lossless PNG; no text redraw/resize'))
        for state,path in (('original',source),('swap',derived)):
            for kind in ('binding','perception'):
                question = p['binding_question'] if kind=='binding' else p['perception_control_question']
                if kind=='binding':
                    answers=[p['binding_answer_before' if state=='original' else 'binding_answer_after']]
                    metric='date_set' if old['dataset']=='DocVQA_TRAIN' else ('religion' if p['parent_item_id'].endswith('_2382') else 'number')
                else:
                    answers=p['perception_control_answers']
                    metric='date_set' if old['dataset']=='DocVQA_TRAIN' else 'number'
                items.append(dict(item_id=f"{p['parent_item_id']}__{state}__{kind}",parent_item_id=p['parent_item_id'],
                    parent_id=p['parent_id'],dataset=old['dataset'],image_path=str(path),image_sha256=sha256(path),
                    question=question,inference_question=question+SUFFIX if old['dataset']=='ChartQA_TEST' else question,
                    answers=answers,metric=metric,image_state=state,question_kind=kind,role='exposed_derivative_opportunity',
                    historical_qa_reused=False,confirmation=False))
    if len({x['parent_id'] for x in items}) != 3 or len(items) != 12: raise ValueError('Duplicate/missing pair')
    manifest=dict(schema='binding_pair_gate_v1',spec_path=str(spec_path),spec_sha256=sha256(spec_path),
        original_manifest_path=str(original/'manifest.json'),original_manifest_sha256=sha256(original/'manifest.json'),
        items=items,edits=edits,arms=list(ARMS),natural_cap=CAP,planned_calls=24,
        questions_frozen_before_new_model_calls=True,confirmation_used=False,
        mean_operator='Every consecutive 2x2 native 32x32 cell; all four stream arithmetic means in FP32 then cast; original top-left receiver; no learned parameters',
        limits=['Selected exposed failures, not prevalence or independent confirmation.',
          'Historical i02_spatial used nearest anchors, not this fixed 2x2 mean; all24 calls are new.',
          'Pixel swap changes contextual encoder features; no claim of equal feature means.',
          'Long-range legend/label/date role relation may cross many cells; this does not establish a 2x2 directed code opportunity.',
          'Date typography/background also move; controls reduce but do not eliminate editing confounds.',
          'Successful full counterpart gate is required for interpretable binding loss, never used to replace examples.'])
    atomic_json(out/'data/manifest.json',manifest,frozen=True)
    atomic_json(out/'data/cpu_image_audit.json',dict(state='complete',new_model_calls=0,edits=edits),frozen=True)
    return manifest


def expected_keys(manifest):
    return {f"{x['item_id']}__{arm}":(x,arm) for x in manifest['items'] for arm in ARMS}


def validate_row(row, item, arm, manifest_sha, freeze_sha):
    for key, expected in dict(item_id=item['item_id'],parent_id=item['parent_id'],arm=arm,
            image_sha256=item['image_sha256'],question=item['question'],inference_question=item['inference_question'],
            manifest_sha256=manifest_sha,freeze_sha256=freeze_sha,cap=CAP,fixed=False,state='complete').items():
        if row.get(key) != expected: raise ValueError('Row identity/state mismatch: '+key)
    prediction=row['prediction']; count=1024 if arm=='full1024' else 256
    if prediction['actual_visual_count'] != count or prediction['source_visual_count'] != 1024 or prediction['ds_lengths'] != [count]*3:
        raise ValueError('Native budget mismatch')
    if prediction.get('answer_in_selection') is not False or prediction.get('fresh_kv') is not True or prediction.get('fixed_generation_length') is not False:
        raise ValueError('Inference protocol mismatch')
    expected_keep=list(range(1024)) if arm=='full1024' else [r*32+c for r in range(0,32,2) for c in range(0,32,2)]
    if prediction.get('keep_idx') != expected_keep or prediction.get('native_positions') is not True:
        raise ValueError('Receiver/native position mismatch')
    if len(prediction['token_ids']) > CAP or bool(prediction['truncated']) != (len(prediction['token_ids'])>=CAP): raise ValueError('Generation length mismatch')
    if not all(type(t) is int and t>=0 for t in prediction['token_ids']): raise ValueError('Invalid token ids')
    if row['score'] != score_prediction(prediction['text'],item['metric'],item['answers']): raise ValueError('Score differs')
    if not math.isfinite(row['request_ms']) or row['request_ms'] <= 0: raise ValueError('Invalid elapsed time')
    if row.get('other_compute_before') or row.get('other_compute_after'): raise ValueError('Compute-contended attempt is not an accepted row')


def resource_summary(out):
    attempts=[]
    for path in sorted((Path(out)/'attempts').glob('*')):
        if not path.is_dir(): continue
        terminal=next((p for p in (path/'resource.json',path/'failure.json') if p.exists()),None)
        if terminal is None:
            attempts.append(dict(path=str(path),wall_seconds=None,state='interrupted_or_active_wall_unknown'))
        else:
            saved=json.loads(terminal.read_text())
            attempts.append(dict(path=str(terminal),sha256=sha256(terminal),wall_seconds=saved.get('wall_seconds'),state=saved['state']))
    return dict(attempts=attempts,all_observed_attempt_walls_known=all(x['wall_seconds'] is not None for x in attempts),
                complete_process_resource_accounting_available=bool(attempts) and all(x['wall_seconds'] is not None for x in attempts),
                unknown_wall_is_never_replaced_with_zero=True)


def report(out, manifest, freeze):
    expected=expected_keys(manifest); rows={}; ms=sha256(out/'data/manifest.json')
    paths=list((out/'predictions').glob('*.json'))
    for path in paths:
        if path.stem not in expected: raise ValueError('Unexpected output row '+path.stem)
        item,arm=expected[path.stem]; row=json.loads(path.read_text())
        validate_row(row,item,arm,ms,freeze['sha256']); rows[path.stem]=row
    panels=[]
    for parent in dict.fromkeys(x['parent_item_id'] for x in manifest['items']):
        subset=[x for x in manifest['items'] if x['parent_item_id']==parent]
        scores={arm:{f"{x['image_state']}_{x['question_kind']}":rows.get(f"{x['item_id']}__{arm}",{}).get('score') for x in subset} for arm in ARMS}
        full_ok=all(x==1 for x in scores['full1024'].values())
        mean_read_ok=all(scores['grid_mean256'][s+'_perception']==1 for s in ('original','swap'))
        mean_bind_failed=any(scores['grid_mean256'][s+'_binding']==0 for s in ('original','swap'))
        complete=all(x is not None for group in scores.values() for x in group.values())
        opportunity=('relation_question_loss_number_readable_label_OCR_unresolved' if subset[0]['dataset']=='ChartQA_TEST'
                     else 'relation_question_loss_both_dates_readable_role_OCR_unresolved')
        verdict='pending' if not complete else ('full_counterpart_gate_failed' if not full_ok else (
            opportunity if mean_read_ok and mean_bind_failed else (
            'perception_loss_competing_explanation' if not mean_read_ok else 'no_binding_loss_in_this_pair')))
        panels.append(dict(parent_item_id=parent,scores=scores,verdict=verdict,full_all_four_correct=full_ok if complete else None,
                           perception_fully_isolated=False,local_2x2_relation_opportunity_established=False,
                           no_automatic_training_or_qualification=True))
    result=dict(state='complete' if len(rows)==24 else 'partial',completed_calls=len(rows),planned_calls=24,
        missing=sorted(set(expected)-set(rows)),parents=panels,confirmation_used=False,
        method_implemented=False,training_calls=0,novelty_or_learning_success=False,
        cost_scope='Inclusive research request durations, no competitive/formal latency claim; no graphics-idleness claim',
        request_seconds=sum(r['request_ms'] for r in rows.values())/1000,
        resources=resource_summary(out),
        raw_predictions={k:dict(path=str(out/'predictions'/f'{k}.json'),sha256=sha256(out/'predictions'/f'{k}.json')) for k in rows})
    atomic_json(out/'report.json',result)
    return result


def cpu_gates(out):
    out=Path(out); own=Path(__file__).resolve(); test=own.with_name('test_binding_pair_gate.py')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    command=[sys.executable,'-m','unittest','scripts.research20_followups.test_binding_pair_gate','-v']
    before={str(p):sha256(p) for p in (own,test)}; start=time.perf_counter()
    r=subprocess.run(command,cwd=QWEN,env=env,capture_output=True,text=True)
    if before != {str(p):sha256(p) for p in (own,test)}: raise ValueError('Source changed during tests')
    value=dict(state='complete' if r.returncode==0 else 'failed',exit_code=r.returncode,gpu_visible_devices='',
        command=command,stdout=r.stdout,stderr=r.stderr,elapsed_seconds=time.perf_counter()-start,source_sha256=before)
    path=out/'cpu_gates'/f'{time.time_ns()}.json';atomic_json(path,value,frozen=True)
    print(json.dumps(dict(path=str(path),exit_code=r.returncode)))
    if r.returncode: raise RuntimeError('CPU gates failed, retained at '+str(path))
    return path


def qa_spent(out):
    """Known-cost orphan attempts are retained and never silently re-inferred."""
    spent=0.
    for p in (Path(out)/'events').glob('*.json'):
        e=json.loads(p.read_text())
        if e['state']!='complete' or not math.isfinite(e.get('elapsed_ms',float('nan'))):
            raise RuntimeError('Unresolved failed/interrupted event retained: '+str(p))
        if e['kind']=='qa':
            spent+=e['elapsed_ms']/1000
            if not (Path(out)/'predictions'/f"{e['name']}.json").exists():
                raise RuntimeError('Completed QA event lacks published row; preserve known cost, do not silently repeat inference: '+str(p))
    return spent


def execute(original,out,cpu_path):
    # Import/initialize the native runtime only in this explicit GPU command.
    import torch
    from scripts.paired_pruning import runtime as native
    from scripts.research20 import common
    from scripts.research20.audit_sources import dependency_paths,model_identity
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.context_substitution.run import other_compute_pids
    original,out,cpu_path=map(lambda p:Path(p).resolve(),(original,out,cpu_path))
    start=time.perf_counter(); torch.set_num_threads(2)
    manifest=json.loads((out/'data/manifest.json').read_text()); ms=sha256(out/'data/manifest.json')
    cpu=json.loads(cpu_path.read_text()); own=[Path(__file__).resolve(),Path(__file__).with_name('test_binding_pair_gate.py').resolve()]
    if cpu.get('exit_code') != 0 or cpu.get('gpu_visible_devices') != '': raise ValueError('Successful CPU-only gate required')
    if any(cpu.get('source_sha256',{}).get(str(p))!=sha256(p) for p in own): raise ValueError('CPU gate source changed')
    # Preparation is recomputed byte-for-byte before any inference, not relabelled.
    prepare_data(original,manifest['spec_path'],out)
    visual_path=out/'data/visual_review.json'
    visual=json.loads(visual_path.read_text())
    if visual.get('manifest_sha256')!=ms or visual.get('all_three_pairs_visually_checked') is not True:
        raise ValueError('Source-bound pre-QA visual box review required')
    if visual.get('new_model_calls_before_review')!=0: raise ValueError('Visual review was not pre-inference')
    frozen_model=model_identity()
    original_freeze=json.loads((original/'freeze_screen.json').read_text());verify_phase(original_freeze)
    if original_freeze.get('model_identity') != frozen_model: raise ValueError('Original model identity differs')
    protocol=dict(schema='binding_pair_gate_execution_v1',manifest_sha256=ms,model_identity=frozen_model,
        arms=list(ARMS),cap=CAP,fixed=False,planned_calls=24,training_calls=0,
        selection='Frozen real-pixel pairs, old exposed parents only; all24 retained, no replacement based on answers',
        mean_operator=manifest['mean_operator'],cost_scope='research only, graphics can contend; no formal latency',
        budget_seconds=120.,budget_scope='Cumulative all QA attempts including preparation, selector, generation and in-request metadata. Load/source verification/serialization separately recorded; one request may overrun then stop.',
        interpretation='Spec both-underlying-facts clause is not fully tested: Chart controls read one number, not both category labels; Doc reads both dates, not role text. Full four-question success is a prerequisite, never proof that label/role perception loss is absent. No automatic B qualification/training.',
        no_feature_cache=True,no_answer_or_label_enters_inference=True,cpu_gate_path=str(cpu_path),cpu_gate_sha256=sha256(cpu_path))
    atomic_json(out/'protocol.json',protocol,frozen=True)
    paths=set(dependency_paths()+own+[cpu_path,out/'protocol.json',out/'data/manifest.json',out/'data/cpu_image_audit.json',
        Path(manifest['spec_path']),original/'manifest.json',original/'freeze_screen.json',visual_path])
    for x in manifest['edits']: paths.update(Path(x[k]) for k in ('source_path','derived_path','mask_path'))
    initial=freeze_phase(out,'initial',sorted(paths),dict(model_identity=frozen_model));verify_phase(initial)
    def snapshot(frozen):
        for path,digest in frozen['files'].items():
            dest=out/'source_snapshot'/digest/Path(path).name
            if not dest.exists(): dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
            if sha256(dest)!=digest: raise ValueError('Snapshot differs')
    snapshot(initial)  # preserve the source even if model loading fails
    loaded_path=out/'freeze_loaded.json'
    def verify():
        verify_phase(initial)
        if loaded_path.exists(): verify_phase(json.loads(loaded_path.read_text()))
        if model_identity()!=frozen_model: raise ValueError('Model/runtime identity changed')
    # Unknown-duration interruption or failed calls require a new reviewed run.
    events=list((out/'events').glob('*.json'))
    spent=qa_spent(out)
    loaded=json.loads(loaded_path.read_text()) if loaded_path.exists() else None
    if list((out/'predictions').glob('*.json')) and loaded is None: raise ValueError('Predictions without loaded source freeze')
    if loaded is not None:
        verify()
        check=report(out,manifest,loaded)
        if check['state']=='complete':
            verify();atomic_json(out/'status.json',dict(state='complete',completed_calls=24,resumed_without_model=True));return check
    if other_compute_pids(): raise RuntimeError('Other GPU compute exists; root must reschedule, no process terminated')
    def event(kind,name,fn):
        p=out/'events'/f'{time.time_ns()}_{name}.json'; e=dict(kind=kind,name=name,state='running',utc=now())
        atomic_json(p,e);native.sync();t=time.perf_counter()
        try:
            value=fn();native.sync();e.update(state='complete',elapsed_ms=(time.perf_counter()-t)*1000)
            if kind=='qa': e['raw_result']=value  # preserve output even if row publication is interrupted
            atomic_json(p,e);return value,e
        except BaseException:
            try:
                native.sync();elapsed=(time.perf_counter()-t)*1000
            except BaseException: elapsed=None
            e.update(state='failed',elapsed_ms=elapsed,traceback=traceback.format_exc());atomic_json(p,e);raise
    attempt=out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True)
    atomic_json(attempt/'start.json',dict(state='running',utc=now(),pid=os.getpid(),prior_events=len(events)))
    try:
        verify(); engine,load_event=event('load','load_engine',native.load_engine)
        loaded=freeze_phase(out,'loaded',sorted(paths|set(dependency_paths())),dict(model_identity=frozen_model))
        snapshot(loaded)
        verify()
        for key,(item,arm) in expected_keys(manifest).items():
            target=out/'predictions'/f'{key}.json'
            if target.exists(): validate_row(json.loads(target.read_text()),item,arm,ms,loaded['sha256']);continue
            if spent>=protocol['budget_seconds']:
                atomic_json(out/'status.json',dict(state='partial_budget',qa_seconds=spent,completed_calls=len(list((out/'predictions').glob('*.json')))));break
            verify();before=other_compute_pids()
            if before: raise RuntimeError('Other CUDA compute detected before request')
            def infer():
                ctx=common.prepare(engine,common.public_item(item),1024)
                # Actual processor geometry, not image aspect ratio, must be 32x32.
                if len(ctx['V'])!=1024 or ctx['prep']['gthw'].tolist()!=[[1,64,64]]: raise ValueError('Unexpected native 32x32 merged grid')
                native.sync();t=time.perf_counter()
                if arm=='full1024': p=common.packet(ctx)
                else:
                    keep,streams=mean_streams([ctx['V'],*ctx['DS']])
                    p=common.packet(ctx,keep,V=streams[0],DS=streams[1:],metadata={'operator':'fixed_2x2_mean','receiver':'top_left','learned':False})
                native.sync();selector_ms=(time.perf_counter()-t)*1000
                prediction=common.generate_packet(engine,ctx,p,cap=CAP,fixed=False)
                return dict(prediction=prediction,stages_ms=dict(ctx['stages_ms'],selector=selector_ms,**prediction['stages_ms']),
                    public_input=common.public_item(item),rendered_prompt=ctx['message'][-1]['value'],native_grid=ctx['prep']['gthw'].tolist())
            value,ev=event('qa',key,infer);spent+=ev['elapsed_ms']/1000
            after=other_compute_pids()
            row=dict(state='complete',item_id=item['item_id'],parent_id=item['parent_id'],parent_item_id=item['parent_item_id'],arm=arm,
                image_sha256=item['image_sha256'],question=item['question'],inference_question=item['inference_question'],
                manifest_sha256=ms,freeze_sha256=loaded['sha256'],cap=CAP,fixed=False,request_ms=ev['elapsed_ms'],
                other_compute_before=before,other_compute_after=after,score=score_prediction(value['prediction']['text'],item['metric'],item['answers']),**value)
            # Preserve even a contaminated/invalid prediction before raising.
            atomic_json(target,row,frozen=True);validate_row(row,item,arm,ms,loaded['sha256']);verify()
            atomic_json(out/'status.json',dict(state='running',completed_calls=len(list((out/'predictions').glob('*.json'))),qa_seconds=spent))
        verify();result=report(out,manifest,loaded)
        atomic_json(out/'status.json',dict(state=result['state'],completed_calls=result['completed_calls'],qa_seconds=spent,
            budget_seconds=protocol['budget_seconds'],one_request_overrun=spent>protocol['budget_seconds']))
        atomic_json(attempt/'resource.json',dict(state=result['state'],wall_seconds=time.perf_counter()-start,qa_seconds_cumulative=spent,
            load_ms=load_event['elapsed_ms'],new_QA_calls=len([e for e in (out/'events').glob('*.json') if e not in events])-1,
            process_wall_includes_load_source_audits_snapshots_metrics_serialization=True,graphics_idleness_verified=False))
        return report(out,manifest,loaded)
    except BaseException:
        atomic_json(attempt/'failure.json',dict(state='failed',wall_seconds=time.perf_counter()-start,traceback=traceback.format_exc()))
        atomic_json(out/'status.json',dict(state='failed_preserved',failure_path=str(attempt/'failure.json'),
            preserved_prediction_files=len(list((out/'predictions').glob('*.json'))),qa_seconds_known_before_failure=spent))
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('prepare','cpu-gates','run','report'))
    p.add_argument('--original-run',type=Path,default=DEFAULT_RUN);p.add_argument('--spec',type=Path,default=DEFAULT_SPEC)
    p.add_argument('--output',type=Path,default=DEFAULT_OUT);p.add_argument('--cpu-gate',type=Path);p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if args.command=='prepare':
        m=prepare_data(args.original_run,args.spec,args.output);print(json.dumps(dict(prepared_items=len(m['items']),new_model_calls=0)))
    elif args.command=='cpu-gates': cpu_gates(args.output)
    elif args.command=='report':
        from scripts.idea_sweep.storage import verify_phase
        from scripts.research20.audit_sources import model_identity
        initial=json.loads((args.output/'freeze_initial.json').read_text())
        loaded=json.loads((args.output/'freeze_loaded.json').read_text())
        verify_phase(initial);verify_phase(loaded)
        if model_identity()!=loaded['model_identity']: raise ValueError('Model identity changed before reporting')
        print(json.dumps(report(args.output,json.loads((args.output/'data/manifest.json').read_text()),loaded)))
    else:
        if not args.execute or args.cpu_gate is None: raise ValueError('Run requires --execute and --cpu-gate')
        print(json.dumps(execute(args.original_run,args.output,args.cpu_gate)))


if __name__=='__main__': main()
