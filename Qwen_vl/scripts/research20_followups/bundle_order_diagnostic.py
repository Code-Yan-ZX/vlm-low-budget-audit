"""27 fresh cyclic-order QA calls; explanatory diagnostic, not a new method.

Original first-three bundle parents, no quality filtering. Every arm uses fresh
current-prompt text KV and logits. Frozen selection means per-layer/KV-head
visual indices only. The original decoder module is never edited on disk.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
import traceback

import torch
from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.research20 import common, data, decoder, execution

QWEN = Path(__file__).resolve().parents[2]
RUN = QWEN/'outputs/research20/run_20261116'
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
ARMS = ('full', 'reselect_attention_kv', 'frozen_original_indices')
HEADER = 'Answer every numbered question using this image. Write one short answer per line, prefixed by its number.\n'
CAP = 256


def now(): return datetime.now(timezone.utc).isoformat()
def digest(value): return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
def tensor_sha(value): return hashlib.sha256(value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def permute_item(source, order):
    if tuple(order) not in ORDERS or len(source['bundle_questions']) != 3 or len(source['bundle_answers']) != 3:
        raise ValueError('Exactly three original questions and a declared cyclic order required')
    original = HEADER+'\n'.join(f'{i+1}. {q}' for i,q in enumerate(source['bundle_questions']))
    if source['question'] != original or source.get('inference_question', original) != original:
        raise ValueError('Original bundle rendering has changed')
    item = dict(source)
    item['bundle_questions'] = [source['bundle_questions'][i] for i in order]
    item['bundle_answers'] = [source['bundle_answers'][i] for i in order]
    item['question'] = HEADER+'\n'.join(f'{i+1}. {q}' for i,q in enumerate(item['bundle_questions']))
    item.pop('inference_question', None)
    item['original_item_id'] = source['item_id']
    item['item_id'] = source['item_id']+'__order'+''.join(map(str,order))
    item['order'] = list(order)
    item['slot_map'] = [dict(slot=i+1, original_question_index=j,
        question_sha256=hashlib.sha256(source['bundle_questions'][j].encode()).hexdigest()) for i,j in enumerate(order)]
    return item


def configuration(original):
    m=json.loads((Path(original)/'manifest.json').read_text())
    parents=m['bundles'][:3]
    if [i['parent_id'] for i in parents] != ['jyxf0227','rtdv0228','zhhd0227']:
        raise ValueError('Predeclared first-three roster changed')
    reserved={i['parent_id'] for i in m['confirmation_identity_only']}
    if reserved & {i['parent_id'] for i in parents}: raise ValueError('Reserved parent forbidden')
    return dict(schema=1,original_run=str(Path(original).resolve()),
        items=[permute_item(p,o) for p in parents for o in ORDERS], arms=list(ARMS),
        k=256,n=1024,cap=CAP,planned_qa_calls=27,planned_shared_preparations=9,
        cumulative_post_load_wall_budget_seconds=300,confirmation_used=False,training_updates=0,
        import_old_predictions=False,old_rows='Read-only six original full/reselect references; never counted as new QA',
        selection_source='Current-run original-order reselect generation; exact per-layer/per-KV-head indices',
        first_token_caveat='Both compressed arms retain dense-prefill logits and all dense-prefill text KV. The first emitted token alone is dense; original bundle first tokens were token16 (number 1), not a full factual answer. This fact cannot explain the whole first-slot advantage by itself. Fixed indices still permit changed current queries and generated prefixes, so selection/state are not fully separable.',
        interpretation='Question/order/selection diagnostic only. All parents previously exposed. No independent method qualification or formal deployment timing.',
        costs='One shared full encoder per order; every QA has fresh current-prompt native prefill/decode. Frozen-index bank creation is the charged original-order reselect call, not free. Probe/audit overhead and all failures charged as research work. The 300-second soft budget accumulates complete post-load attempt wall, including source verification, IO and scoring; model loading separately reported.',
        orphan_policy='A returned natural-generation result is written durably before verification/scoring. Any native event without its committed row refuses automatic resume; raw output survives for explicit CPU recovery, never silent repeated QA.')


def expected(config):
    return {i['item_id']+'__'+a:(i,a) for i in config['items'] for a in ARMS}


def validate_indices(indices,layers,heads,n,k):
    if len(indices)!=layers: raise ValueError('Selection layer count differs')
    for layer in indices:
        if len(layer)!=heads: raise ValueError('Selection KV-head count differs')
        for row in layer:
            if len(row)!=k or any(type(x) is not int for x in row) or row!=sorted(set(row)):
                raise ValueError('Selection must be exactly K unique sorted integer source rows')
            if not row or row[0]<0 or row[-1]>=n: raise ValueError('Visual source index out of range')


def compact_fixed(state,prep,indices):
    """Gather only current state, preserving all current text keys/values.

    No stored key, value, logit, position or prior generated token is accepted.
    Original post-RoPE keys are gathered without rotation. Physical cache origin
    changes; absolute decode positions are invariant.
    """
    start,end=int(prep['img_start']),int(prep['img_end'])
    layers=state.cache.layers; h=layers[0].keys.shape[1]; n=end-start
    k=len(indices[0][0]);validate_indices(indices,len(layers),h,n,k)
    length=state.lk; origin=state.lk+state.rope_delta
    if any(x.keys.shape[-2]!=length or x.values.shape!=x.keys.shape for x in layers):
        raise ValueError('Current dense cache length/shape differs')
    dense_bytes=decoder._cache_bytes(state.cache); checks=[]
    for layer,selection in zip(layers,indices):
        oldk,oldv=layer.keys,layer.values
        vis=torch.tensor(selection,device=oldk.device,dtype=torch.long)+start
        pre=torch.arange(start,device=oldk.device).expand(h,-1)
        post=torch.arange(end,length,device=oldk.device).expand(h,-1)
        seq=torch.cat([pre,vis,post],-1)
        newk,newv=decoder._gather(oldk,seq).contiguous(),decoder._gather(oldv,seq).contiguous()
        exact=all(torch.equal(a,b) for a,b in (
            (newk[:,:,:start],oldk[:,:,:start]),(newv[:,:,:start],oldv[:,:,:start]),
            (newk[:,:,start+k:],oldk[:,:,end:]),(newv[:,:,start+k:],oldv[:,:,end:])))
        if not exact: raise AssertionError('Current-prompt text KV changed')
        checks.append(exact); layer.keys,layer.values=newk,newv
    state.lk=length-n+k;state.rope_delta=state.prefill_max_pos+1-state.lk
    if state.lk+state.rope_delta!=origin: raise AssertionError('Absolute decode origin changed')
    return {},dict(dense_cache_bytes=dense_bytes,compact_cache_bytes=decoder._cache_bytes(state.cache),
        visual_kv_per_layer=k,per_layer_head_indices=indices,first_token_from_dense_prefill=True,
        current_text_kv_bitwise_preserved_per_layer=checks,current_logits_untouched=True,
        source='Current-prompt fresh dense cache; indices alone imported from original order',
        prefill_length=length,compact_prefill_length=state.lk,absolute_decode_origin=origin)


@contextmanager
def observe_compaction(engine,ctx,fixed_indices=None):
    """Temporary single-thread wrapper. Frozen function restored even on failure."""
    previous=decoder.compact_cache; observations={}
    def wrapped(eng,state,probes,prep,key,k,variant='method',seed=11):
        if observations or eng is not engine or key!='attention_kv' or variant!='method':
            raise ValueError('Unexpected compaction invocation')
        ids=prep['ids'][0]; pos=state.positions_prefill
        if pos is None or tuple(pos.shape)!=(3,1,len(ids)) or state.ds_lengths!=[len(ctx['V'])]*3:
            raise ValueError('Native positions/deepstack mismatch')
        probes_audit=[]
        for layer,(q,rows) in sorted(probes.items()):
            token_ids=ids[rows].cpu().tolist()
            probes_audit.append(dict(layer=layer,rows=rows.cpu().tolist(),token_ids=token_ids,
                decoded=engine.tok.decode(token_ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                q_shape=list(q.shape),source_position_ids=pos[:,:,rows].cpu().tolist()))
        before=tensor_sha(state.logits)
        observations.update(full_prompt_token_ids=ids.cpu().tolist(),
            full_source_position_ids=pos.cpu().tolist(),positions_sha256=tensor_sha(pos),
            image_start=int(prep['img_start']),image_end=int(prep['img_end']),
            ds_lengths=list(state.ds_lengths),prefill_max_pos=state.prefill_max_pos,
            prefill_logits_sha256=before,probes=probes_audit)
        result=(previous(eng,state,probes,prep,key,k,variant,seed) if fixed_indices is None
                else compact_fixed(state,prep,fixed_indices))
        if tensor_sha(state.logits)!=before: raise AssertionError('Compaction altered dense first-token logits')
        observations.update(compact_prefill_length=state.lk,rope_delta=state.rope_delta,
                            absolute_decode_origin=state.lk+state.rope_delta)
        return result
    decoder.compact_cache=wrapped
    try:yield observations
    finally:decoder.compact_cache=previous


@torch.inference_mode()
def infer(engine,ctx,arm,indices=None,cap=CAP):
    if set(ctx['public'])!=common.PUBLIC: raise ValueError('Only public inference fields allowed')
    if arm=='full':
        result=execution.run(engine,ctx['public'],dict(name='full',kind='native',idea=0,side=1024,baseline='full'),cap,False,context=ctx)
        pos=engine.positions_full(ctx['prep'])[0]
        observation=dict(full_prompt_token_ids=ctx['prep']['ids'][0].cpu().tolist(),
            full_source_position_ids=pos.cpu().tolist(),positions_sha256=tensor_sha(pos),
            image_start=int(ctx['prep']['img_start']),image_end=int(ctx['prep']['img_end']),
            ds_lengths=[len(x) for x in ctx['DS']],first_token_from_dense_prefill=True,probes=[])
    else:
        if arm not in ARMS or (arm=='frozen_original_indices')!=(indices is not None):
            raise ValueError('Frozen arm alone requires an indices bank')
        with observe_compaction(engine,ctx,indices) as observation:
            result=execution.run(engine,ctx['public'],dict(name='attention_kv',kind='decoder',idea=0,
                key='attention_kv',variant='method',k=256),cap,False,context=ctx)
        if not observation:raise AssertionError('Compaction was not observed')
    return result,observation


def validate_row(row,item,arm,freeze_sha):
    for key,value in dict(state='complete',item_id=item['item_id'],parent_id=item['parent_id'],
        image_sha256=item['image_sha256'],arm=arm,order=item['order'],cap=CAP,
        source_freeze_sha256=freeze_sha,slot_map=item['slot_map'],question=item['question']).items():
        if row.get(key)!=value: raise ValueError('Row identity differs: '+key)
    p=row['prediction']; k=1024 if arm=='full' else 256
    if p['actual_visual_count']!=k or p['source_visual_count']!=1024 or p['ds_lengths']!=[1024]*3:
        raise ValueError('Native input/KV budget differs')
    if p['answer_in_selection'] is not False or p['fixed_generation_length'] is not False:
        raise ValueError('Inference protocol differs')
    if len(p['token_ids'])>CAP or p['truncated']!=(len(p['token_ids'])>=CAP):raise ValueError('Cap/truncation differs')
    if any(type(x) is not int or x<0 for x in p['token_ids']):raise ValueError('Invalid tokens')
    if arm!='full':validate_indices(p['audit']['per_layer_head_indices'],36,8,1024,256)
    score,details=data.score(item,p['text'])
    if row['score']!=score or row['score_details']!=details: raise ValueError('Official bundle score differs')
    if row['contaminated'] or not math.isfinite(row['research_call_ms']) or row['research_call_ms']<=0:
        raise ValueError('Invalid accepted operation cost/contamination')
    if row['prediction_sha256']!=digest(p):raise ValueError('Prediction payload changed')
    if row.get('preparation_path') and sha256(row['preparation_path'])!=row['preparation_sha256']:
        raise ValueError('Shared preparation payload changed')
    raw=json.loads(Path(row['raw_native_result_path']).read_text())
    if sha256(row['raw_native_result_path'])!=row['raw_native_result_sha256']:
        raise ValueError('Native raw payload changed')
    if raw['prediction']!=p or raw['current_prompt_audit']!=row['current_prompt_audit']:
        raise ValueError('Committed payload differs from returned raw generation')
    if any(raw['identity'].get(k)!=row.get(k) for k in ('item_id','parent_id','arm','order','image_sha256','cap','source_freeze_sha256','loaded_freeze_sha256')):
        raise ValueError('Native returned payload identity differs')


def load_rows(out,config,freeze):
    want=expected(config);result={}
    for path in (Path(out)/'predictions').glob('*.json'):
        if path.stem not in want:raise ValueError('Unexpected committed prediction')
        row=json.loads(path.read_text());item,arm=want[path.stem]
        validate_row(row,item,arm,freeze['sha256']);result[path.stem]=row
    for key,row in result.items():
        if row['arm']!='frozen_original_indices':continue
        source_key=row['selection_source']['row_key']
        if source_key not in result:raise ValueError('Missing original-order selection source row')
        source=result[source_key]
        required=want[key][0]['original_item_id']+'__order012__reselect_attention_kv'
        if source_key!=required or source['parent_id']!=row['parent_id']:raise ValueError('Wrong original selection parent')
        indices=source['prediction']['audit']['per_layer_head_indices']
        if row['prediction']['audit']['per_layer_head_indices']!=indices or row['selection_source']['indices_sha256']!=digest(indices):
            raise ValueError('Frozen indices differ from declared source')
        if sha256(Path(out)/'predictions'/(source_key+'.json'))!=row['selection_source']['row_sha256']:
            raise ValueError('Original selection source payload changed')
        if row['order']==[0,1,2] and (row['prediction']['token_ids']!=source['prediction']['token_ids'] or
            row['prediction']['text']!=source['prediction']['text'] or not all(row['original_order_null'].values())):
            raise ValueError('Original-order null changed')
    return result


def original_refs(original,out,config):
    db=sqlite3.connect((Path(original)/'results.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    refs={}
    try:
        for item in config['items'][::3]:
            for arm in ('full','attention_kv'):
                raw=db.execute('SELECT payload FROM calls WHERE phase=? AND item=? AND arm=? AND cap=256 AND block=0',
                    ('bundle',item['original_item_id'],arm)).fetchall()
                if len(raw)!=1:raise ValueError('Missing unique original reference')
                value=json.loads(raw[0][0])
                if value.get('status')!='complete' or value.get('fixed_generation_length'):raise ValueError('Invalid original reference')
                refs[item['original_item_id']+'__'+arm]=dict(raw_payload_sha256=hashlib.sha256(raw[0][0].encode()).hexdigest(),
                    text=value['text'],token_ids=value['token_ids'],score=value['score'],
                    public_prompt_sha256=value['public_prompt_sha256'],
                    indices=value.get('audit',{}).get('per_layer_head_indices'),
                    identity_scope='Read-only historical comparison; never imported as a new diagnostic row')
    finally:db.close()
    atomic_json(Path(out)/'historical_references.json',refs,frozen=True)
    return refs


def freeze(original,out,cpu_report):
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import model_identity,dependency_paths
    done=json.loads((original/'coordination/supervisor_status.json').read_text())
    if done.get('state')!='all_planned_queues_complete_requires_analysis':raise RuntimeError('Original queues incomplete')
    old=json.loads((original/'freeze_screen.json').read_text());verify_phase(old)
    identity=model_identity()
    if identity!=old['model_identity']:raise ValueError('Original/current model identity differs')
    report=json.loads(cpu_report.read_text())
    if report.get('returncode')!=0 or report.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Source-bound CPU gate pass required')
    sources=[Path(__file__),Path(__file__).with_name('test_bundle_order_diagnostic.py')]
    if any(report['source_sha256'].get(str(p.resolve()))!=sha256(p) for p in sources):raise ValueError('CPU gate source changed')
    target=out/'freeze_bundle_order.json'
    if target.exists():
        value=json.loads(target.read_text());verify_phase(value)
        if value['model_identity']!=identity:raise ValueError('Model changed on resume')
        return json.loads((out/'protocol.json').read_text()),value
    config=configuration(original);atomic_json(out/'protocol.json',config,frozen=True)
    original_refs(original,out,config)
    paths=set(dependency_paths())|set((QWEN/'scripts/research20').rglob('*.py'))|set(sources)|{
        cpu_report,out/'protocol.json',out/'historical_references.json',original/'manifest.json',original/'freeze_screen.json',
        original/'audits/round3_next_questions_v1/protocol.json',original/'audits/round3_next_questions_v1/review.md',
        original/'audits/round3_next_questions_v1/pre_execution_scope_overlay.json',
        original/'audits/round3_next_questions_v1/pre_execution_scope_overlay.md'}
    value=freeze_phase(out,'bundle_order',paths,dict(model_identity=identity,created_utc=now(),
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=QWEN,text=True).strip(),
        binary_boundary='Python closure/model metadata SHA; native library versions and weight-stat identity, not hashed weight bytes'))
    snapshot(out/'source_snapshot',value);return config,value


def snapshot(directory,freeze):
    for path,d in freeze['files'].items():
        dest=Path(directory)/path.lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():shutil.copy2(path,dest)
        if sha256(dest)!=d:raise ValueError('Source snapshot changed')


def loaded_freeze(out,initial):
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import dependency_paths,model_identity
    verify_phase(initial)
    if model_identity()!=initial['model_identity']:raise ValueError('Loaded model identity differs')
    target=out/'freeze_bundle_order_loaded.json'
    if target.exists():value=json.loads(target.read_text())
    else:
        if list((out/'predictions').glob('*.json')):raise RuntimeError('Missing loaded freeze after committed QA')
        value=freeze_phase(out,'bundle_order_loaded',set(map(Path,initial['files']))|set(dependency_paths())|{out/'freeze_bundle_order.json'},
            dict(initial_freeze_sha256=initial['sha256'],model_identity=initial['model_identity'],created_utc=now()))
    snapshot(out/'loaded_source_snapshot',value);verify_sources(initial,value);return value


def verify_sources(initial,loaded):
    from scripts.idea_sweep.storage import verify_phase
    from scripts.research20.audit_sources import dependency_paths
    verify_phase(initial);verify_phase(loaded)
    if loaded['initial_freeze_sha256']!=initial['sha256'] or loaded['model_identity']!=initial['model_identity']:
        raise ValueError('Loaded source contract differs')
    missing=set(map(str,dependency_paths()))-set(loaded['files'])
    if missing:raise RuntimeError('Unfrozen loaded dependencies: '+str(sorted(missing)))


def resource_summary(out):
    attempts=[];events=[]
    for p in sorted((Path(out)/'attempts').glob('*/activity.json')):
        row=json.loads(p.read_text());attempts.append(dict(path=str(p),sha256=sha256(p),**row))
    for p in sorted((Path(out)/'attempts').glob('*/events/*.json')):
        row=json.loads(p.read_text());events.append(dict(path=str(p),sha256=sha256(p),**row))
    return dict(attempts=attempts,events=events,
        known_process_seconds=sum(r.get('wall_seconds') or 0 for r in attempts),
        unknown_process_count=sum(r.get('wall_seconds') is None for r in attempts),
        known_post_load_wall_seconds=sum(r.get('post_load_wall_seconds') or 0 for r in attempts),
        unknown_post_load_count=sum(r.get('post_load_wall_seconds') is None for r in attempts),
        known_operation_seconds=sum(r.get('elapsed_ms',0)/1000 for r in events),
        unknown_operation_count=sum('elapsed_ms' not in r for r in events),
        attempted_natural_generation_events=sum(e.get('category')=='natural_generation' for e in events),
        returned_natural_generation_outputs=sum(e.get('native_result_received',False) for e in events),
        scope='Model loading/process/event times nested; never sum those levels. Failed measured work retained. Unknown interrupted costs are not zero.',
        fresh_deployment_timing_calls=0)


def budget_used(out):
    r=resource_summary(out)
    if r['unknown_process_count'] or r['unknown_post_load_count'] or r['unknown_operation_count']:
        raise RuntimeError('Unknown interrupted cost; manual audit required before resume')
    require_no_orphan_generation(out,r)
    return r['known_post_load_wall_seconds']


def require_no_orphan_generation(out,summary=None):
    """Fail closed rather than invisibly duplicate a successfully returned QA."""
    summary=resource_summary(out) if summary is None else summary
    for event in summary['events']:
        if event.get('category')!='natural_generation':continue
        identity=event.get('identity',{});key=identity.get('row_key')
        target=Path(out)/'predictions'/(str(key)+'.json')
        if not key or not target.is_file():
            raise RuntimeError('Uncommitted native generation event requires explicit CPU recovery; no automatic repeated QA')
        if event.get('native_result_received') is not True or not event.get('raw_result_path'):
            raise RuntimeError('Committed QA lacks durable returned native payload')
        if sha256(event['raw_result_path'])!=event['raw_result_sha256']:
            raise ValueError('Durable raw native output changed')
        row=json.loads(target.read_text())
        if row.get('raw_native_result_sha256')!=event['raw_result_sha256']:
            raise ValueError('Committed row does not bind its native raw output')


class Events:
    def __init__(self,path,device,deadline,verify):self.path,self.device,self.deadline,self.verify=Path(path),device,deadline,verify
    def call(self,name,function,category,identity=None):
        if category=='natural_generation' and not identity:raise ValueError('Native event identity required')
        self.verify()
        if time.perf_counter()>=self.deadline:raise TimeoutError('Cumulative operation budget exhausted before next call')
        path=self.path/(str(time.time_ns())+'_'+name+'.json');path.parent.mkdir(parents=True,exist_ok=True)
        r=dict(name=name,category=category,state='running',started_utc=now(),identity=identity);atomic_json(path,r)
        decoder._sync(self.device);start=time.perf_counter()
        try:
            value=function();decoder._sync(self.device)
            if category=='natural_generation':
                prediction,observation=value
                raw_path=self.path.parent/'raw_native_results'/path.name
                atomic_json(raw_path,dict(state='returned',identity=identity,prediction=prediction,
                    current_prompt_audit=observation,returned_utc=now()),frozen=True)
                r.update(native_result_received=True,raw_result_path=str(raw_path.resolve()),raw_result_sha256=sha256(raw_path))
            r.update(state='complete',elapsed_ms=(time.perf_counter()-start)*1000);atomic_json(path,r)
            self.verify();return value,r
        except Exception:
            decoder._sync(self.device);r.update(state='failed',elapsed_ms=(time.perf_counter()-start)*1000,traceback=traceback.format_exc())
            atomic_json(path,r);raise


def run_queue(engine,config,out,initial,loaded,events):
    from scripts.context_substitution.run import other_compute_pids
    rows=load_rows(out,config,initial)
    if any(r['loaded_freeze_sha256']!=loaded['sha256'] for r in rows.values()):raise ValueError('Row loaded dependency contract differs')
    for item in config['items']:
        if all(item['item_id']+'__'+a in rows for a in ARMS):continue
        if other_compute_pids():raise RuntimeError('Other GPU compute active; no work launched')
        ctx,event=events.call(item['item_id']+'_prepare',lambda:common.prepare(engine,common.public_item(item),1024),'shared_preparation')
        if len(ctx['V'])!=1024 or len(ctx['DS'])!=3 or any(x.shape!=ctx['V'].shape for x in ctx['DS']):raise ValueError('Four native full streams required')
        streams=[tensor_sha(x) for x in [ctx['V'],*ctx['DS']]]
        if item['order']!=[0,1,2]:
            native_original=rows[item['original_item_id']+'__order012__full']
            if native_original['stream_sha256']!=streams:raise AssertionError('Question order changed source V/DS payload')
        prep=dict(item_id=item['item_id'],event=event,stages_ms=ctx['stages_ms'],stream_sha256=streams,
            source_grid=ctx['prep']['gthw'].cpu().tolist(),full_public_message=ctx['message'])
        prep_path=out/'preparations'/(str(time.time_ns())+'.json');atomic_json(prep_path,prep)
        original_id=item['original_item_id']+'__order012__reselect_attention_kv'
        for arm in ARMS:
            key=item['item_id']+'__'+arm
            if key in rows:continue
            indices=None;selection_source=None
            if arm=='frozen_original_indices':
                source=rows[original_id];indices=source['prediction']['audit']['per_layer_head_indices']
                selection_source=dict(row_key=original_id,row_sha256=sha256(out/'predictions'/(original_id+'.json')),
                    indices_sha256=digest(indices),per_layer=True,per_kv_head=True)
            if other_compute_pids():raise RuntimeError('Other GPU compute active before call')
            identity=dict(row_key=key,item_id=item['item_id'],parent_id=item['parent_id'],arm=arm,
                order=item['order'],image_sha256=item['image_sha256'],cap=CAP,
                source_freeze_sha256=initial['sha256'],loaded_freeze_sha256=loaded['sha256'])
            (prediction,obs),ev=events.call(key,lambda:infer(engine,ctx,arm,indices,CAP),'natural_generation',identity)
            if arm=='frozen_original_indices':
                source_obs=rows[original_id]['current_prompt_audit']
                start,end=obs['image_start'],obs['image_end']
                source_start,source_end=source_obs['image_start'],source_obs['image_end']
                current_visual=[axis[0][start:end] for axis in obs['full_source_position_ids']]
                source_visual=[axis[0][source_start:source_end] for axis in source_obs['full_source_position_ids']]
                if current_visual!=source_visual:raise AssertionError('Frozen source visual mRoPE coordinates changed')
            competing=other_compute_pids();score,details=data.score(item,prediction['text'])
            parsed={}
            for line in prediction['text'].splitlines():
                match=re.match(r'^\s*(\d+)[.)\]:-]\s*(.*?)\s*$',line)
                if match:parsed[int(match[1])]=match[2]
            mapped=[dict(s,question=item['bundle_questions'][slot],answers=item['bundle_answers'][slot],
                parsed_answer=parsed.get(slot+1,''),score=details['parts'][slot]) for slot,s in enumerate(item['slot_map'])]
            row=dict(state='complete',item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
                arm=arm,order=item['order'],slot_map=item['slot_map'],question=item['question'],cap=CAP,
                prediction=prediction,prediction_sha256=digest(prediction),score=score,score_details=details,mapped_slots=mapped,
                current_prompt_audit=obs,selection_source=selection_source,preparation_path=str(prep_path),preparation_sha256=sha256(prep_path),
                visual_source_coordinates_equal_to_original=True if arm=='frozen_original_indices' else None,
                stream_sha256=streams,source_freeze_sha256=initial['sha256'],loaded_freeze_sha256=loaded['sha256'],
                git_commit=initial['git_commit'],research_call_ms=ev['elapsed_ms'],event=ev,
                raw_native_result_path=ev['raw_result_path'],raw_native_result_sha256=ev['raw_result_sha256'],
                contaminated=bool(competing),other_compute_after=competing,completed_utc=now(),
                new_native_qa_calls=1,confirmation_used=False,diagnostic_only=True)
            if item['order']==[0,1,2] and arm=='frozen_original_indices':
                reference=rows[original_id]['prediction']
                row['original_order_null']=dict(token_ids_equal=prediction['token_ids']==reference['token_ids'],
                    text_equal=prediction['text']==reference['text'],indices_equal=prediction['audit']['per_layer_head_indices']==reference['audit']['per_layer_head_indices'])
                if not all(row['original_order_null'].values()):
                    atomic_json(out/'failures'/(str(time.time_ns())+'_null.json'),row)
                    raise AssertionError('Original-order fresh/frozen native null failed; no successful diagnostic claim')
            if competing:
                atomic_json(out/'failures'/(str(time.time_ns())+'_contaminated.json'),row)
                raise RuntimeError('Other compute appeared; raw retained, not committed')
            validate_row(row,item,arm,initial['sha256']);events.verify()
            path=out/'predictions'/(key+'.json');atomic_json(path,row,frozen=True);rows[key]=row
            atomic_json(out/'status.json',dict(state='running',completed_calls=len(rows),planned_calls=27,utc=now()))
        del ctx
    events.verify();rows=load_rows(out,config,initial)
    if set(rows)!=set(expected(config)):raise RuntimeError('Queue incomplete')
    return rows


def finish(out,config,initial,rows):
    if set(rows)!=set(expected(config)):raise ValueError('Cannot finish partial diagnostic')
    refs=json.loads((out/'historical_references.json').read_text());comparisons=[]
    for item in config['items'][::3]:
        for arm,old_arm in (('full','full'),('reselect_attention_kv','attention_kv')):
            r=rows[item['item_id']+'__'+arm];old=refs[item['original_item_id']+'__'+old_arm]
            comparisons.append(dict(parent_id=item['parent_id'],arm=arm,old_raw_payload_sha256=old['raw_payload_sha256'],
                token_ids_equal=r['prediction']['token_ids']==old['token_ids'],score_equal=r['score']==old['score'],
                prompt_sha_equal=r['prediction']['public_prompt_sha256']==old['public_prompt_sha256'],
                indices_equal=None if arm=='full' else r['prediction']['audit']['per_layer_head_indices']==old['indices']))
    resources=resource_summary(out);require_no_orphan_generation(out,resources)
    result=dict(state='complete_diagnostic_requires_analysis',completed_qa_calls=len(rows),planned_qa_calls=27,
        new_qa_calls=resources['returned_natural_generation_outputs'],
        attempted_native_generation_events=resources['attempted_natural_generation_events'],
        imported_qa_calls=0,unique_parents=3,confirmation_used=False,
        source_freeze_sha256=initial['sha256'],historical_identity=comparisons,
        raw_rows=[dict(key=k,path=str(out/'predictions'/(k+'.json')),sha256=sha256(out/'predictions'/(k+'.json'))) for k in sorted(rows)],
        frozen_bank_creation=[dict(parent_id=i['parent_id'],source_row=i['item_id']+'__reselect_attention_kv',
            source_call_ms=rows[i['item_id']+'__reselect_attention_kv']['research_call_ms'],
            cost='Whole original-order reselect call charged once; selection/prefill costs are nested. No frozen-row deployment saving claim.') for i in config['items'][::3]],
        interpretation=config['interpretation'],first_token_caveat=config['first_token_caveat'])
    atomic_json(out/'result.json',result);atomic_json(out/'status.json',dict(state=result['state'],completed_calls=27,utc=now()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-run',type=Path,default=RUN)
    p.add_argument('--output',type=Path,default=RUN/'followups/bundle_order_v1')
    p.add_argument('--cpu-report',type=Path,required=True);p.add_argument('--execute',action='store_true')
    a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    config,initial=freeze(a.original_run.resolve(),out,a.cpu_report.resolve())
    rows=load_rows(out,config,initial)
    if not a.execute:print(json.dumps(dict(state='frozen_only',planned_calls=27,complete_calls=len(rows))));return
    if set(rows)==set(expected(config)):
        loaded=loaded_freeze(out,initial);verify_sources(initial,loaded)
        if any(r['loaded_freeze_sha256']!=loaded['sha256'] for r in rows.values()):raise ValueError('Row loaded source identity differs')
        finish(out,config,initial,rows)
        atomic_json(out/'resource_summary.json',resource_summary(out));return
    used=budget_used(out);remaining=config['cumulative_post_load_wall_budget_seconds']-used
    if remaining<=0:raise TimeoutError('No remaining cumulative post-load wall budget')
    from scripts.context_substitution.run import other_compute_pids
    from scripts.paired_pruning.runtime import load_engine
    if other_compute_pids():raise RuntimeError('Other GPU compute active; no model loaded')
    directory=out/'attempts'/str(time.time_ns());directory.mkdir(parents=True)
    activity=directory/'activity.json';start=time.perf_counter();loaded_at=None;state='failed'
    atomic_json(activity,dict(state='running',started_utc=now(),pid=os.getpid()))
    try:
        engine=load_engine();loaded_at=time.perf_counter();loaded=loaded_freeze(out,initial)
        events=Events(directory/'events',next(engine.text.parameters()).device,loaded_at+remaining,
            lambda:verify_sources(initial,loaded))
        rows=run_queue(engine,config,out,initial,loaded,events);finish(out,config,initial,rows);state='complete'
    except Exception:
        atomic_json(directory/'failure.json',dict(traceback=traceback.format_exc(),utc=now()))
        atomic_json(out/'status.json',dict(state='failed_or_budget_partial',completed_calls=len(list((out/'predictions').glob('*.json'))),utc=now()))
        raise
    finally:
        atomic_json(activity,dict(state=state,wall_seconds=time.perf_counter()-start,
            model_load_seconds=None if loaded_at is None else loaded_at-start,
            post_load_wall_seconds=None if loaded_at is None else time.perf_counter()-loaded_at,
            prior_post_load_wall_seconds=used,remaining_post_load_wall_budget_at_start=remaining,
            scope='Inclusive research process cost; model loading and event times are nested, not additive.',ended_utc=now()))
        atomic_json(out/'resource_summary.json',resource_summary(out))


if __name__=='__main__':main()
