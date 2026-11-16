"""E20 cache-source factorial diagnostic, separate from frozen Research20.

Twelve natural-generation cells: initial logits D/C, all text KV D/C, visual
KV D_N/D_K/C_K. These deliberately mixed caches are controlled interventions,
not deployable compression methods. No model/GPU is launched on import.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime,timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import torch

from scripts.research20 import common,decoder,data

MAIN=('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')
CELLS=tuple(itertools.product(('D','C'),('D','C'),('DN','DK','CK')))
CORNERS={('D','D','DN'):'full',('C','C','CK'):'hard',
         ('D','D','DK'):'dense_pruned',('C','C','DN'):'graft'}
HISTORICAL_ARMS=dict(full='full',hard='i20_hard',dense_pruned='i20_dense_pruned',graft='i20_method')
DONE='all_planned_queues_complete_requires_analysis'


class BudgetExhausted(RuntimeError):pass


def check_deadline(deadline):
    if deadline is not None and time.perf_counter()>deadline:
        raise BudgetExhausted('Diagnostic compute budget reached; preserve partial results')


def now():return datetime.now(timezone.utc).isoformat()
def name(cell):return 'e20_L%s_T%s_V%s'%tuple(cell)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _device(engine):return engine.text.layers[0].self_attn.o_proj.weight.device


@torch.inference_mode()
def source_text_discrepancies(dense,compressed,start,end,k):
    """Small numerical summaries, not an equality gate or semantic attribution."""
    descriptors=[];statistics=[]
    for index,(d,c) in enumerate(zip(dense.cache.layers,compressed.cache.layers)):
        for region,ds,cs in (('prefix',slice(0,start),slice(0,start)),
                             ('question_suffix',slice(end,None),slice(start+k,None))):
            for field in ('keys','values'):
                original=getattr(d,field)[:,:,ds];other=getattr(c,field)[:,:,cs]
                if original.shape!=other.shape:raise ValueError('Text source regions are not aligned')
                a=original.float();b=other.float();delta=a-b
                zero=torch.zeros((),device=a.device)
                statistics.append(torch.stack(((original!=other).sum().float(),
                    (original.view(torch.uint8)!=other.view(torch.uint8)).sum().float(),
                    delta.abs().max() if delta.numel() else zero,
                    torch.linalg.vector_norm(delta),torch.linalg.vector_norm(a))))
                descriptors.append(dict(layer=index,region=region,field=field,numel=a.numel()))
    values=torch.stack(statistics).cpu().tolist() if statistics else []
    rows=[]
    for desc,(neq,byte_neq,maximum,error,scale) in zip(descriptors,values):
        rows.append(dict(desc,bitwise_equal=byte_neq==0,unequal_elements=int(neq),unequal_bytes=int(byte_neq),max_abs=maximum,
            delta_l2=error,dense_l2=scale,relative_l2=error/scale if scale else None,
            relative_l2_defined=scale>0))
    return dict(per_layer_region_field=rows,
        interpretation='Prefix has the same causal inputs but BF16 prefill shape can change arithmetic; these differences are not an identity gate and T-source effects are not automatically semantic text contamination')


def configuration(original):
    manifest=json.loads((Path(original)/'manifest.json').read_text())
    dev=[dict(i,diagnostic_panel='main_dev',generation_cap=128)
         for d in MAIN for i in manifest['datasets'][d]['dev'][:2]]
    if len(dev)!=6 or len({i['parent_id'] for i in dev})!=6:
        raise ValueError('Exactly six independent first-two-per-domain dev parents required')
    bundles=[dict(i,diagnostic_panel='bundle_doc',generation_cap=256) for i in manifest['bundles'][:3]]
    if len(bundles)!=3 or any(i['dataset']!='DocVQA_TRAIN' or 'bundle_answers' not in i for i in bundles):
        raise ValueError('Exactly the first three original Doc bundle inputs required')
    items=dev+bundles
    if len({i['parent_id'] for i in items})!=9 or len({i['image_sha256'] for i in items})!=9:
        raise ValueError('The two diagnostic panels must have nine distinct images/parents')
    return dict(schema=2,original_run=str(Path(original).resolve()),items=items,
        cells=[list(c) for c in CELLS],k=256,cap=128,quality_calls=108,
        gate_reference_calls=36,expected_prefill_passes_no_replay=63,
        panels=dict(main_dev=dict(parents=6,domains=list(MAIN),cap=128,quality_calls=72,
                    estimand='Equal-domain main OCR dev macro; two distinct parent images per domain'),
                    bundle_doc=dict(parents=3,domains=['DocVQA_TRAIN'],cap=256,quality_calls=36,
                    estimand='Doc bundle parent mean; multiple questions within a parent are not independent')),
        plan_revision=dict(original_quality_calls=72,original_reference_calls=24,
            before_first_diagnostic_gpu_execution=True,
            reason='Short dev answers may provide too few compressed-cache decode opportunities. Add original first three bundles in fixed order to cover the long-output signal; no outcome-selected parents.'),
        diagnostic_compute_budget_seconds=300,confirmation_used=False,diagnostic_only=True,
        selection='Frozen original manifest first two dev parents per main domain, then first three Doc bundles; never outcome-selected',
        factors=dict(logits=['D','C'],text_kv=['D','C'],visual_kv=['DN','DK','CK']),
        inference_fields=sorted(common.PUBLIC),training_parents=0,training_updates=0,
        interpretation='Controlled cache-source interventions; no natural mediation or deployment claim')


def require_original_complete(original):
    path=Path(original)/'coordination/supervisor_status.json'
    if not path.is_file():raise RuntimeError('Missing original queue completion status')
    state=json.loads(path.read_text())
    if state.get('state')!=DONE:raise RuntimeError('Original quality and isolated timing queues must complete first')
    return dict(path=str(path.resolve()),sha256=sha(path),state=state['state'])


def historical_corner(original,item,variant,cap):
    """Exact original bundle provenance; never borrow a mismatched dev cap."""
    if item.get('diagnostic_panel')!='bundle_doc':
        return dict(available=False,reason='No matching six-dev cap128 historical corner roster')
    import sqlite3
    path=Path(original)/'results.sqlite';db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        rows=db.execute('SELECT payload FROM calls WHERE phase=? AND item=? AND arm=? AND cap=? AND block=0',
            ('bundle',item['item_id'],HISTORICAL_ARMS[variant],cap)).fetchall()
    finally:db.close()
    if len(rows)!=1:raise RuntimeError('Expected exactly one original bundle corner')
    raw=rows[0][0];row=json.loads(raw)
    if row.get('status')!='complete' or row.get('fixed_generation_length'):
        raise RuntimeError('Historical corner must be complete natural generation')
    if any(row.get(key)!=item[key] for key in ('dataset','item_id','parent_id','image_sha256')):
        raise RuntimeError('Historical corner input identity differs')
    return dict(available=True,phase='bundle',arm=HISTORICAL_ARMS[variant],cap=cap,block=0,
        raw_payload_sha256=hashlib.sha256(raw.encode()).hexdigest(),token_ids=row['token_ids'],
        text=row['text'],truncated=row['truncated'],score=row['score'])


@torch.inference_mode()
def build_sources(engine,public,k=256,context=None):
    """One public preparation, two immutable native prefills, independently charged."""
    if set(public)!=common.PUBLIC:raise ValueError('Public inference fields only')
    if context is not None and (context.get('engine') is not engine or context.get('public')!=public
                               or context.get('source_image_sha256')!=public['image_sha256']):
        raise ValueError('Context must match this engine and public image/question')
    device=_device(engine);decoder._sync(device);started=time.perf_counter()
    ctx=common.prepare(engine,public) if context is None else context
    prep,V,DS=ctx['prep'],ctx['V'],ctx['DS']
    start,end=int(prep['img_start']),int(prep['img_end']);n=end-start
    if not 0<int(k)<=n or len(V)!=n or len(DS)!=3 or any(x.shape!=V.shape for x in DS):
        raise ValueError('Aligned four streams and valid fixed budget required')
    keep=torch.linspace(0,n-1,int(k),device=V.device).round().long().unique()
    if len(keep)!=int(k):raise ValueError('Fixed uniform keep has unexpected duplicates')
    decoder._sync(device);prepared=time.perf_counter()
    dense=engine.prefill(prep,V,DS,None,deepstack=True)
    decoder._sync(device);dtime=time.perf_counter()
    compressed=engine.prefill(prep,V,DS,keep,deepstack=True)
    decoder._sync(device);ctime=time.perf_counter()
    seq=engine.keep_sequence(prep,keep);fullseq=engine.keep_sequence(prep,None)
    if dense.prefill_max_pos!=compressed.prefill_max_pos:
        raise ValueError('Dense and compressed paths disagree on original maximum mRoPE position')
    if not torch.equal(dense.keep_seq,fullseq) or not torch.equal(compressed.keep_seq,seq):
        raise ValueError('Native keep-sequence mapping differs')
    if not torch.equal(compressed.positions_prefill,dense.positions_prefill[:,:,seq]):
        raise ValueError('Compressed native positions are not the exact full-source subset')
    if dense.ds_lengths!=[n]*3 or compressed.ds_lengths!=[int(k)]*3:
        raise ValueError('Native DeepStack lengths differ from source path')
    if dense.lk!=dense.cache.get_seq_length() or compressed.lk!=compressed.cache.get_seq_length():
        raise ValueError('Source state/cache lengths disagree')
    if dense.lk-n!=compressed.lk-int(k):raise ValueError('Nonvisual text length changed')
    if len(dense.cache.layers)!=len(compressed.cache.layers):raise ValueError('Layer count differs')
    for d,c in zip(dense.cache.layers,compressed.cache.layers):
        if (d.keys.shape[0]!=1 or d.keys.shape[-2]!=dense.lk or c.keys.shape[-2]!=compressed.lk
                or d.keys.shape!=d.values.shape or c.keys.shape!=c.values.shape
                or d.keys.shape[:2]+d.keys.shape[-1:]!=c.keys.shape[:2]+c.keys.shape[-1:]):
            raise ValueError('Unexpected source KV layout')
    text_discrepancies=source_text_discrepancies(dense,compressed,start,end,int(k))
    decoder._sync(device);done=time.perf_counter()
    return dict(engine=engine,public=public,ctx=ctx,D=dense,C=compressed,keep=keep,
        start=start,end=end,n=n,k=int(k),fullseq=fullseq,compactseq=seq,
        audit=dict(preparation_and_two_prefills_ms=(done-started)*1000,
            stages_ms=dict(prepare=(prepared-started)*1000,dense_prefill=(dtime-prepared)*1000,
                compressed_prefill=(ctime-dtime)*1000,source_validation=(done-ctime)*1000),
            prepare_components_ms=ctx.get('stages_ms',{}) if context is None else {},
            external_context_used=context is not None,prefill_passes=2,
            dense_source_cache_bytes=decoder._cache_bytes(dense.cache),
            compressed_source_cache_bytes=decoder._cache_bytes(compressed.cache),
            source_cache_resident_bytes=decoder._cache_bytes(dense.cache)+decoder._cache_bytes(compressed.cache),
            source_lengths=dict(D=dense.lk,C=compressed.lk),text_length=dense.lk-n,
            prefix_length=start,suffix_length=dense.lk-end,ds_lengths=dict(D=dense.ds_lengths,C=compressed.ds_lengths),
            native_max_position=dense.prefill_max_pos,keep=keep.cpu().tolist(),
            text_source_numerical_discrepancies=text_discrepancies,
            first_argmax={s:int(state.logits.argmax(-1).item()) for s,state in [('D',dense),('C',compressed)]},
            cost_scope='Shared diagnostic preparation and two native prefills, counted once per source-build attempt'))


@torch.inference_mode()
def compose(sources,cell):
    """Clone fresh mutable state; copy all nonvisual KV from the declared T source."""
    cell=tuple(cell)
    if cell not in CELLS:raise ValueError('Unknown factorial cell')
    ls,ts,vs=cell;D,C=sources['D'],sources['C'];start=sources['start'];end=sources['end'];k=sources['k']
    text=sources[ts];visual=D if vs in ('DN','DK') else C
    # deepcopy ensures DynamicCache's auxiliary mutable state cannot leak
    # across requests; its full allocation/clone overhead is explicitly paid.
    result=copy.deepcopy(text)
    text_end=end if ts=='D' else start+k
    visual_end=end if vs=='DN' else start+k
    for target,t,v in zip(result.cache.layers,text.cache.layers,visual.cache.layers):
        for field in ('keys','values'):
            tv=getattr(t,field);vv=getattr(v,field)
            selected=(vv[:,:,start+sources['keep']] if vs=='DK' else vv[:,:,start:visual_end])
            setattr(target,field,torch.cat((tv[:,:,:start],selected,tv[:,:,text_end:]),2).contiguous())
    count=sources['n'] if vs=='DN' else k
    result.logits=sources[ls].logits.clone()
    result.lk=result.cache.get_seq_length();result.rope_delta=D.prefill_max_pos+1-result.lk
    result.prefill_max_pos=D.prefill_max_pos;result.n_vis=count
    result.keep_idx=torch.arange(sources['n'],device=sources['keep'].device) if vs=='DN' else sources['keep'].clone()
    result.keep_seq=(sources['fullseq'] if vs=='DN' else sources['compactseq']).clone()
    result.positions_prefill=D.positions_prefill[:,:,result.keep_seq].clone()
    result.decode_positions=[];result.decode_logits=[]
    if result.lk!=D.lk-sources['n']+count or result.lk+result.rope_delta!=D.prefill_max_pos+1:
        raise AssertionError('Mixed cache physical/mRoPE mapping is invalid')
    if not torch.equal(result.logits,sources[ls].logits):raise AssertionError('Initial logits source changed')
    return result


@torch.inference_mode()
def infer_cell(engine,sources,cell,cap=128):
    """One natural-EOS QA from already charged D/C sources; never fresh latency."""
    if sources['engine'] is not engine:raise ValueError('Source model identity differs')
    if int(cap)<=0:raise ValueError('Positive cap required')
    device=_device(engine);decoder._sync(device);started=time.perf_counter()
    state=compose(sources,cell);cache_bytes=decoder._cache_bytes(state.cache)
    decoder._sync(device);cloned=time.perf_counter()
    ids,text=engine.decode(state,int(cap),ignore_eos=False)
    decoder._sync(device);ready=time.perf_counter()
    expected=[state.prefill_max_pos+1+i for i in range(len(state.decode_positions))]
    if state.decode_positions!=expected or state.cache.get_seq_length()!=state.lk+len(expected):
        raise AssertionError('Native decode positions/cache drifted after composition')
    first=sources['audit']['first_argmax'][cell[0]]
    if ids and ids[0]!=first:raise AssertionError('First token differs from declared initial-logit source')
    if not ids and first not in engine.eos_ids:raise AssertionError('Empty output without initial EOS')
    return dict(text=text,token_ids=ids,truncated=len(ids)>=int(cap),elapsed_ms=(ready-started)*1000,
        stages_ms=dict(clone_and_splice=(cloned-started)*1000,decode=(ready-cloned)*1000),
        diagnostic_only=True,answer_in_selection=False,training_samples=0,training_updates=0,
        fresh_request=False,fresh_kv=True,quality_context_cache_used=True,fixed_generation_length=False,
        actual_visual_count=sources['n'] if cell[2]=='DN' else sources['k'],source_visual_count=sources['n'],
        public_prompt_sha256=hashlib.sha256(common.message_for(sources['public'])[-1]['value'].encode()).hexdigest(),
        arm_config=dict(name=name(cell),logits_source=cell[0],text_source=cell[1],visual_source=cell[2],k=sources['k']),
        audit=dict(native_mrope=True,deepstack_by_source=sources['audit']['ds_lengths'],
            composed_state_has_no_single_prefill=True,all_nonvisual_prefix_and_question_from=cell[1],
            initial_logits_source=cell[0],visual_cache_source=cell[2],first_argmax=first,
            cache_bytes_before_decode=cache_bytes,cache_bytes_after_decode=decoder._cache_bytes(state.cache),
            source_cache_resident_bytes=sources['audit']['source_cache_resident_bytes'],
            source_resident_bytes_excluded_from_cell_cache_bytes=True,
            prefix_length=sources['start'],text_length=sources['audit']['text_length'],
            initial_physical_length=state.lk,rope_delta=state.rope_delta,
            native_max_position=state.prefill_max_pos,decode_positions=state.decode_positions,
            decoded_forward_calls=len(state.decode_positions)),
        generation_ready_perf_counter=ready,
        cost_scope='Shared-source diagnostic only: clone/splice+decode; preparation/two prefills charged once in parent attempt; no deployment latency claim')


@torch.inference_mode()
def native_corner(engine,sources,variant,cap=128):
    """Fresh frozen-reference prefill(s), using the same already prepared V/DS."""
    ctx=sources['ctx'];prep,V,DS=ctx['prep'],ctx['V'],ctx['DS'];device=_device(engine)
    if variant!='full':
        return decoder.infer_packet(engine,ctx,dict(key='graft',variant='method' if variant=='graft' else variant,k=sources['k']),cap,False)
    decoder._sync(device);start=time.perf_counter()
    state=engine.prefill(prep,V,DS,None,deepstack=True)
    decoder._sync(device);prefilled=time.perf_counter();ids,text=engine.decode(state,cap,ignore_eos=False)
    decoder._sync(device);end=time.perf_counter()
    return dict(text=text,token_ids=ids,truncated=len(ids)>=cap,elapsed_ms=(end-start)*1000,
        stages_ms=dict(prefill=(prefilled-start)*1000,decode=(end-prefilled)*1000),
        diagnostic_only=True,reference='frozen native engine full',prefill_passes=1)


def verify_first_token_aliases(rows,first_argmax):
    if first_argmax['D']!=first_argmax['C']:
        return dict(passed=True,applicable=False,reason='Initial argmax differs; L can change natural trajectory')
    checks=[]
    for ts,vs in itertools.product(('D','C'),('DN','DK','CK')):
        left=rows[name(('D',ts,vs))];right=rows[name(('C',ts,vs))]
        checks.append(dict(text_source=ts,visual_source=vs,equal=left['token_ids']==right['token_ids']))
    return dict(passed=all(x['equal'] for x in checks),applicable=True,checks=checks)


def freeze(original,out):
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import model_identity
    from scripts.paired_pruning.artifacts import atomic_json
    completion=require_original_complete(original)
    original_freeze=json.loads((original/'freeze_screen.json').read_text());verify_phase(original_freeze)
    identity=model_identity()
    if identity!=original_freeze['model_identity']:raise RuntimeError('Model/runtime differs from original')
    target=out/'freeze_e20_factorial.json'
    if target.exists():
        frozen=json.loads(target.read_text());verify_phase(frozen)
        if frozen['model_identity']!=identity:raise RuntimeError('Model/runtime changed on resume')
        return json.loads((out/'manifest.json').read_text())
    config=configuration(original)
    config['historical_corner_refs']={i['item_id']:{variant:historical_corner(original,i,variant,i['generation_cap'])
        for variant in CORNERS.values()} for i in config['items'] if i['diagnostic_panel']=='bundle_doc'}
    atomic_json(out/'manifest.json',config,frozen=True)
    from model import native_qwen3
    files=[Path(__file__),Path(__file__).with_name('test_e20_factorial.py'),Path(common.__file__),
           Path(decoder.__file__),Path(data.__file__),Path(native_qwen3.__file__),out/'manifest.json',
           original/'manifest.json',original/'freeze_screen.json']
    frozen=freeze_phase(out,'e20_factorial',files,dict(model_identity=identity,original_completion=completion,
        created_utc=now(),diagnostic_only=True,confirmation_used=False))
    for path in files:
        dest=out/'source_snapshot'/str(path.resolve()).lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
    return config


def _scored(item,result,preparation_id):
    score,details=data.score(item,result['text'])
    return dict(result,score=score,score_details=details,status='complete',dataset=item['dataset'],
        item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
        diagnostic_panel=item.get('diagnostic_panel','main_dev'),
        shared_preparation_id=preparation_id,newly_executed_model_calls=1,completed_utc=now())


def run_parent(engine,item,config,out,store,deadline=None):
    """Durable cells; failed/replayed source-build costs are never overwritten."""
    from scripts.paired_pruning.artifacts import atomic_json
    from scripts.context_substitution.run import other_compute_pids
    cap=item.get('generation_cap',config['cap']);item_id=item['item_id']
    panel=item.get('diagnostic_panel','main_dev')
    if all(store.has('factorial',item_id,name(c),cap,0) for c in CELLS):
        completion=out/'parents'/item_id/'complete.json'
        if completion.exists():return json.loads(completion.read_text())
        # A crash can occur after the last durable QA row and before the
        # parent gate commit. Rebuild sources/replay corners, keep every old
        # QA row unchanged, and charge this recovery as a new attempt.
    if other_compute_pids():raise RuntimeError('Other GPU compute present; defer diagnostic')
    started=time.perf_counter();attempt_id=str(time.time_ns())
    attempt=out/'parents'/item_id/'attempts'/attempt_id;attempt.mkdir(parents=True)
    atomic_json(attempt/'activity.json',dict(state='running',pid=os.getpid(),started_utc=now()))
    sources=None;completed=False
    try:
        check_deadline(deadline)
        torch.cuda.reset_peak_memory_stats()
        sources=build_sources(engine,common.public_item(item),config['k'])
        atomic_json(attempt/'shared_preparation.json',dict(sources['audit'],id=attempt_id,utc=now(),diagnostic_panel=panel))
        corner_results={};gate_ledger=[]
        for cell,variant in CORNERS.items():
            check_deadline(deadline)
            candidate=infer_cell(engine,sources,cell,cap)
            candidate['diagnostic_panel']=panel
            candidate['model_call_event_id']=attempt_id+':candidate:'+name(cell)
            atomic_json(attempt/f'candidate_{name(cell)}.json',candidate)
            check_deadline(deadline)
            reference=native_corner(engine,sources,variant,cap)
            reference['diagnostic_panel']=panel
            reference['model_call_event_id']=attempt_id+':reference:'+variant
            atomic_json(attempt/f'reference_{variant}.json',reference)
            historical=config.get('historical_corner_refs',{}).get(item_id,{}).get(variant,
                dict(available=False,reason='No matching historical reference in frozen diagnostic manifest'))
            if panel=='bundle_doc' and not historical.get('available'):
                raise RuntimeError('Bundle historical corner provenance was not frozen')
            historical_passed=(reference['token_ids']==historical['token_ids']) if historical['available'] else None
            fresh_passed=candidate['token_ids']==reference['token_ids']
            gate=dict(cell=list(cell),variant=variant,passed=fresh_passed and historical_passed is not False,
                fresh_corner_passed=fresh_passed,historical_corner_passed=historical_passed,historical=historical,
                candidate=candidate,reference=reference,
                reference_prefill_passes=2 if variant=='graft' else 1,
                candidate_elapsed_ms=candidate['elapsed_ms'],reference_elapsed_ms=reference['elapsed_ms'],
                candidate_event_id=candidate['model_call_event_id'],reference_event_id=reference['model_call_event_id'],
                candidate_replays_existing_quality=store.has('factorial',item_id,name(cell),cap,0),
                candidate_and_quality_row_same_event_when_new=True)
            atomic_json(attempt/f'gate_{variant}.json',gate)
            store.put('gate_reference',item_id,variant,dict(reference,status='complete',diagnostic_only=True,
                gate_passed=gate['passed'],shared_preparation_id=attempt_id,newly_executed_model_calls=1),cap,int(attempt_id))
            gate_ledger.append({k:gate[k] for k in ('variant','passed','fresh_corner_passed','historical_corner_passed','reference_prefill_passes','candidate_elapsed_ms','reference_elapsed_ms',
                'candidate_event_id','reference_event_id','candidate_replays_existing_quality','candidate_and_quality_row_same_event_when_new')})
            if not gate['passed']:raise RuntimeError(f'Native corner identity failed: {variant}')
            corner_results[name(cell)]=candidate
        for cell in CELLS:
            arm=name(cell)
            if store.has('factorial',item_id,arm,cap,0):
                if arm in corner_results:
                    old=json.loads(store.db.execute('SELECT payload FROM calls WHERE phase=? AND item=? AND arm=? AND cap=? AND block=0',('factorial',item_id,arm,cap)).fetchone()[0])
                    if old['token_ids']!=corner_results[arm]['token_ids']:raise RuntimeError('Corner output changed on resume')
                continue
            result=corner_results.get(arm)
            if result is None:
                check_deadline(deadline)
                result=infer_cell(engine,sources,cell,cap)
                result['diagnostic_panel']=panel
                result['model_call_event_id']=attempt_id+':candidate:'+arm
                atomic_json(attempt/f'candidate_{arm}.json',result)
            if other_compute_pids():raise RuntimeError('Competing compute appeared; stop and preserve attempted results')
            row=_scored(item,result,attempt_id)
            row.update(native_corner_gate_passed=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved())
            store.put('factorial',item_id,arm,row,cap,0)
            atomic_json(out/'status.json',dict(state='running',phase='factorial',item=item_id,arm=arm,utc=now(),pid=os.getpid()))
            print(json.dumps(dict(item=item_id,arm=arm,score=row['score'],diagnostic_only=True)),flush=True)
        rows={arm:json.loads(payload) for arm,payload in store.db.execute("SELECT arm,payload FROM calls WHERE phase='factorial' AND item=? AND cap=? AND block=0",(item_id,cap))}
        alias=verify_first_token_aliases(rows,sources['audit']['first_argmax'])
        if not alias['passed']:raise RuntimeError('Equal first token/cache source alias gate failed')
        summary=dict(item_id=item_id,diagnostic_panel=panel,cap=cap,complete=True,quality_cells=len(rows),native_corner_gates=gate_ledger,
            same_argmax_alias_gate=alias,latest_attempt=attempt_id,diagnostic_only=True)
        atomic_json(out/'parents'/item_id/'complete.json',summary);completed=True
        return summary
    except Exception:
        atomic_json(attempt/'failure.json',dict(traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-started,utc=now()))
        raise
    finally:
        atomic_json(attempt/'activity.json',dict(state='complete' if completed else 'failed_incomplete',
            ended_utc=now(),wall_seconds=time.perf_counter()-started,
            source_preparation_complete=sources is not None,
            scope='Inclusive per-parent attempt wall; contains source preparation, cells, corner references, audit, scoring; do not add its subcomponents again'))


def resource_summary(out):
    """Unique event accounting; nested wall intervals are never summed twice."""
    out=Path(out);candidates={};references={};preparations=[];attempts=[];activities=[]
    config=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').is_file() else {}
    for path in sorted(out.glob('parents/*/attempts/*/candidate_*.json')):
        row=json.loads(path.read_text());event=row['model_call_event_id']
        if event in candidates:raise ValueError('Duplicate candidate event identity')
        candidates[event]=row
    for path in sorted(out.glob('parents/*/attempts/*/reference_*.json')):
        row=json.loads(path.read_text());event=row['model_call_event_id']
        if event in references:raise ValueError('Duplicate reference event identity')
        references[event]=row
    for path in sorted(out.glob('parents/*/attempts/*/shared_preparation.json')):
        preparations.append(json.loads(path.read_text()))
    for path in sorted(out.glob('parents/*/attempts/*/activity.json')):
        attempts.append(json.loads(path.read_text()))
    for path in sorted(out.glob('activity_*.json')):activities.append(json.loads(path.read_text()))
    quality={};dbpath=out/'results.sqlite'
    if dbpath.is_file():
        import sqlite3
        db=sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True)
        try:
            for raw, in db.execute("SELECT payload FROM calls WHERE phase='factorial'"):
                row=json.loads(raw);event=row['model_call_event_id']
                if event in quality:raise ValueError('A quality event was committed more than once')
                if event not in candidates:raise ValueError('Committed quality lacks its durable model event')
                quality[event]=row
        finally:db.close()
    # References are saved after actual completion. The frozen graft reference
    # pays two prefills; all other references pay one. These are additional to
    # the two D/C source prefills in each shared preparation, not in candidates.
    reference_prefills=sum(2 if event.endswith(':graft') else 1 for event in references)
    prep_stages={key:sum(p['stages_ms'].get(key,0.) for p in preparations)
                 for key in ('prepare','dense_prefill','compressed_prefill','source_validation')}
    panels={panel:dict(quality_cells_complete=sum(r.get('diagnostic_panel')==panel for r in quality.values()),
        quality_cells_planned=definition['quality_calls'],parents_planned=definition['parents'],
        unique_candidate_events=sum(r.get('diagnostic_panel')==panel for r in candidates.values()),
        unique_reference_events=sum(r.get('diagnostic_panel')==panel for r in references.values()),
        source_build_attempts=sum(r.get('diagnostic_panel')==panel for r in preparations))
        for panel,definition in config.get('panels',{}).items()}
    return dict(schema=2,diagnostic_only=True,quality_cells_complete=len(quality),
        quality_cells_planned=config.get('quality_calls'),panels=panels,
        unique_completed_generation_events=len(candidates)+len(references),
        unique_candidate_generation_events=len(candidates),unique_reference_generation_events=len(references),
        candidate_events_committed_as_quality=len(quality),
        candidate_replays_or_uncommitted_attempt_events=len(set(candidates)-set(quality)),
        candidate_event_ids=list(candidates),reference_event_ids=list(references),
        quality_event_ids=list(quality),source_build_attempts_complete=len(preparations),
        completed_prefill_passes=2*len(preparations)+reference_prefills,
        source_prefill_passes=2*len(preparations),reference_prefill_passes=reference_prefills,
        source_stages_ms=prep_stages,
        candidate_clone_splice_ms=sum(r['stages_ms']['clone_and_splice'] for r in candidates.values()),
        candidate_decode_ms=sum(r['stages_ms']['decode'] for r in candidates.values()),
        reference_prefill_selector_decode_ms=sum(r['elapsed_ms'] for r in references.values()),
        completed_component_wall_ms=sum(prep_stages.values())+sum(r['elapsed_ms'] for r in candidates.values())
                                    +sum(r['elapsed_ms'] for r in references.values()),
        parent_attempt_inclusive_wall_seconds=sum(a.get('wall_seconds',0.) for a in attempts),
        process_inclusive_wall_seconds=sum(a.get('process_wall_seconds',0.) for a in activities),
        model_load_seconds=sum(a.get('model_load_seconds') or 0. for a in activities),
        compute_inclusive_wall_seconds=sum(a.get('compute_wall_seconds') or 0. for a in activities),
        unfinished_process_activity_count=sum(a.get('state')=='loading' for a in activities),
        incomplete_parent_attempt_count=sum(a.get('state')!='complete' for a in attempts),
        unknown_incomplete_operation_cost='Partial work without a completed event is retained only in inclusive wall/failure records; never assumed zero',
        accounting='Completed component wall, parent wall, and process wall are nested alternative views; never add them. Four corner candidates share their event with QA rows. All replays count as new events. No GPU-seconds or fresh deployment latency claim')


def main():
    from scripts.idea_sweep.storage import Store
    from scripts.paired_pruning import runtime as native
    from scripts.paired_pruning.artifacts import atomic_json
    from scripts.context_substitution.run import other_compute_pids
    parser=argparse.ArgumentParser();parser.add_argument('--original-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    require_original_complete(args.original_run)
    out=args.output;out.mkdir(parents=True,exist_ok=True);config=freeze(args.original_run,out)
    store=Store(out/'results.sqlite');start=time.perf_counter();loaded=None;done=False
    expected={(i['item_id'],name(c),i.get('generation_cap',config['cap']),0) for i in config['items'] for c in CELLS}
    existing={tuple(r) for r in store.db.execute("SELECT item,arm,cap,block FROM calls WHERE phase='factorial'")}
    if existing==expected and all((out/'parents'/i['item_id']/'complete.json').is_file() for i in config['items']):
        store.close()
        atomic_json(out/'status.json',dict(state='complete_diagnostic_requires_analysis',utc=now(),
            cells=config['quality_calls'],parents=len(config['items']),diagnostic_only=True,cpu_completion_recovery=True))
        atomic_json(out/'resource_summary.json',resource_summary(out))
        print(json.dumps(dict(state='already_complete',cells=config['quality_calls'],model_loaded=False)));return
    # Completed runs can repair status entirely on CPU. Unfinished runs fail
    # closed instead of loading another model while another GPU task is active.
    if other_compute_pids():
        store.close();raise RuntimeError('Other GPU compute is active; root must reschedule E20')
    prior_compute=0.
    for path in out.glob('activity_*.json'):
        previous=json.loads(path.read_text())
        if previous.get('state')=='loading':
            store.close();raise RuntimeError('An unfinished process activity has unknown compute cost; audit before resume')
        prior_compute+=previous.get('compute_wall_seconds') or 0.
    remaining=config['diagnostic_compute_budget_seconds']-prior_compute
    if remaining<=0:
        store.close();raise BudgetExhausted('Cumulative diagnostic compute budget already exhausted')
    activity=out/f'activity_{time.time_ns()}.json'
    atomic_json(activity,dict(state='loading',pid=os.getpid(),started_utc=now()))
    try:
        engine=native.load_engine();loaded=time.perf_counter()
        for item in config['items']:
            if time.perf_counter()-loaded>remaining:
                atomic_json(out/'status.json',dict(state='budget_exhausted_partial',utc=now(),budget_seconds=config['diagnostic_compute_budget_seconds']))
                return
            run_parent(engine,item,config,out,store,loaded+remaining)
        actual={tuple(r) for r in store.db.execute("SELECT item,arm,cap,block FROM calls WHERE phase='factorial'")}
        if actual!=expected:raise RuntimeError('Planned 108 factorial keys not complete')
        atomic_json(out/'status.json',dict(state='complete_diagnostic_requires_analysis',utc=now(),
            cells=config['quality_calls'],parents=len(config['items']),diagnostic_only=True));done=True
    except BudgetExhausted:
        atomic_json(out/'status.json',dict(state='budget_exhausted_partial',utc=now(),budget_seconds=config['diagnostic_compute_budget_seconds']))
    except Exception:
        atomic_json(out/'status.json',dict(state='failed_requires_review',utc=now(),traceback=traceback.format_exc()))
        raise
    finally:
        atomic_json(activity,dict(state='complete' if done else 'incomplete',ended_utc=now(),
            model_load_seconds=None if loaded is None else loaded-start,process_wall_seconds=time.perf_counter()-start,
            compute_wall_seconds=None if loaded is None else time.perf_counter()-loaded,
            prior_completed_compute_seconds=prior_compute,remaining_budget_at_start_seconds=remaining,
            scope='Inclusive process wall including model load; never deployment latency',diagnostic_only=True))
        store.close()
        atomic_json(out/'resource_summary.json',resource_summary(out))


if __name__=='__main__':main()
