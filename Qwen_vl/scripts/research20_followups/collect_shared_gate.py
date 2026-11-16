"""Native fixed-state samples for the causal-anchor gate hypothesis.

Eight old FIT caches are reused without their answer-conditioned teachers.
Six old dev parents remain repeatedly exposed exploration. No intervention is
installed here: taps only copy the ordinary 36-layer SwiGLU computation.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback

import torch
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, atomic_torch_save, sha256
from scripts.research20 import common, data
from scripts.research20.audit_sources import dependency_paths, model_identity
from scripts.idea_sweep.storage import freeze_phase, verify_phase
from scripts.idea_sweep.features import _context
from scripts.context_substitution.run import other_compute_pids

QWEN=Path(__file__).resolve().parents[2]
DATASETS=('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')
FIT_COUNTS=(3,3,2)
SAMPLES=64
GROUP_SIZE=8
LAYERS=36


def now(): return datetime.now(timezone.utc).isoformat()


def roster(original):
    """Deterministic input-only selection, before any new gate/quality result."""
    original=Path(original)
    manifest_path=original/'manifest.json'
    index_path=QWEN/'outputs/idea_sweep/run_20261115/cache/index.json'
    train_path=QWEN/'outputs/idea_sweep/run_20261115/manifest.json'
    manifest=json.loads(manifest_path.read_text()); index=json.loads(index_path.read_text())
    train=json.loads(train_path.read_text())
    dev=[dict(i,role='dev') for d in DATASETS for i in manifest['datasets'][d]['dev']]
    forbidden={i['parent_id'] for i in manifest['confirmation_identity_only']}
    forbidden.update(i['parent_id'] for d in manifest['datasets'].values() for s in ('dev','screen') for i in d[s])
    fit=[]
    for dataset,count in zip(DATASETS,FIT_COUNTS):
        by_id={i['item_id']:i for i in train['datasets'][dataset]['fit']}
        available=sorted((r for r in index['input_rows'] if r['role']=='fit' and r['dataset']==dataset),key=lambda r:r['item_id'])
        selected=0
        for entry in available:
            item=by_id[entry['item_id']]
            if item['parent_id'] in forbidden: continue
            if entry['parent_id']!=item['parent_id']: raise ValueError('FIT cache parent mismatch')
            fit.append(dict(item,role='fit',input_cache=entry)); forbidden.add(item['parent_id'])
            selected+=1
            if selected==count:break
        if selected!=count:raise ValueError('Insufficient disjoint already-exposed FIT parents')
    if len(fit)!=8 or len(dev)!=6:raise ValueError('Roster must have eight FIT and six dev parents')
    if len({i['parent_id'] for i in fit+dev})!=14:raise ValueError('Repeated parent')
    if len({i['image_sha256'] for i in fit+dev})!=14:raise ValueError('Repeated image bytes')
    sources={str(p.resolve()):sha256(p) for p in (manifest_path,index_path,train_path)}
    return fit+dev,sources


def sampled_rows(start,end):
    n=end-start
    if n!=1024:raise ValueError('Expected 1024 original visual rows')
    candidates=torch.tensor([i for i in range(n) if i%GROUP_SIZE],dtype=torch.long)
    take=torch.linspace(0,len(candidates)-1,SAMPLES).round().long()
    chosen=candidates[take]
    anchors=(chosen//GROUP_SIZE)*GROUP_SIZE
    if len(chosen.unique())!=SAMPLES or not bool((anchors<chosen).all()):raise AssertionError('Bad fixed sampling')
    return chosen+start,anchors+start


def cpu_copy(x): return x.detach().to(device='cpu',copy=True).contiguous()


@contextmanager
def capture(engine,prep):
    if len(engine.text.layers)!=LAYERS:raise ValueError('Unexpected decoder layer count')
    chosen,anchors=sampled_rows(int(prep['img_start']),int(prep['img_end']))
    chosen=chosen.to(prep['ids'].device); anchors=anchors.to(chosen.device)
    rows={}; handles=[]
    for li,layer in enumerate(engine.text.layers):
        mlp=layer.mlp
        def before(module,args,li=li):
            x=args[0]
            if x.shape[1]==1:return
            if li in rows:raise RuntimeError('Duplicate native prefill MLP tap')
            rows[li]=dict(x=cpu_copy(x[0,chosen]),xa=cpu_copy(x[0,anchors]))
        def gate(module,args,output,li=li,mlp=mlp):
            if output.shape[1]==1:return
            # Apply the same installed elementwise SiLU in the original dtype.
            rows[li]['g']=cpu_copy(mlp.act_fn(output[0,chosen]))
            rows[li]['ga']=cpu_copy(mlp.act_fn(output[0,anchors]))
        def up(module,args,output,li=li):
            if output.shape[1]!=1:rows[li]['u']=cpu_copy(output[0,chosen])
        def after(module,args,output,li=li):
            if output.shape[1]!=1:rows[li]['y']=cpu_copy(output[0,chosen])
        handles += [mlp.register_forward_pre_hook(before),mlp.gate_proj.register_forward_hook(gate),
            mlp.up_proj.register_forward_hook(up),mlp.register_forward_hook(after)]
    try:
        yield rows,chosen.cpu().tolist(),anchors.cpu().tolist()
        if set(rows)!=set(range(LAYERS)) or any(set(r)!={'x','xa','g','ga','u','y'} for r in rows.values()):
            raise RuntimeError('Missing native layer/branch captures')
    finally:
        for h in handles:h.remove()


def event(out,name,fn):
    path=out/'events'/f'{time.time_ns()}_{name}.json'
    row=dict(name=name,state='running',utc=now());atomic_json(path,row)
    native.sync(); t=time.perf_counter()
    try:
        value=fn();native.sync()
        row.update(state='complete',elapsed_ms=(time.perf_counter()-t)*1000)
        atomic_json(path,row);return value,row
    except Exception:
        native.sync();row.update(state='failed',elapsed_ms=(time.perf_counter()-t)*1000,traceback=traceback.format_exc())
        atomic_json(path,row);raise


def context_for(engine,item):
    if item['role']=='dev':ctx=common.prepare(engine,common.public_item(item),1024)
    else:
        entry=item['input_cache']
        if sha256(entry['path'])!=entry['sha256']:raise ValueError('Input-only cache bytes changed')
        row=torch.load(entry['path'],map_location='cpu',weights_only=False)
        if row.get('label_stage')!='input_only_no_answer_teacher':raise ValueError('Teacher-augmented cache forbidden')
        for key in ('item_id','parent_id','dataset','image_sha256','role'):
            if row[key]!=item[key]:raise ValueError('Input cache identity mismatch: '+key)
        ctx=_context(row,next(engine.text.parameters()).device)
        if ctx['message']!=common.message_for(common.public_item(item)):raise ValueError('Cached public prompt differs from native protocol')
    ctx['public']=common.public_item(item)
    if ctx['V'].shape!=(1024,4096) or len(ctx['DS'])!=3 or any(x.shape!=(1024,4096) for x in ctx['DS']):
        raise ValueError('Native four-stream cache shape changed')
    prep=ctx['prep'];start,end=int(prep['img_start']),int(prep['img_end'])
    if int(prep['n_vis'])!=1024 or end-start!=1024:raise ValueError('Visual span differs')
    mask=prep['ids'].eq(int(engine.model.config.image_token_id))
    expected=torch.zeros_like(mask);expected[:,start:end]=True
    if not torch.equal(mask,expected):raise ValueError('Image tokens are not exactly the frozen contiguous span')
    if prep['gthw'].reshape(-1,3).tolist()!=[[1,64,64]]:raise ValueError('Native 1024 grid changed')
    positions=engine.positions_full(prep)[0]
    if positions.shape!=(3,1,prep['ids'].shape[1]):raise ValueError('Original mRoPE shape differs')
    from scripts.multistream_oracle.oracle import tensor_sha256
    ctx['input_identity']=dict(ids_sha256=tensor_sha256(prep['ids']),positions_sha256=tensor_sha256(positions),
        image_token_id=int(engine.model.config.image_token_id),img_start=start,img_end=end,
        grid_thw=prep['gthw'].cpu().tolist(),native_four_stream_shapes=[list(x.shape) for x in (ctx['V'],*ctx['DS'])])
    return ctx


def completed(out,item):
    stem=hashlib.sha256(item['item_id'].encode()).hexdigest()[:24]
    sidecar=out/'captures'/(stem+'.json')
    if not sidecar.exists():return None
    row=json.loads(sidecar.read_text())
    for key in ('item_id','parent_id','image_sha256','role'):
        if row[key]!=item[key]:raise ValueError('Completed parent identity differs')
    if sha256(row['path'])!=row['sha256']:raise ValueError('Completed capture bytes changed')
    return row


def parent_work_spent(out):
    total=0.
    for path in (out/'events').glob('*.json'):
        row=json.loads(path.read_text())
        if not row['name'].startswith(('prepare_','capture_')):continue
        if 'elapsed_ms' not in row:raise RuntimeError('Interrupted parent has unknown work cost; resolve before resuming: '+str(path))
        total+=row['elapsed_ms']/1000
    return total


def result_from_rows(out,rows,process_wall_seconds=None):
    events=[json.loads(p.read_text()) for p in (out/'events').glob('*.json')]
    work=parent_work_spent(out)
    return dict(state='complete' if len(rows)==14 else 'budget_exhausted_partial',parents=len(rows),expected_parents=14,
        fit_prefills=sum(r['role']=='fit' for r in rows),native_full_qa_calls=sum(r['prediction'] is not None for r in rows),
        rows=rows,parent_work_seconds=work,parent_budget_overshoot_seconds=max(0.,work-300),
        cumulative_recorded_load_ms=sum(r['elapsed_ms'] for r in events if r['name']=='load_engine' and 'elapsed_ms' in r),
        process_wall_seconds=process_wall_seconds,confirmation_calls=0,trained_method_calls=0,
        process_wall_scope='current attempt only; earlier attempts retained separately; null means crash prevented measuring completed attempt wall',
        source_event_count=len(events),unclosed_event_names=[r['name'] for r in events if 'elapsed_ms' not in r])


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-run',required=True);p.add_argument('--output',required=True)
    p.add_argument('--execute',action='store_true');args=p.parse_args()
    if not args.execute:raise RuntimeError('Explicit execution flag required')
    start=time.perf_counter();torch.set_num_threads(2)
    original=Path(args.original_run).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    items,source=roster(original)
    for item in items:
        if sha256(item['image_path'])!=item['image_sha256']:raise ValueError('Frozen source image changed')
    identity=model_identity()
    protocol=dict(schema='shared_gate_collection_v1',items=items,roster_sources=source,model_identity=identity,
        layers=list(range(LAYERS)),samples_per_parent_layer=SAMPLES,group_size=GROUP_SIZE,
        source_selection='lexicographic old FIT item IDs after parent/image exclusions; no prediction filtering',
        sample_selection='64 uniform nonanchor rows in source order; each anchor is floor(visual_row/8)*8',
        captures='native BF16 normalized FFN x, anchor x, post-SiLU gate and anchor gate, up value, full FFN output',
        native_shape='all branch GEMMs run on the original complete prompt; taps only select/copy afterwards',
        fit_parents=8,dev_parents=6,confirmation_used=False,answer_conditioned_collection=False,
        qa_calls=6,fit_prefill_only=8,cap=128,
        scope='Fixed-state operator evidence and six unchanged full-model dev generations. Not a trained compressed method.',
        budget='At most 14 parents and 300 seconds parent work; loading/setup/source audit and serialization separate. Soft boundary checked before each parent; final parent may overrun and overshoot is reported.',
        cost='Native taps include synchronous CPU copies and extra SiLU; research acquisition cost, never deployment latency.',
        reused_cache_cost='Eight existing input-only encoder caches reused. Original acquisition is historical shared cost, not zero-cost training data.')
    atomic_json(out/'protocol.json',protocol,frozen=True)
    own=[Path(__file__).resolve(),Path(__file__).with_name('test_collect_shared_gate.py').resolve()]
    cpu_path=original/'audits/round3_shared_gate_collection_v1/cpu_final/result.json'
    cpu=json.loads(cpu_path.read_text())
    if cpu.get('exit_code')!=0 or cpu.get('gpu_visible_devices')!='':raise RuntimeError('Successful matching CPU gates required')
    for path in own:
        if cpu['source_sha256'].get(str(path))!=sha256(path):raise RuntimeError('CPU source identity differs')
    sources=sorted(set(dependency_paths()+own+[Path(x) for x in source]+[out/'protocol.json',cpu_path]))
    freeze=freeze_phase(out,'initial',sources,dict(model_identity=identity));verify_phase(freeze)
    rows=[r for item in items if (r:=completed(out,item)) is not None]
    if len(rows)==len(items):
        if not (out/'result.json').exists():atomic_json(out/'result.json',result_from_rows(out,rows),frozen=True)
        atomic_json(out/'status.json',dict(state='complete',parents=14,qa_calls=6,resumed_without_model=True))
        print(json.dumps(dict(state='already_complete',new_model_calls=0)));return
    if other_compute_pids():raise RuntimeError('Other CUDA compute present')
    attempt=out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True)
    atomic_json(attempt/'start.json',dict(state='running',utc=now()))
    atomic_json(out/'status.json',dict(state='loading',completed=len(rows)))
    try:
        engine,load=event(out,'load_engine',native.load_engine)
        loaded=freeze_phase(out,'loaded',sorted(set(sources+dependency_paths())),dict(model_identity=identity));verify_phase(loaded)
        for path,digest in loaded['files'].items():
            target=out/'sources'/digest/Path(path).name
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
            if sha256(target)!=digest:raise ValueError('Source snapshot changed')
        work=parent_work_spent(out)
        for item in items:
            if completed(out,item) is not None:continue
            if work>=300:
                atomic_json(out/'status.json',dict(state='budget_exhausted_partial',completed=len(rows),parent_work_seconds=work));break
            verify_phase(loaded)
            ctx,prep_event=event(out,'prepare_'+item['item_id'],lambda:context_for(engine,item))
            def run():
                with capture(engine,ctx['prep']) as (taps,chosen,anchors):
                    with torch.no_grad():
                        if item['role']=='fit':
                            state=engine.prefill(ctx['prep'],ctx['V'],ctx['DS'],None,deepstack=True)
                            prediction=None;del state
                        else:prediction=common.generate_packet(engine,ctx,common.packet(ctx),cap=128)
                return taps,chosen,anchors,prediction
            (taps,chosen,anchors,prediction),ev=event(out,'capture_'+item['item_id'],run)
            if prediction is not None:
                score,detail=data.score(item,prediction['text'])
                prediction.update(score=score,metric=detail,fit_parent=False,exposed_dev=True)
            stem=hashlib.sha256(item['item_id'].encode()).hexdigest()[:24]
            path=out/'captures'/f'{stem}_{time.time_ns()}.pt'
            serialized=time.perf_counter()
            atomic_torch_save(path,dict(item_id=item['item_id'],parent_id=item['parent_id'],role=item['role'],
                layers=taps,source_query_rows=chosen,source_anchor_rows=anchors))
            row=dict(item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],role=item['role'],
                path=str(path),sha256=sha256(path),bytes=path.stat().st_size,layer_count=len(taps),sample_rows=SAMPLES,
                parent_work_ms=prep_event['elapsed_ms']+ev['elapsed_ms'],preparation_event=prep_event,capture_event=ev,
                serialization_and_hash_seconds=time.perf_counter()-serialized,prediction=prediction,input_identity=ctx['input_identity'])
            atomic_json(out/'captures'/(stem+'.json'),row,frozen=True);rows.append(row)
            work=parent_work_spent(out)
            atomic_json(out/'status.json',dict(state='collecting',completed=len(rows),expected=14,parent_work_seconds=work))
            print(json.dumps(dict(completed=len(rows),item=item['item_id'],role=item['role'],parent_work_ms=row['parent_work_ms'])),flush=True)
            del ctx,taps
        verify_phase(loaded)
        result=result_from_rows(out,rows,time.perf_counter()-start)
        if len(rows)==14:atomic_json(out/'result.json',result,frozen=True)
        else:atomic_json(attempt/'partial_result.json',result,frozen=True)
        atomic_json(out/'status.json',dict(state=result['state'],completed=len(rows),expected=14))
        atomic_json(attempt/'end.json',dict(state=result['state'],process_wall_seconds=time.perf_counter()-start))
    except Exception:
        atomic_json(attempt/'failure.json',dict(state='failed_preserved',traceback=traceback.format_exc(),wall_seconds=time.perf_counter()-start))
        atomic_json(out/'status.json',dict(state='failed_preserved',attempt=str(attempt)));raise


if __name__=='__main__':main()
