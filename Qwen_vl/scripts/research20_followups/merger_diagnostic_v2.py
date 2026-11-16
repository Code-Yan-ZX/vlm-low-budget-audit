"""Version 2: same operator diagnostic, two-stage dependency freezing.

The unchanged native ViT supplies four raw merger inputs. Only the order of
one fixed spatial averaging operator and the frozen merger is varied. No
model is loaded on import, and CLI execution requires explicit --execute.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import torch
from scripts.research20 import common, data, representations as frozen

MAIN = ('DocVQA_TRAIN', 'InfoVQA_TRAIN', 'TextVQA_TRAIN')
ARMS = ('full', 'rres', 'post_mlp', 'pre_ln', 'post_ln', 'native_anchors')
DONE = 'all_planned_queues_complete_requires_analysis'


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def sync(x):
    if x.is_cuda: torch.cuda.synchronize(x.device)


class BudgetExhausted(RuntimeError): pass


class Events:
    """Each actual operation has a durable start, outcome and inclusive cost."""
    def __init__(self, directory, device_tensor, deadline=None, verify=None):
        self.directory = Path(directory); self.directory.mkdir(parents=True, exist_ok=True)
        self.device_tensor = device_tensor; self.deadline = deadline
        self.verify = verify

    def call(self, name, function, category):
        from scripts.paired_pruning.artifacts import atomic_json
        if self.verify is not None:self.verify()
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise BudgetExhausted('Cumulative diagnostic compute budget exhausted')
        event = f'{time.time_ns()}_{name}'
        path = self.directory / (event+'.json')
        row = dict(event_id=event, name=name, category=category, started_utc=now(), state='running')
        atomic_json(path,row)
        sync(self.device_tensor); started=time.perf_counter()
        try:
            result=function(); sync(self.device_tensor)
            if self.verify is not None:self.verify()
            row.update(state='complete', elapsed_ms=(time.perf_counter()-started)*1000, ended_utc=now())
            atomic_json(path,row)
            return result, row
        except Exception:
            row.update(state='failed', elapsed_ms=(time.perf_counter()-started)*1000,
                       ended_utc=now(), traceback=traceback.format_exc())
            atomic_json(path,row); raise


def configuration(original):
    manifest=json.loads((Path(original)/'manifest.json').read_text())
    items=[i for d in MAIN for i in manifest['datasets'][d]['dev'][:2]]
    if len(items)!=6 or len({i['parent_id'] for i in items})!=6 or len({i['image_sha256'] for i in items})!=6:
        raise ValueError('Exactly six existing exploratory dev parents required')
    return dict(schema=2, original_run=str(Path(original).resolve()), items=items,
        implementation_revision='v2: separate immutable loaded-dependency freeze; operator and input protocol unchanged',
        arms=list(ARMS), k=256, n=1024, cap=128, quality_calls=36,
        diagnostic_compute_budget_seconds=300, confirmation_used=False,
        training_parents=0, training_updates=0, diagnostic_only=True,
        roster='Original manifest first two dev parents per main domain, fixed order; never selected using output quality',
        grouping='Frozen uniform_anchors plus nearest spatial assignment, row-normalized; identical A/receivers for all compressed arms',
        position_rule='Original source mRoPE coordinates gathered at the same sorted receivers, unchanged decode origin',
        main_normalization='LayerNorm1152 per raw patch before concatenating four subslots',
        ds_normalization='Each distinct DS merger uses its own LayerNorm4608 after concatenation',
        interpretation='Controlled order diagnostic. DeCo already uses preprojector pooling. No independent new candidate, no deployable quality-cost claim.',
        cost_scope='Shared full ViT once per parent, plus one Rres encoder. Native merger replays, probes, all generations and failures charged as research work. No fresh latency comparison.',
        inference_fields=sorted(common.PUBLIC))


def require_original_complete(original):
    path=Path(original)/'coordination/supervisor_status.json'
    state=json.loads(path.read_text()) if path.is_file() else {}
    if state.get('state')!=DONE: raise RuntimeError('Original queues must be complete before this diagnostic')
    return dict(path=str(path.resolve()),sha256=sha(path),state=state['state'])


def geometry(n,k,hw,device):
    if not 0<k<=n or hw[0]*hw[1]!=n: raise ValueError('Invalid geometry')
    keep=frozen.uniform_anchors(n,k,hw,device)
    labels=frozen._spatial_assignment(n,keep,hw)
    A=frozen._hard_matrix(labels,k)
    if not bool((A.sum(1)>0).all()): raise ValueError('Empty receiver')
    A=A/A.sum(1,keepdim=True)
    if not bool(torch.allclose(A.sum(1),torch.ones(k,device=device))):
        raise ValueError('Pool must preserve a constant source signal')
    return keep,A


def pool(A,x):
    """Pool source-group axis only; all trailing axes/subslots are independent."""
    if x.shape[0]!=A.shape[1]: raise ValueError('Source-group count differs')
    # Match the frozen spatial output's FP32 accumulation/BF16 interface.
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    return (A.to(dtype)@x.reshape(len(x),-1).to(dtype)).reshape(A.shape[0],*x.shape[1:]).to(x.dtype)


def normalized_groups(merger,raw):
    h=int(merger.hidden_size)
    if raw.ndim!=2 or raw.shape[1]*4!=h or len(raw)%4:
        raise ValueError('Expected native contiguous groups of four raw subslots')
    x=raw.reshape(-1,h) if merger.use_postshuffle_norm else raw
    return merger.norm(x).reshape(-1,h)


def mlp(merger,x):
    return merger.linear_fc2(merger.act_fn(merger.linear_fc1(x)))


@torch.inference_mode()
def operator(merger,raw,A,variant):
    """Pure core for tiny CPU gates and independent stream interventions."""
    groups=raw.reshape(A.shape[1],4,-1)
    if variant=='post_mlp': return pool(A,merger(raw))
    if variant=='pre_ln': return merger(pool(A,groups).reshape(-1,raw.shape[-1]))
    if variant=='post_ln': return mlp(merger,pool(A,normalized_groups(merger,raw)))
    raise ValueError(variant)


def tensor_difference(reference,other):
    if reference.shape!=other.shape: raise ValueError('Stream shape mismatch')
    a=reference.float(); b=other.float(); d=b-a
    scale=torch.linalg.vector_norm(a); error=torch.linalg.vector_norm(d)
    values=torch.stack((d.abs().max(),d.square().mean().sqrt(),error,scale,
                        torch.linalg.vector_norm(b))).cpu().tolist()
    maximum,rmse,l2,base,other_l2=values
    return dict(equal=bool(torch.equal(reference,other)),max_abs=maximum,rmse=rmse,
        relative_l2=l2/base if base else None,norm_ratio=other_l2/base if base else None,
        reference_shape=list(reference.shape),reference_dtype=str(reference.dtype),
        finite=bool(torch.isfinite(other).all()))


@torch.inference_mode()
def capture(engine,public,events):
    """Temporary read-only taps; every original merger forward still executes."""
    if set(public)!=common.PUBLIC: raise ValueError('Public inference fields only')
    visual=engine.inner.visual
    mergers=[visual.merger,*visual.deepstack_merger_list]
    if len(mergers)!=4: raise ValueError('Exactly main plus three distinct mergers required')
    taps={}; handles=[]; starts={}; native_merger_ms={}; copy_ms={}
    def pre(index):
        def hook(module,args):
            if index in taps: raise RuntimeError('Merger executed more than once')
            sync(args[0]); started=time.perf_counter()
            taps[index]=args[0].detach().clone()
            sync(args[0]); copy_ms[str(index)]=(time.perf_counter()-started)*1000
            starts[index]=time.perf_counter()
        return hook
    def post(index):
        def hook(module,args,output):
            sync(output); native_merger_ms[str(index)]=(time.perf_counter()-starts[index])*1000
        return hook
    try:
        for i,m in enumerate(mergers):
            handles += [m.register_forward_pre_hook(pre(i)),m.register_forward_hook(post(i))]
        ctx,ev=events.call('capture_full_encoder',lambda:common.prepare(engine,public,1024),'preparation')
    finally:
        for handle in handles: handle.remove()
    if set(taps)!=set(range(4)) or any(x.shape!=(4096,1152) for x in taps.values()):
        raise ValueError('Unexpected captured native 1024-token raw layout')
    if mergers[0].use_postshuffle_norm or not all(m.use_postshuffle_norm for m in mergers[1:]):
        raise ValueError('Native main/DS normalization axes changed')
    if len(ctx['V'])!=1024: raise ValueError('Fixed full source visual count violated')
    audit=dict(event_id=ev['event_id'],stages_ms=ctx['stages_ms'],
        original_merger_inclusive_ms=native_merger_ms,tap_clone_ms=copy_ms,
        raw_tap_bytes=sum(x.numel()*x.element_size() for x in taps.values()),
        note='Merger/tap times are nested in shared vision time. Hooks synchronize; these are diagnostic costs, not fresh deployment timings.')
    return ctx,mergers,[taps[i] for i in range(4)],audit


@torch.inference_mode()
def build_payloads(ctx,mergers,taps,events,k=256):
    streams=[ctx['V'],*ctx['DS']]; n=len(streams[0])
    (keep,A),geom_event=events.call('geometry',lambda:geometry(n,k,(32,32),streams[0].device),'selector')
    rebuilt=[]
    for i,(m,z,reference) in enumerate(zip(mergers,taps,streams)):
        x,_=events.call(f'rebuild_full_{i}',lambda m=m,z=z:m(z),'merger_gate')
        d=tensor_difference(reference,x); rebuilt.append(d)
        if not d['equal']: raise RuntimeError(f'Original full-shape merger reconstruction failed: {i}')
    post,post_event=events.call('post_mlp_pool',lambda:[pool(A,x) for x in streams],'selector')
    reference,_=events.call('frozen_spatial_reference',lambda:frozen.compress_features(
        2,streams[0],streams[1:],budget=k,grid_shape=(32,32),variant='spatial'),'identity_gate')
    reference_streams=[reference['V'],*reference['DS']]
    if not torch.equal(keep,reference['keep']) or not all(torch.equal(a,b) for a,b in zip(post,reference_streams)):
        raise RuntimeError('Same-A post-pool differs from frozen spatial reference')
    pre_raw,_=events.call('pre_ln_pool',lambda:[pool(A,z.reshape(n,4,-1)).reshape(-1,z.shape[-1]) for z in taps],'selector')
    pre=[]
    for i,(m,z) in enumerate(zip(mergers,pre_raw)):
        x,_=events.call(f'pre_ln_merger_{i}',lambda m=m,z=z:m(z),'merger');pre.append(x)
    normalized=[]
    for i,(m,z) in enumerate(zip(mergers,taps)):
        x,_=events.call(f'full_ln_{i}',lambda m=m,z=z:normalized_groups(m,z),'normalization');normalized.append(x)
    pooled_norm,_=events.call('post_ln_pool',lambda:[pool(A,x) for x in normalized],'selector')
    postln=[]
    for i,(m,z) in enumerate(zip(mergers,pooled_norm)):
        x,_=events.call(f'post_ln_mlp_{i}',lambda m=m,z=z:mlp(m,z),'merger');postln.append(x)
    selected=[x[keep] for x in streams]; selected_shape_errors=[]
    for i,(m,z,ref) in enumerate(zip(mergers,taps,selected)):
        x,_=events.call(f'selected_native_recompute_{i}',lambda m=m,z=z:m(z.reshape(n,4,-1)[keep].reshape(-1,z.shape[-1])),'shape_diagnostic')
        selected_shape_errors.append(tensor_difference(ref,x))
    payloads=dict(full=streams,post_mlp=post,pre_ln=pre,post_ln=postln,native_anchors=selected)
    if any(not bool(torch.isfinite(x).all()) for xs in payloads.values() for x in xs):
        raise ValueError('Nonfinite merger payload')
    audit=dict(keep=keep.cpu().tolist(),A_sha256=hashlib.sha256(A.cpu().numpy().tobytes()).hexdigest(),
        A_shape=list(A.shape),group_sizes=(A>0).sum(1).cpu().tolist(),geometry_event=geom_event['event_id'],
        full_reconstruction=rebuilt,frozen_post_mlp_identity=True,selected_recompute_shape_errors=selected_shape_errors,
        stream_effects=[dict(stream=i,pre_vs_post=tensor_difference(post[i],pre[i]),
            postln_vs_post=tensor_difference(post[i],postln[i]),pre_vs_postln=tensor_difference(postln[i],pre[i])) for i in range(4)],
        boundaries='Native dtype at each original merger interface; FP32 pooling as frozen baseline. LN and GELU attribution includes BF16/order effects; shape-only errors are not subtracted.',
        native_anchor_payload='Gather original full-shape outputs; K-row recomputation is diagnostic only')
    return keep,payloads,audit


def freeze(original,out):
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import model_identity,dependency_paths,QWEN
    from scripts.paired_pruning.artifacts import atomic_json
    completion=require_original_complete(original)
    orig=json.loads((original/'freeze_screen.json').read_text());verify_phase(orig)
    identity=model_identity()
    if identity!=orig['model_identity']: raise RuntimeError('Model identity differs from original')
    cpu_report=original/'audits/round2_systems_20261116_v1/cpu_gates_merger_v2.json'
    cpu=json.loads(cpu_report.read_text())
    required_cpu_sources=(Path(__file__),Path(__file__).with_name('test_merger_diagnostic_v2.py'))
    if cpu.get('exit_code')!=0 or cpu.get('gpu_visible_devices')!='':
        raise RuntimeError('A completed CPU-only gate report is required')
    if any(cpu.get('source_sha256',{}).get(str(p.resolve()))!=sha(p) for p in required_cpu_sources):
        raise RuntimeError('CPU gate report does not match current implementation/test sources')
    target=out/'freeze_merger.json'
    if target.exists():
        value=json.loads(target.read_text());verify_phase(value)
        if value['model_identity']!=identity: raise RuntimeError('Model identity changed on resume')
        return json.loads((out/'manifest.json').read_text()),value
    config=configuration(original);atomic_json(out/'manifest.json',config,frozen=True)
    paths=set(dependency_paths())
    paths.update((QWEN/'scripts/research20').rglob('*.py'))
    paths.update([Path(__file__),Path(__file__).with_name('test_merger_diagnostic_v2.py'),
        out/'manifest.json',original/'manifest.json',original/'freeze_screen.json',
        original/'audits/round2_systems_20261116_v1/protocol.txt',
        original/'audits/round2_systems_20261116_v1/protocol_merger_v2.txt',cpu_report])
    value=freeze_phase(out,'merger',paths,dict(model_identity=identity,original_completion=completion,
        created_utc=now(),diagnostic_only=True,git_commit=subprocess.check_output(
            ['git','rev-parse','HEAD'],cwd=QWEN.parent,text=True).strip(),
        binary_dependency_boundary='Python source and model metadata hashed; native-library versions recorded; weight bytes checked by frozen size/mtime contract, not rehashed'))
    for path in paths:
        dest=out/'source_snapshot'/str(path.resolve()).lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    return config,value


def verify_sources(contract):
    """Both immutable manifests plus the currently observed loaded closure."""
    from scripts.idea_sweep.storage import verify_phase
    from scripts.research20.audit_sources import dependency_paths
    initial,loaded=contract['initial'],contract['loaded']
    verify_phase(initial);verify_phase(loaded)
    if loaded['initial_freeze_sha256']!=initial['sha256']:
        raise RuntimeError('Loaded freeze belongs to a different initial source contract')
    if loaded['model_identity']!=initial['model_identity']:
        raise RuntimeError('Loaded model identity differs from initial contract')
    missing=[str(p.resolve()) for p in dependency_paths() if str(p.resolve()) not in loaded['files']]
    if missing:raise RuntimeError('New dependencies appeared after loaded freeze; use a new attempt version: '+str(missing))


def freeze_loaded(initial,out):
    """Capture lazy imports after loading, without mutating the initial freeze.

    Existing loaded manifests cannot expand on resume. Initial files must
    still match before any additional files can be admitted.
    """
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import dependency_paths,model_identity
    verify_phase(initial)
    identity=model_identity()
    if identity!=initial['model_identity']:raise RuntimeError('Loaded/current model identity differs')
    out=Path(out);target=out/'freeze_merger_loaded.json'
    if target.exists():
        loaded=json.loads(target.read_text())
    else:
        if (out/'results.sqlite').is_file():
            import sqlite3
            db=sqlite3.connect((out/'results.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
            try:
                if db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]:
                    raise RuntimeError('Cannot create a missing loaded freeze after committed QA')
            finally:db.close()
        paths={Path(p) for p in initial['files']}|set(dependency_paths())|{out/'freeze_merger.json'}
        loaded=freeze_phase(out,'merger_loaded',paths,dict(created_utc=now(),
            initial_freeze_sha256=initial['sha256'],model_identity=identity,
            interpretation='Union of unchanged pre-load sources and observed lazy Python imports, frozen before any image forward or QA'))
    verify_phase(loaded)
    for source,digest in loaded['files'].items():
        path=Path(source);dest=out/'loaded_source_snapshot'/str(path.resolve()).lstrip('/')
        if dest.exists():
            if sha(dest)!=digest:raise RuntimeError('Existing loaded-source snapshot changed')
        else:
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        if sha(dest)!=digest:raise RuntimeError('Loaded-source snapshot copy differs')
    contract=dict(initial=initial,loaded=loaded,git_commit=initial['git_commit'],
                  sha256=initial['sha256'],loaded_sha256=loaded['sha256'])
    verify_sources(contract)
    return contract


def run_parent(engine,item,config,out,store,frozen_source,deadline):
    from scripts.paired_pruning.artifacts import atomic_json
    from scripts.context_substitution.run import other_compute_pids
    parent=out/'parents'/item['item_id'];cap=config['cap']
    if all(store.has('merger',item['item_id'],a,cap,0) for a in ARMS) and (parent/'complete.json').is_file():return
    if other_compute_pids(): raise RuntimeError('Other GPU compute active; preserve partial run and reschedule')
    attempt=str(time.time_ns());directory=parent/'attempts'/attempt;directory.mkdir(parents=True)
    events=Events(directory/'events',engine.text.layers[0].self_attn.o_proj.weight,deadline,
                  verify=lambda:verify_sources(frozen_source))
    start=time.perf_counter();done=False
    atomic_json(directory/'activity.json',dict(state='running',started_utc=now(),pid=os.getpid()))
    try:
        verify_sources(frozen_source)
        public=common.public_item(item);torch.cuda.reset_peak_memory_stats()
        ctx,mergers,taps,preparation=capture(engine,public,events)
        keep,payloads,audit=build_payloads(ctx,mergers,taps,events,config['k'])
        atomic_json(directory/'shared_sources.json',dict(preparation=preparation,mechanism=audit,
            image_sha256=item['image_sha256'],question_sha256=hashlib.sha256(public['question'].encode()).hexdigest()))
        for arm in ARMS:
            if store.has('merger',item['item_id'],arm,cap,0):continue
            if other_compute_pids():raise RuntimeError('Competing compute appeared; preserve costs and stop')
            arm_ctx=ctx
            if arm=='rres':
                arm_ctx,prep_event=events.call('prepare_rres',lambda:common.prepare(engine,public,512),'preparation')
                if len(arm_ctx['V'])!=config['k']:raise ValueError('Rres native token count differs')
                atomic_json(directory/'rres_preparation.json',dict(event_id=prep_event['event_id'],stages_ms=arm_ctx['stages_ms']))
                packet=common.packet(arm_ctx)
            else:
                xs=payloads[arm];indices=None if arm=='full' else keep
                packet=common.packet(ctx,indices,V=xs[0],DS=xs[1:],metadata=dict(arm=arm,diagnostic_only=True))
            result,event=events.call('generate_'+arm,lambda:common.generate_packet(engine,arm_ctx,packet,cap,False),'generation')
            competing=other_compute_pids()
            score,details=data.score(item,result['text'])
            row=dict(result,score=score,score_details=details,status='complete',arm=arm,
                dataset=item['dataset'],item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
                shared_preparation_id=attempt,model_call_event_id=event['event_id'],newly_executed_model_calls=1,
                git_commit=frozen_source['git_commit'],source_freeze_sha256=frozen_source['sha256'],
                loaded_source_freeze_sha256=frozen_source['loaded_sha256'],
                completed_utc=now(),diagnostic_only=True,confirmation_used=False,
                research_generation_wall_ms=event['elapsed_ms'],other_compute_after=competing,contaminated=bool(competing),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                cost_scope='Shared encoder features; generation-only cost and nested diagnostics. Not fresh end-to-end deployment latency.')
            prediction=directory/('prediction_'+arm+'.json');atomic_json(prediction,row)
            if competing:raise RuntimeError('Competing compute detected after call; raw prediction retained, not committed as clean QA')
            verify_sources(frozen_source)
            row['prediction_file']=str(prediction.resolve());row['prediction_sha256']=sha(prediction)
            store.put('merger',item['item_id'],arm,row,cap,0)
            atomic_json(out/'status.json',dict(state='running',item=item['item_id'],arm=arm,utc=now()))
        verify_sources(frozen_source)
        atomic_json(parent/'complete.json',dict(complete=True,latest_attempt=attempt,quality_calls=6,utc=now(),
            full_reconstruction_passed=True,frozen_post_mlp_identity=True));done=True
    except Exception:
        atomic_json(directory/'failure.json',dict(traceback=traceback.format_exc(),utc=now()));raise
    finally:
        atomic_json(directory/'activity.json',dict(state='complete' if done else 'failed_incomplete',
            wall_seconds=time.perf_counter()-start,ended_utc=now(),
            scope='Inclusive parent attempt wall; includes all operation events, scoring, copies and IO; do not sum twice'))


def resource_summary(out):
    import sqlite3
    out=Path(out);events=[json.loads(p.read_text()) for p in out.glob('parents/*/attempts/*/events/*.json')]
    processes=[json.loads(p.read_text()) for p in out.glob('activity_*.json')]
    config=json.loads((out/'manifest.json').read_text());rows=[]
    if (out/'results.sqlite').is_file():
        db=sqlite3.connect((out/'results.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            for item,arm,raw in db.execute("SELECT item,arm,payload FROM calls WHERE phase='merger'"):
                r=json.loads(raw)
                if sha(r['prediction_file'])!=r['prediction_sha256']:raise RuntimeError('Durable raw prediction changed')
                rows.append(dict(item=item,arm=arm,event_id=r['model_call_event_id'],raw_payload_sha256=hashlib.sha256(raw.encode()).hexdigest()))
        finally:db.close()
    categories=sorted({e['category'] for e in events})
    return dict(schema=1,quality_calls_planned=config['quality_calls'],quality_calls_complete=len(rows),
        committed_raw_predictions=rows,completed_events=sum(e['state']=='complete' for e in events),
        incomplete_events=sum(e['state']!='complete' for e in events),
        completed_generation_events=sum(e['state']=='complete' and e['category']=='generation' for e in events),
        categories={c:dict(events=sum(e['category']==c for e in events),
            completed_ms=sum(e.get('elapsed_ms',0) for e in events if e['category']==c and e['state']=='complete')) for c in categories},
        process_inclusive_wall_seconds=sum(p.get('process_wall_seconds',0) for p in processes),
        model_load_seconds=sum(p.get('model_load_seconds') or 0 for p in processes),
        compute_inclusive_wall_seconds=sum(p.get('compute_wall_seconds') or 0 for p in processes),
        accounting='Operation events are disjoint calls. Components inside a preparation/generation event and process/parent walls are nested; never add them. Failed events remain actual work; unfinished event costs are unknown, not zero.',
        diagnostic_only=True,fresh_deployment_timing_calls=0)


def main():
    from scripts.idea_sweep.storage import Store,verify_phase
    from scripts.paired_pruning.artifacts import atomic_json
    from scripts.paired_pruning import runtime as native
    from scripts.research20.audit_sources import dependency_paths
    from scripts.context_substitution.run import other_compute_pids
    parser=argparse.ArgumentParser();parser.add_argument('--original-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();out=args.output.resolve();original=args.original_run.resolve();out.mkdir(parents=True,exist_ok=True)
    config,initial_source=freeze(original,out)
    if not args.execute:
        print(json.dumps(dict(state='frozen_only',quality_calls_executed=0,planned=config['quality_calls'])));return
    store=Store(out/'results.sqlite');expected={(i['item_id'],a,config['cap'],0) for i in config['items'] for a in ARMS}
    actual={tuple(r) for r in store.db.execute("SELECT item,arm,cap,block FROM calls WHERE phase='merger'")}
    if actual-expected:raise RuntimeError('Unexpected QA keys')
    if actual==expected and all((out/'parents'/i['item_id']/'complete.json').is_file() for i in config['items']):
        frozen_source=freeze_loaded(initial_source,out)
        store.close();atomic_json(out/'resource_summary.json',resource_summary(out))
        atomic_json(out/'status.json',dict(state='complete_diagnostic_requires_analysis',utc=now(),cpu_recovery=True));return
    if other_compute_pids():store.close();raise RuntimeError('Other GPU compute active; no model load')
    prior=0.
    for path in out.glob('activity_*.json'):
        p=json.loads(path.read_text())
        if p.get('state')=='loading':store.close();raise RuntimeError('Unfinished prior process; audit unknown cost before resume')
        prior+=p.get('compute_wall_seconds') or 0.
    remaining=config['diagnostic_compute_budget_seconds']-prior
    if remaining<=0:store.close();raise BudgetExhausted('Cumulative compute budget already exhausted')
    start=time.perf_counter();loaded=None;done=False;activity=out/f'activity_{time.time_ns()}.json'
    atomic_json(activity,dict(state='loading',started_utc=now(),pid=os.getpid()))
    try:
        engine=native.load_engine();loaded=time.perf_counter()
        frozen_source=freeze_loaded(initial_source,out)
        for item in config['items']:run_parent(engine,item,config,out,store,frozen_source,loaded+remaining)
        actual={tuple(r) for r in store.db.execute("SELECT item,arm,cap,block FROM calls WHERE phase='merger'")}
        if actual!=expected:raise RuntimeError('Not all 36 planned QA keys completed')
        verify_sources(frozen_source)
        atomic_json(out/'status.json',dict(state='complete_diagnostic_requires_analysis',utc=now(),quality_calls=36));done=True
    except BudgetExhausted:
        atomic_json(out/'status.json',dict(state='budget_exhausted_partial',utc=now()))
    except Exception:
        atomic_json(out/'status.json',dict(state='failed_requires_review',utc=now(),traceback=traceback.format_exc()));raise
    finally:
        atomic_json(activity,dict(state='complete' if done else 'incomplete',ended_utc=now(),
            process_wall_seconds=time.perf_counter()-start,model_load_seconds=None if loaded is None else loaded-start,
            compute_wall_seconds=None if loaded is None else time.perf_counter()-loaded,
            remaining_budget_at_start_seconds=remaining,scope='Inclusive process cost, not deployment timing'))
        store.close();atomic_json(out/'resource_summary.json',resource_summary(out))


if __name__=='__main__': main()
