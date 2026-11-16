"""Captured-L0 attention-only prototype cost gate; no model load or QA.

Three identical query panels: 256 spatial receivers + captured suffix eight.
Native BF16 SDPA uses explicit GQA repetition, as the installed native SDPA
adapter does. Prefix statistics use FP32 and are cast back to input dtype.
Only root may invoke --run-gpu after the CPU gate and independent review.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import torch
import torch.nn.functional as F
from scripts.research20_followups import causal_support_operator as reference
from scripts.research20 import representations

ARMS=('exact_dense','whole_prefix_count','prefix_prefix_count')
CHUNK=8
BLOCKS=3
WARMUPS=2
GPU_STREAM_BUDGET_MS=30000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,indent=2,ensure_ascii=False);f.write('\n');f.flush();os.fsync(f.fileno())
    temporary.replace(path)


def source_files():
    return [Path(__file__).resolve(),Path(reference.__file__).resolve(),
            Path(representations.__file__).resolve(),Path(__file__).with_name('test_sparse_l0_attention_cost.py').resolve()]


def capture_roster(directory):
    directory=Path(directory).resolve();status=directory/'status.json'
    x=json.loads(status.read_text())
    if x.get('state')!='complete_native_identity' or x.get('completed')!=3:
        raise RuntimeError('All three original native capture parents must be complete')
    rows=[]
    for item in x['rows']:
        if not item['identity']['passed'] or not item['identity']['natural_token_identity']:
            raise RuntimeError('Unverified original native identity')
        path=next(Path(p) for p in item['layer_files'] if Path(p).name=='layer_0.pt')
        expected=item['artifact_sha256'][str(path)]
        if sha(path)!=expected:raise RuntimeError('Raw capture changed')
        rows.append(dict(parent_id=item['parent_id'],item_id=item['item_id'],dataset=item['dataset'],
                         path=str(path),sha256=expected))
    if len(rows)!=3 or len({r['parent_id'] for r in rows})!=3:raise ValueError('Three independent source parents required')
    return rows,dict(path=str(status),sha256=sha(status))


def load_panel(item):
    row=torch.load(item['path'],map_location='cpu',weights_only=False)
    if row['layer']!=0 or not row['natural_token_identity']:raise ValueError('Only verified layer zero')
    q,keys,values,qr=(row[k] for k in ('queries','keys','values','query_rows'))
    start,end=int(row['visual_start']),int(row['visual_end']);n=end-start
    if n!=1024 or tuple(row['grid'])!=(32,32):raise ValueError('Locked N1024 grid required')
    if keys.shape!=values.shape or keys.shape[0]!=8 or keys.shape[-1]!=128 or q.shape[0]!=32:
        raise ValueError('Qwen3-VL-8B GQA shapes required')
    if q.dtype!=torch.bfloat16 or keys.dtype!=torch.bfloat16 or values.dtype!=torch.bfloat16:
        raise ValueError('Native BF16 capture required')
    if not all(bool(torch.isfinite(x).all()) for x in (q,keys,values)):raise ValueError('Nonfinite capture')
    anchors=representations.uniform_anchors(n,256,(32,32),torch.device('cpu'))
    labels=representations._spatial_assignment(n,anchors,(32,32))
    suffix=qr[qr>=end]
    if len(suffix)!=8:raise ValueError('Exactly the captured last eight suffix queries')
    rows=torch.cat((anchors+start,suffix));lookup={int(x):j for j,x in enumerate(qr)}
    selected=torch.tensor([lookup[int(x)] for x in rows],dtype=torch.long)
    groups=[(labels==j).nonzero().flatten() for j in range(256)]
    width=max(map(len,groups));indices=torch.zeros((256,width),dtype=torch.long)
    valid=torch.zeros_like(indices,dtype=torch.bool)
    for j,group in enumerate(groups):indices[j,:len(group)]=group;valid[j,:len(group)]=True
    return dict(q=q[:,selected].contiguous(),keys=keys.contiguous(),values=values.contiguous(),
        rows=rows,anchors=anchors,labels=labels,indices=indices,valid=valid,
        size=valid.sum(-1),start=start,end=end,scaling=float(row['scaling']),
        parent_id=item['parent_id'],capture_sha256=item['sha256'],
        query_rows_sha256=hashlib.sha256(rows.numpy().tobytes()).hexdigest(),
        note='All visual receiver Q plus last eight suffix Q. System/other prompt Q absent; this is not a complete carrier prefill cost.')


def move_panel(panel,device,dtype=None):
    return {k:(v.to(device=device,dtype=dtype if dtype is not None and v.is_floating_point() else v.dtype)
               if isinstance(v,torch.Tensor) else v) for k,v in panel.items()}


def repeat_kv(x,groups):
    b,h,n,d=x.shape
    return x[:,:,None,:,:].expand(b,h,groups,n,d).reshape(b,h*groups,n,d)


class Sections:
    """Synchronized component timings, nested within the request wall interval."""
    def __init__(self,device,enabled=False):
        self.device=device;self.enabled=enabled;self.ms={'preparation':0.,'attention':0.};self.calls={'preparation':0,'attention':0}
    def sync(self):
        if self.enabled:torch.cuda.synchronize(self.device)
    def call(self,name,function):
        if not self.enabled:
            self.calls[name]+=1
            return function()
        self.sync();t=time.perf_counter();result=function();self.sync()
        self.ms[name]+=(time.perf_counter()-t)*1000;self.calls[name]+=1
        return result


def source_payload(panel,accum_dtype,need_prefix=True):
    idx,valid=panel['indices'],panel['valid'];k=panel['keys'][:,panel['start']:panel['end']]
    v=panel['values'][:,panel['start']:panel['end']]
    # FP32 cumsum over the actual source order inside each fixed spatial slot.
    gathered_k=k[:,idx].to(accum_dtype)*valid[None,:,:,None]
    gathered_v=v[:,idx].to(accum_dtype)*valid[None,:,:,None]
    if need_prefix:
        result=dict(pk=gathered_k.cumsum(2),pv=gathered_v.cumsum(2))
    else:
        count=panel['size']
        result=dict(keys=gathered_k.sum(2)/count[None,:,None],values=gathered_v.sum(2)/count[None,:,None])
    text_rows=torch.cat((torch.arange(panel['start'],device=k.device),torch.arange(panel['end'],panel['keys'].shape[1],device=k.device)))
    result.update(text_rows=text_rows,text_k=panel['keys'][:,text_rows],text_v=panel['values'][:,text_rows])
    return result


def visible_mass(panel,rows):
    return ((panel['indices'][None]+panel['start']<=rows[:,None,None]) & panel['valid'][None]).sum(-1)


def count_mask(panel,rows,mass,text_rows,dtype):
    work_dtype=torch.float64 if dtype==torch.float64 else torch.float32
    vb=mass.clamp_min(1).to(work_dtype).log().to(dtype)
    vb=vb.masked_fill(mass==0,-torch.inf)
    tb=torch.zeros((len(rows),len(text_rows)),dtype=dtype,device=rows.device)
    tb=tb.masked_fill(text_rows[None]>rows[:,None],-torch.inf)
    return torch.cat((tb,vb),-1)


def run_operator(panel,arm,*,chunk=CHUNK,accum_dtype=torch.float32,timed=False):
    """Returns [queries, query_heads*head_dim], with no output projection."""
    if arm not in ARMS:raise ValueError(arm)
    q,keys,values,rows=panel['q'],panel['keys'],panel['values'],panel['rows']
    groups=q.shape[0]//keys.shape[0];timer=Sections(q.device,timed)
    def dense_prep():
        mask=torch.zeros((len(rows),keys.shape[1]),device=q.device,dtype=q.dtype)
        mask.masked_fill_(torch.arange(keys.shape[1],device=q.device)[None]>rows[:,None],-torch.inf)
        return q[None],repeat_kv(keys[None],groups),repeat_kv(values[None],groups),mask[None,None]
    def read(q1,k1,v1,mask):
        return F.scaled_dot_product_attention(q1,k1,v1,attn_mask=mask,dropout_p=0.0,
                                              is_causal=False,scale=panel['scaling'])
    if arm=='exact_dense':
        tensors=timer.call('preparation',dense_prep)
        output=timer.call('attention',lambda:read(*tensors))[0].transpose(0,1).reshape(len(rows),-1)
        return output,dict(component_ms=timer.ms,component_calls=timer.calls,chunks=1)
    payload=timer.call('preparation',lambda:source_payload(panel,accum_dtype,arm=='prefix_prefix_count'))
    if arm=='whole_prefix_count':
        def whole_prep():
            mass=visible_mass(panel,rows)
            mask=count_mask(panel,rows,mass,payload['text_rows'],q.dtype)
            k=torch.cat((payload['text_k'],payload['keys'].to(q.dtype)),1)
            v=torch.cat((payload['text_v'],payload['values'].to(q.dtype)),1)
            return q[None],repeat_kv(k[None],groups),repeat_kv(v[None],groups),mask[None,None]
        tensors=timer.call('preparation',whole_prep)
        output=timer.call('attention',lambda:read(*tensors))[0].transpose(0,1).reshape(len(rows),-1)
        return output,dict(component_ms=timer.ms,component_calls=timer.calls,chunks=1)
    chunks=[]
    for begin in range(0,len(rows),chunk):
        end=min(begin+chunk,len(rows));rr=rows[begin:end]
        def chunk_prep():
            mass=visible_mass(panel,rr);j=torch.arange(len(panel['size']),device=q.device)[None].expand_as(mass)
            def gather(x):
                z=x.permute(1,2,0,3)[j,(mass-1).clamp_min(0)]
                z=(z/mass.clamp_min(1)[:,:,None,None])*(mass>0)[:,:,None,None]
                return z.permute(0,2,1,3).to(q.dtype)
            ck,cv=gather(payload['pk']),gather(payload['pv'])
            tk=payload['text_k'][None].expand(len(rr),-1,-1,-1)
            tv=payload['text_v'][None].expand(len(rr),-1,-1,-1)
            k=torch.cat((tk,ck),2);v=torch.cat((tv,cv),2)
            mask=count_mask(panel,rr,mass,payload['text_rows'],q.dtype)[:,None,None]
            cq=q[:,begin:end].permute(1,0,2)[:,:,None,:]
            return cq,repeat_kv(k,groups),repeat_kv(v,groups),mask
        tensors=timer.call('preparation',chunk_prep)
        piece=timer.call('attention',lambda:read(*tensors))[:,:,0,:].reshape(len(rr),-1)
        chunks.append(piece);del tensors
    output=torch.cat(chunks)
    return output,dict(component_ms=timer.ms,component_calls=timer.calls,chunks=len(chunks))


def small_panel(panel):
    select=torch.tensor([0,1,85,170,255,256,263],device=panel['rows'].device)
    return dict(panel,q=panel['q'][:,select],rows=panel['rows'][select])


def oracle(panel,arm):
    if arm=='exact_dense':
        return reference.readout(panel['q'],panel['keys'],panel['values'],panel['rows'],panel['scaling'])
    payload=reference.cluster_payload(panel['keys'][:,panel['start']:panel['end']],
        panel['values'][:,panel['start']:panel['end']],panel['labels'],len(panel['anchors']))
    mode='prefix_count_whole' if arm=='whole_prefix_count' else 'prefix_count_prefix'
    return reference.approximate(panel['q'],panel['keys'],panel['values'],panel['rows'],
        panel['start'],panel['end'],panel['anchors'],payload,panel['scaling'],mode)


def cpu_gates(captures,output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    rows,origin=capture_roster(captures);checks=[]
    for item in rows:
        panel=small_panel(load_panel(item));double=move_panel(panel,'cpu',torch.float64)
        for arm in ARMS:
            target=oracle(double,arm);actual,_=run_operator(double,arm,accum_dtype=torch.float64)
            error=(target-actual).abs().max().item()
            if not torch.allclose(target,actual,atol=2e-11,rtol=2e-11):raise AssertionError((arm,error))
            bf16,_=run_operator(panel,arm)
            if not bool(torch.isfinite(bf16).all()):raise AssertionError('BF16 finite')
            relative=float(torch.linalg.vector_norm(bf16.double()-target)/torch.linalg.vector_norm(target))
            checks.append(dict(parent_id=item['parent_id'],arm=arm,queries=len(panel['rows']),
                source_query_ids=panel['rows'].tolist(),FP64_max_abs_error=error,
                BF16_relative_l2_vs_FP64_operator=relative,
                BF16_error_is_report_only=True))
    value=dict(state='passed_cpu_real_panel_math_gates',checks=checks,source_status=origin,captures=rows,
        source_sha256={str(p):sha(p) for p in source_files()},torch_version=torch.__version__,
        gpu_calls=0,query_panel_for_timing='256 fixed spatial anchors + captured last 8 suffix Q =264',
        elapsed_seconds=time.perf_counter()-started,
        scope='Double-precision implementation equivalence to frozen CPU operator, plus native-BF16 numerical report. No quality or GPU backend gate.')
    save(out/'cpu_gates.json',value);return value


def other_gpu_processes():
    result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    rows=[]
    for line in result.stdout.splitlines():
        if not line.strip():continue
        pid=int(line.split(',')[0])
        if pid!=os.getpid():rows.append(line.strip())
    return rows


def validate_row(path,expected):
    row=json.loads(Path(path).read_text())
    for key,value in expected.items():
        if row.get(key)!=value:raise RuntimeError(f'Committed row identity mismatch: {path}: {key}')
    if row.get('state')!='complete' or row.get('contaminated') is not False or row.get('other_compute_after')!=[]:
        raise RuntimeError(f'Committed row is incomplete/contaminated: {path}')
    for key in ('wall_ms','cuda_stream_elapsed_ms'):
        value=row.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
            raise RuntimeError(f'Invalid recorded cost {path}: {key}')
    for key in ('output_norm','small_BF16_vs_FP64_operator_relative_l2','small_BF16_vs_FP64_max_abs'):
        value=row.get(key)
        if not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise RuntimeError(f'Invalid recorded numerical audit {path}: {key}')
    return row


def freeze_run(out,roster,cpu_report):
    from scripts.idea_sweep.storage import freeze_phase,verify_phase
    from scripts.research20.audit_sources import dependency_paths
    paths=set(dependency_paths())|set(source_files())|{Path(cpu_report).resolve()}
    paths|={Path(x['path']) for x in roster}
    paths|={out/'manifest.json',Path(json.loads(Path(cpu_report).read_text())['source_status']['path']),
            Path(F.__file__),Path(torch.__file__),Path(torch.profiler.__file__),Path(torch.cuda.__file__)}
    target=out/'freeze_attention_cost.json'
    if target.exists():
        value=json.loads(target.read_text());verify_phase(value);return value
    value=freeze_phase(out,'attention_cost',paths,dict(torch_version=torch.__version__,torch_cuda_version=torch.version.cuda,
        dtype='BF16 SDPA, FP32 cluster cumsum and log-count cast to BF16',
        gpu_stream_budget_ms=GPU_STREAM_BUDGET_MS,diagnostic_only=True,
        binary_boundary='Relevant Python/config/raw captures hashed; torch/CUDA versions recorded. Native binaries are not byte-hashed and model weights are not loaded.'))
    for p in paths:
        destination=out/'source_snapshot'/str(p.resolve()).lstrip('/')
        destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,destination)
    return value


def gpu_run(captures,out,cpu_report):
    from scripts.idea_sweep.storage import verify_phase
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    gate=json.loads(Path(cpu_report).read_text())
    if gate.get('state')!='passed_cpu_real_panel_math_gates':raise RuntimeError('Completed CPU gate required')
    if any(gate['source_sha256'].get(str(p))!=sha(p) for p in source_files()):raise RuntimeError('CPU gate source changed')
    roster,status=capture_roster(captures)
    if roster!=gate['captures'] or status!=gate['source_status']:raise RuntimeError('Capture panel changed')
    config=dict(schema=1,arms=list(ARMS),chunk=CHUNK,blocks=BLOCKS,warmups_per_process_parent_arm=WARMUPS,
        formal_calls=27,warmup_calls_per_full_process=18,backend_probe_calls_per_full_process=9,
        gpu_stream_budget_ms=GPU_STREAM_BUDGET_MS,captures=roster,source_status=status,
        query_panel='all256 fixed spatial receiver queries plus captured last8 suffix queries; not all text queries',
        arithmetic='native BF16 Q/K/V; FP32 prefix sums; means cast BF16; logcount FP32 then BF16; explicit native GQA repeats; native auto SDPA',
        formal_synchronization='Outer request start/end only. Component-synchronized measurements are warmup diagnostics and are not formal timings.',
        exclusions='No vision/processor/8B load/QKV projection/Wo/MLP/decode; no new QA or closed-loop method result',
        method_cost='Per request includes actual pool/cumsum, mass, gather, casts, GQA repeat, mask allocation and SDPA. Geometry/source tensors are preexisting. Source verification/recording/profiler excluded from formal timing and separately charged.')
    if (out/'manifest.json').exists():
        if json.loads((out/'manifest.json').read_text())!=config:raise RuntimeError('Locked config mismatch')
    else:save(out/'manifest.json',config)
    freeze=freeze_run(out,roster,cpu_report);verify_phase(freeze)
    # GPU access occurs only after all CPU/source gates; root owns dispatch.
    if other_gpu_processes():raise RuntimeError('Other GPU task present; no timing started')
    previous_ms=0.
    for previous in (out/'attempts').glob('*'):
        activity=previous/'activity.json';resource=previous/'resource.json'
        if not activity.exists() and not resource.exists():raise RuntimeError('Prior attempt cost is unknown; use reviewed new output')
        previous_value=json.loads((activity if activity.exists() else resource).read_text())
        if previous_value.get('unknown_cost') or not activity.exists():
            raise RuntimeError('Prior interrupted/unknown GPU cost; resume forbidden pending review')
        previous_ms+=previous_value['cumulative_cuda_stream_elapsed_ms']
    device=torch.device('cuda:0');attempt=out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True)
    ledger=[];began=time.perf_counter();gpu_ms=0.;failed=False;expected_rows={}
    properties=torch.cuda.get_device_properties(device)
    save(attempt/'hardware.json',dict(torch_version=torch.__version__,torch_cuda_version=torch.version.cuda,
        device=str(device),device_name=properties.name,total_memory=properties.total_memory,
        capability=[properties.major,properties.minor],
        driver_version=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()))
    def record_event(name,function,formal=None):
        nonlocal gpu_ms
        verify_phase(freeze)  # deliberately outside measured interval
        if other_gpu_processes():raise RuntimeError('Other GPU task before call')
        if gpu_ms+previous_ms>=GPU_STREAM_BUDGET_MS:raise RuntimeError('Diagnostic stream budget reached')
        torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        baseline=torch.cuda.memory_allocated(device)
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record();wall=time.perf_counter()
        try:
            value=function();end.record();torch.cuda.synchronize(device)
        except Exception:
            failure=traceback.format_exc();event_ms=None
            try:
                end.record();torch.cuda.synchronize(device);event_ms=start.elapsed_time(end);gpu_ms+=event_ms
            except Exception:pass
            entry=dict(event=name,state='failed',wall_ms=(time.perf_counter()-wall)*1000,
                cuda_stream_elapsed_ms=event_ms,traceback=failure,
                source_freeze_sha256=freeze['sha256'],cost_unknown=event_ms is None)
            ledger.append(entry);save(attempt/f'{len(ledger):03d}_{name}.json',entry)
            save(attempt/'resource.json',dict(events=ledger,inclusive_wall_seconds=time.perf_counter()-began,
                cumulative_cuda_stream_elapsed_ms=gpu_ms,unknown_cost=event_ms is None))
            raise
        elapsed=(time.perf_counter()-wall)*1000;event_ms=start.elapsed_time(end);gpu_ms+=event_ms
        other=other_gpu_processes();verify_phase(freeze)
        entry=dict(event=name,state='complete',wall_ms=elapsed,cuda_stream_elapsed_ms=event_ms,
            baseline_allocated_bytes=baseline,peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),other_compute_after=other,
            contaminated=bool(other),source_freeze_sha256=freeze['sha256'])
        if formal is not None:entry.update(formal)
        ledger.append(entry);save(attempt/f'{len(ledger):03d}_{name}.json',entry)
        save(attempt/'resource.json',dict(events=ledger,inclusive_wall_seconds=time.perf_counter()-began,
            cumulative_cuda_stream_elapsed_ms=gpu_ms,scope='stream elapsed includes launch gaps; not kernel-utilization time; all calls including warmups/profiler charged'))
        if other:raise RuntimeError('Timing contaminated; retained and not promoted')
        if gpu_ms+previous_ms>GPU_STREAM_BUDGET_MS:raise RuntimeError('Diagnostic stream budget exceeded')
        return value,entry
    try:
        for item in roster:
            load_started=time.perf_counter();cpu=load_panel(item)
            small=move_panel(small_panel(cpu),'cpu',torch.float64)
            targets={arm:oracle(small,arm) for arm in ARMS}
            save(attempt/f"load_{item['item_id']}.json",dict(cpu_load_and_small_FP64_reference_seconds=time.perf_counter()-load_started))
            panel,_=record_event('transfer_'+item['item_id'],lambda:move_panel(cpu,device))
            for arm in ARMS:
                for rep in range(WARMUPS):
                    (value,meta),event=record_event(f"warmup_{item['item_id']}_{arm}_{rep}",lambda arm=arm:run_operator(panel,arm,timed=True))
                    save(attempt/f"warmup_components_{item['item_id']}_{arm}_{rep}.json",dict(event=event,components=meta,
                        instrumented_synchronized=True,not_formal_latency=True,
                        note='Per-component synchronization perturbs this warmup, especially chunked prefix attention. Formal requests have no internal synchronization.'))
                    del value
                # Profile outside all formal intervals; record the actual dispatcher op.
                def profile_call():
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                        result,_=run_operator(panel,arm,timed=False)
                        torch.cuda.synchronize(device)
                    operations=[x.key for x in prof.key_averages() if 'scaled_dot_product' in x.key or 'flash_attention' in x.key or 'efficient_attention' in x.key]
                    return result,operations
                (value,operations),event=record_event(f"backend_{item['item_id']}_{arm}",profile_call)
                if not any('_scaled_dot_product_' in x for x in operations):raise RuntimeError('SDPA actual backend not identified')
                save(attempt/f"backend_{item['item_id']}_{arm}.json",dict(operations=operations,event=event))
                del value
            # Rotate arm order by block, preventing every arm from having one fixed position.
            for block in range(BLOCKS):
                for arm in ARMS[block:]+ARMS[:block]:
                    path=out/'rows'/f"{item['item_id']}__{arm}__{block}.json"
                    expected=dict(parent_id=item['parent_id'],item_id=item['item_id'],arm=arm,block=block,
                        query_count=264,query_rows_sha256=panel['query_rows_sha256'],query_source_ids=cpu['rows'].tolist(),
                        source_freeze_sha256=freeze['sha256'])
                    expected_rows[str(path)]=expected
                    if path.exists():
                        validate_row(path,expected);continue
                    (value,meta),event=record_event(f"timing_{item['item_id']}_{arm}_{block}",
                        lambda arm=arm:run_operator(panel,arm,timed=False),
                        dict(parent_id=item['parent_id'],item_id=item['item_id'],arm=arm,block=block,
                             query_count=len(panel['rows']),query_rows_sha256=panel['query_rows_sha256']))
                    if not bool(torch.isfinite(value).all()):raise RuntimeError('Nonfinite operator output')
                    measured=value[torch.tensor([0,1,85,170,255,256,263],device=device)].detach().double().cpu()
                    error=measured-targets[arm]
                    meta.pop('component_ms',None)
                    event.update(meta,output_norm=float(torch.linalg.vector_norm(value.float())),
                        query_source_ids=cpu['rows'].tolist(),full_source_length=panel['keys'].shape[1],
                        prefix_cluster_shape=list(panel['indices'].shape),native_GQA_groups=4,
                        small_FP64_query_ids=small['rows'].tolist(),
                        small_BF16_vs_FP64_operator_relative_l2=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(targets[arm])),
                        small_BF16_vs_FP64_max_abs=float(error.abs().max()),
                        numerical_copy_and_comparison_outside_timing=True,
                        timings_are_prototype_only=True,component_execution_times_recorded=False,
                        only_outer_request_synchronization=True)
                    save(path,event);validate_row(path,expected);del value
            del panel,cpu;gc.collect();torch.cuda.empty_cache()
        verify_phase(freeze)
        rows=list((out/'rows').glob('*.json'))
        if len(expected_rows)!=27 or {str(p) for p in rows}!=set(expected_rows):
            raise RuntimeError('Formal call identity/coverage mismatch')
        for path,expected in expected_rows.items():validate_row(path,expected)
        save(out/'status.json',dict(state='complete_attention_only_cost_gate_requires_analysis',formal_calls=27,
            new_QA_calls=0,gpu_model_loads=0,attempt=str(attempt)))
    except Exception:
        failed=True;save(out/'status.json',dict(state='failed_requires_review',traceback=traceback.format_exc(),attempt=str(attempt)));raise
    finally:
        save(attempt/'activity.json',dict(state='failed' if failed else 'complete',
            inclusive_wall_seconds=time.perf_counter()-began,cumulative_cuda_stream_elapsed_ms=gpu_ms,
            previous_attempt_cuda_stream_elapsed_ms=previous_ms,
            unknown_cost=any(x.get('cost_unknown',False) for x in ledger),
            completed_event_count=sum(x['state']=='complete' for x in ledger),model_loads=0,new_QA_calls=0))


def main():
    p=argparse.ArgumentParser();p.add_argument('--captures',required=True);p.add_argument('--output',required=True)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--cpu-gates',action='store_true');mode.add_argument('--run-gpu',action='store_true')
    p.add_argument('--cpu-report');args=p.parse_args();torch.set_num_threads(1)
    if args.cpu_gates:
        result=cpu_gates(args.captures,args.output);print(json.dumps(dict(state=result['state'],checks=len(result['checks']),seconds=result['elapsed_seconds'])))
    else:
        if not args.cpu_report:raise ValueError('--cpu-report is required')
        gpu_run(args.captures,args.output,args.cpu_report)


if __name__=='__main__':main()
