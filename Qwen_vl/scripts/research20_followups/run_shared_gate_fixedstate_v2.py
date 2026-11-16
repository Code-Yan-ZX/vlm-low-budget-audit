"""Resumable CPU-only real-capture calibration; no full model/GPU load."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback

PROCESS_START = time.perf_counter()
import torch
from safetensors import safe_open
import safetensors.torch  # preload the CPU tensor loader before source freezing
from scripts.research20_followups.shared_gate_fixedstate import calibrate_controls, evaluate_controls


def now(): return datetime.now(timezone.utc).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(json.loads(json.dumps(value,allow_nan=False)),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    with temp.open('wb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def stat(path):
    s=Path(path).stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns)


def verify_files(files):
    for path,digest in files.items():
        if not Path(path).is_file() or sha(path)!=digest: raise RuntimeError('Frozen source changed: '+path)


def verify_model(identity):
    verify_files(identity['model_metadata_sha256'])
    for path,expected in identity['model_weight_stat'].items():
        if stat(path)!=expected: raise RuntimeError('Original model shard stat changed: '+path)


def discover_weights(index, layers):
    result={i:{} for i in layers}
    pattern=re.compile(r'^(.*)\.layers\.(\d+)\.mlp\.(gate_proj|down_proj)\.weight$')
    for key,shard in index['weight_map'].items():
        match=pattern.match(key)
        if match and int(match.group(2)) in result:
            li=int(match.group(2));which=match.group(3)
            if which in result[li]:raise RuntimeError('Ambiguous native weight key')
            result[li][which]=dict(key=key,shard=shard,prefix=match.group(1))
    if any(set(v)!={'gate_proj','down_proj'} for v in result.values()):
        raise RuntimeError('Missing native gate/down key in actual index')
    if len({r['prefix'] for v in result.values() for r in v.values()})!=1:
        raise RuntimeError('Weights do not describe one consistent native text stack')
    return result


def prior_attempt_cost(out):
    total=0.
    for path in (out/'attempts').glob('*.json'):
        row=json.loads(path.read_text())
        if row['state']=='running' or 'elapsed_seconds' not in row:
            raise RuntimeError('Unclosed attempt has unknown cost; resolve before resume: '+str(path))
        if row['elapsed_seconds']<0:raise ValueError('Invalid prior cost')
        total+=row['elapsed_seconds']
    return total


CONTROL_NAMES={'native','anchor_only','anchor_residual','exact_residual_positive_init',
               'sameM_fitted_constant_bias','global_lowrank_32','global_lowrank_412',
               'global_postlinear_bias_32','global_postlinear_bias_412'}


def validate_layer_commit(path, layer, freeze_sha, expected_devs=None):
    row=json.loads(Path(path).read_text())
    if row.get('state')!='complete' or row.get('layer')!=layer or row.get('freeze_sha256')!=freeze_sha:
        raise RuntimeError('Invalid layer commit identity: '+str(path))
    if sha(row['factor_path'])!=row['factor_sha256']:raise RuntimeError('Factor payload changed')
    if len(row.get('dev_reports',[]))!=6 or len({r['parent_id'] for r in row['dev_reports']})!=6:
        raise RuntimeError('Incomplete dev-parent coverage')
    if not 0<row['elapsed_seconds']<float('inf'):raise RuntimeError('Invalid layer elapsed time')
    if expected_devs is not None:
        if {r['parent_id'] for r in row['dev_reports']}!=set(expected_devs):
            raise RuntimeError('Dev parent identities differ from frozen roster')
        for report in row['dev_reports']:
            source=expected_devs[report['parent_id']]
            for key in ('item_id','image_sha256'):
                if report.get(key)!=source[key]:raise RuntimeError('Dev report identity differs')
            if report.get('source_capture_sha256')!=source['sha256'] or report.get('rows')!=64:
                raise RuntimeError('Dev report source/sample count differs')
            if set(report.get('controls',{}))!=CONTROL_NAMES:raise RuntimeError('Missing diagnostic control')
            for c in report['controls'].values():
                for name in ('gate_vs_native','FFN_vs_native_FP32','FFN_vs_captured_native_BF16'):
                    if not math.isfinite(c[name]['relative_l2']) or c[name]['rows']!=64:
                        raise RuntimeError('Invalid diagnostic metric')
    return row


def json_metadata(value):
    """Large factors stay in Torch. Calibration metadata is strictly JSON."""
    if isinstance(value,torch.Tensor):
        return dict(tensor_stored_in_factor_artifact=True,shape=list(value.shape),dtype=str(value.dtype),
                    l2_norm=float(value.double().norm()))
    if isinstance(value,dict):return {k:json_metadata(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_metadata(v) for v in value]
    return value


def load_collection(collection):
    result=json.loads((collection/'result.json').read_text())
    protocol=json.loads((collection/'protocol.json').read_text())
    if result.get('state')!='complete' or result.get('parents')!=14 or result.get('unclosed_event_names'):
        raise RuntimeError('Collector must finish all14 parents with closed acquisition events')
    if result.get('fit_prefills')!=8 or result.get('native_full_qa_calls')!=6:
        raise RuntimeError('Unexpected collection phase coverage')
    if protocol.get('answer_conditioned_collection') is not False or protocol.get('confirmation_used') is not False:
        raise RuntimeError('Forbidden answer-conditioned/confirmation capture')
    rows=result['rows']
    if len(rows)!=14 or len({r['parent_id'] for r in rows})!=14 or len({r['image_sha256'] for r in rows})!=14:
        raise RuntimeError('Capture parents/image bytes are not distinct')
    items={i['item_id']:i for i in protocol['items']}
    if set(items)!={r['item_id'] for r in rows}:raise RuntimeError('Frozen roster differs from results')
    if sorted(r['role'] for r in rows)!=['dev']*6+['fit']*8:raise RuntimeError('Incorrect FIT/dev split')
    for row in rows:
        for key in ('item_id','parent_id','image_sha256','role'):
            if row[key]!=items[row['item_id']][key]:raise RuntimeError('Capture identity mismatch: '+key)
        if sha(row['path'])!=row['sha256']:raise RuntimeError('Raw capture SHA mismatch')
    for name in ('freeze_initial.json','freeze_loaded.json'):
        verify_files(json.loads((collection/name).read_text())['files'])
    verify_model(protocol['model_identity'])
    return rows,protocol


def loaded_sources():
    paths={Path(__file__).resolve(),Path(__file__).with_name('test_run_shared_gate_fixedstate_v2.py').resolve(),
           Path(__file__).with_name('shared_gate_fixedstate.py').resolve(),
           Path(__file__).with_name('test_shared_gate_fixedstate.py').resolve()}
    for module in list(sys.modules.values()):
        name=getattr(module,'__file__',None)
        if name and Path(name).suffix=='.py' and Path(name).is_file():paths.add(Path(name).resolve())
    return paths


def verify_runtime_sources(freeze):
    extra={str(p) for p in loaded_sources()}-set(freeze['source_files'])
    if extra:raise RuntimeError('Loaded Python dependencies absent from freeze: '+str(sorted(extra)))
    verify_files(freeze['source_files'])


def validate_payload(row,payload):
    for key in ('item_id','parent_id','role'):
        if payload[key]!=row[key]:raise RuntimeError('Tensor payload identity mismatch')
    if set(payload['layers'])!=set(range(36)):raise RuntimeError('Incomplete36-layer capture')
    selected,anchors=payload['source_query_rows'],payload['source_anchor_rows']
    start=row['input_identity']['img_start']
    if len(selected)!=64 or len(anchors)!=64 or len(set(selected))!=64:raise RuntimeError('Wrong sampled panel')
    if any(not (start<=a<q<start+1024) or a!=start+((q-start)//8)*8 for q,a in zip(selected,anchors)):
        raise RuntimeError('Invalid causal-anchor source indices')
    shapes={'x':(64,4096),'xa':(64,4096),'g':(64,12288),'ga':(64,12288),'u':(64,12288),'y':(64,4096)}
    for li,values in payload['layers'].items():
        if set(values)!=set(shapes):raise RuntimeError('Missing captured branch')
        for key,shape in shapes.items():
            if tuple(values[key].shape)!=shape or values[key].device.type!='cpu' or values[key].dtype!=torch.bfloat16:
                raise RuntimeError(f'Captured native dtype/shape differs: layer{li}/{key}')


def main():
    p=argparse.ArgumentParser();p.add_argument('--collection',required=True);p.add_argument('--output',required=True)
    p.add_argument('--predecessor-output');p.add_argument('--stage',choices=('probe','all'),default='probe');p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if not args.execute:raise RuntimeError('Explicit --execute required')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CPU-only execution requires CUDA_VISIBLE_DEVICES empty')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    collection,out=Path(args.collection).resolve(),Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    predecessor=Path(args.predecessor_output).resolve() if args.predecessor_output else None
    if predecessor==out:raise RuntimeError('Predecessor must be a separate preserved output')
    predecessor_cost=prior_attempt_cost(predecessor) if predecessor else 0.
    predecessor_files=([predecessor/'freeze.json']+sorted((predecessor/'attempts').glob('*.json'))) if predecessor else []
    prior=prior_attempt_cost(out)+predecessor_cost
    attempt_path=out/'attempts'/f'{time.time_ns()}.json'
    attempt=dict(state='running',utc=now(),stage=args.stage,prior_recorded_attempt_seconds=prior,
                 predecessor_output=str(predecessor) if predecessor else None,predecessor_process_seconds=predecessor_cost,
                 cost_scope='inclusive process time from before torch import; includes setup, fitting, evaluation, serialization and failure. Layer timings overlap this value.')
    atomic_json(attempt_path,attempt)
    try:
        rows,protocol=load_collection(collection)
        model=Path(protocol['model_identity']['model_path'])
        config=json.loads((model/'config.json').read_text())['text_config']
        if (config['hidden_size'],config['intermediate_size'],config['num_hidden_layers'])!=(4096,12288,36):
            raise RuntimeError('Unexpected original text configuration')
        weight_map=discover_weights(json.loads((model/'model.safetensors.index.json').read_text()),range(36))
        raw_stats={r['path']:stat(r['path']) for r in rows}
        payloads={}
        for row in rows:
            payload=torch.load(row['path'],map_location='cpu',weights_only=True,mmap=True)
            validate_payload(row,payload);payloads[row['item_id']]=payload
        # Prime these CPU library paths before freezing the actual loaded closure.
        torch.linalg.svd(torch.eye(2,dtype=torch.float64),full_matrices=False)
        torch.linalg.solve(torch.eye(2,dtype=torch.float64),torch.ones(2,1,dtype=torch.float64))
        entry=weight_map[0]['gate_proj']
        with safe_open(model/entry['shard'],framework='pt',device='cpu') as f:
            if tuple(f.get_slice(entry['key']).get_shape())!=(12288,4096):
                raise RuntimeError('Native gate safetensor shape mismatch')
        dependencies=loaded_sources()|set(predecessor_files)|{collection/n for n in ('protocol.json','result.json','freeze_initial.json','freeze_loaded.json')}
        frozen_files={str(path):sha(path) for path in sorted(dependencies)}
        freeze=dict(schema='shared_gate_fixedstate_v2',source_files=frozen_files,
            raw_capture_sha256={r['path']:r['sha256'] for r in rows},raw_capture_stat=raw_stats,
            model_identity=protocol['model_identity'],weight_map=weight_map,
            predecessor=dict(output=str(predecessor) if predecessor else None,process_seconds=predecessor_cost,
                purpose='Preserved v1 completed2 cost-probe layers and failed resume; repeated0/7 are software recovery validation, not new scientific samples.'),
            config=dict(method_rank=32,global_ranks=[32,412],ridge_scale=1e-4,fit_parents=8,dev_parents=6,
                        source_layers=list(range(36)),probe_layers=[0,7],soft_cumulative_budget_seconds=600,
                        threads=2,interop_threads=1,torch=str(torch.__version__),safetensors=importlib.metadata.version('safetensors'),
                        sampling='64 fixed NONANCHOR rows per parent/layer, not all1024 rows',
                        precision='FP64 calibration; FP32 factors and fixed-state gate/readout; separate native BF16 discrepancy',
                        weight_binary_boundary='original shard size+mtime_ns and metadata SHA; original full weight bytes not rehashed',
                        continuation='Probe layers0/7 first; extrapolate cost only. No quality-adaptive layer/parent selection.'))
        freeze_path=out/'freeze.json'
        if freeze_path.exists():
            previous=json.loads(freeze_path.read_text())
            if canonical(previous)!=canonical(freeze):raise RuntimeError('Resume source/data/model/config freeze differs')
        else:
            atomic_json(freeze_path,freeze)
            for source,digest in frozen_files.items():
                target=out/'sources'/digest/Path(source).name;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,target)
                if sha(target)!=digest:raise RuntimeError('Source snapshot mismatch')
        freeze_sha=sha(freeze_path)
        order=[0,7]+[i for i in range(36) if i not in (0,7)]
        selected=order[:2] if args.stage=='probe' else order
        expected_devs={r['parent_id']:r for r in rows if r['role']=='dev'}
        existing=[]
        for layer in range(36):
            path=out/'layers'/f'layer_{layer:02d}.json'
            if path.exists():existing.append(validate_layer_commit(path,layer,freeze_sha,expected_devs))
        if args.stage=='all':
            probes=[r for r in existing if r['layer'] in (0,7)]
            if len(probes)!=2:raise RuntimeError('Both predeclared cost-probe layers must complete first')
            predicted=prior+time.perf_counter()-PROCESS_START+max(r['elapsed_seconds'] for r in probes)*(36-len(existing))
            decision=dict(state='continue_all_layers' if predicted<=600 else 'stop_cost_budget_partial',
                          predicted_cumulative_seconds=predicted,observed_max_probe_layer_seconds=max(r['elapsed_seconds'] for r in probes),
                          decision_inputs='timing only; no operator quality inspected',budget_seconds=600,
                          limitation='Two-layer measured maximum is a heuristic, not an upper bound; outer source checks/final hashes and layer variation may add cost. Cumulative soft-budget guard remains active.')
            atomic_json(out/f'cost_decision_{time.time_ns()}.json',decision)
            if predicted>600:
                selected=[]
        for li in selected:
            layer_path=out/'layers'/f'layer_{li:02d}.json'
            if layer_path.exists():continue
            spent=prior+time.perf_counter()-PROCESS_START
            if spent>=600:break
            verify_runtime_sources(freeze);verify_model(freeze['model_identity'])
            if any(stat(path)!=expected for path,expected in raw_stats.items()):raise RuntimeError('Capture file stat changed')
            event_path=out/'events'/f'{time.time_ns()}_layer_{li:02d}.json'
            ev=dict(state='running',layer=li,utc=now(),spent_before_seconds=spent);atomic_json(event_path,ev)
            layer_start=time.perf_counter()
            try:
                weights={}
                for name,entry in weight_map[li].items():
                    with safe_open(model/entry['shard'],framework='pt',device='cpu') as f:
                        weights[name]=f.get_tensor(entry['key'])
                if weights['gate_proj'].shape!=(12288,4096) or weights['down_proj'].shape!=(4096,12288):
                    raise RuntimeError('Actual safetensor shape differs from expected native matrix')
                fit={k:torch.cat([payloads[r['item_id']]['layers'][li][k] for r in rows if r['role']=='fit']) for k in ('x','xa','g','ga')}
                init_start=time.perf_counter()
                controls=calibrate_controls(fit,weights['gate_proj'],32,(32,412),1e-4)
                initialization_seconds=time.perf_counter()-init_start
                reports=[];eval_start=time.perf_counter()
                for row in rows:
                    if row['role']!='dev':continue
                    report=evaluate_controls(payloads[row['item_id']]['layers'][li],controls,weights['down_proj'])
                    report.update(item_id=row['item_id'],parent_id=row['parent_id'],image_sha256=row['image_sha256'],
                        source_capture_path=row['path'],source_capture_sha256=row['sha256'],
                        source_query_rows=payloads[row['item_id']]['source_query_rows'],
                        source_anchor_rows=payloads[row['item_id']]['source_anchor_rows'])
                    reports.append(report)
                evaluation_seconds=time.perf_counter()-eval_start
                factor_path=out/'layers'/f'layer_{li:02d}'/'controls.pt'
                if factor_path.exists():
                    orphan=out/'orphans'/f'layer_{li:02d}_{time.time_ns()}_controls.pt'
                    orphan.parent.mkdir(parents=True,exist_ok=True);os.replace(factor_path,orphan)
                atomic_torch(factor_path,controls)
                verify_runtime_sources(freeze);verify_model(freeze['model_identity'])
                row=dict(state='complete',layer=li,freeze_sha256=freeze_sha,
                    factor_path=str(factor_path),factor_sha256=sha(factor_path),factor_bytes=factor_path.stat().st_size,
                    fit_parent_ids=[r['parent_id'] for r in rows if r['role']=='fit'],fit_rows=512,
                    fit_capture_sha256={r['parent_id']:r['sha256'] for r in rows if r['role']=='fit'},
                    native_weight_keys=weight_map[li],calibration_metadata={k:json_metadata(v.get('metadata',{})) for k,v in controls.items()},
                    dev_reports=reports,initialization_seconds=initialization_seconds,evaluation_seconds=evaluation_seconds,
                    elapsed_seconds=time.perf_counter()-layer_start,scope='fixed-state NONANCHOR operator diagnostic; no compressed-model QA')
                atomic_json(layer_path,row)
                ev.update(state='complete',elapsed_seconds=time.perf_counter()-layer_start,commit_sha256=sha(layer_path))
                atomic_json(event_path,ev)
                atomic_json(out/'status.json',dict(state='running',completed_layers=len(list((out/'layers').glob('layer_*.json'))),last_layer=li,
                    cumulative_attempt_seconds=prior+time.perf_counter()-PROCESS_START))
                print(json.dumps(dict(layer=li,elapsed_seconds=ev['elapsed_seconds'],initialization_seconds=initialization_seconds,evaluation_seconds=evaluation_seconds)),flush=True)
                del fit,controls,reports,weights
            except Exception:
                ev.update(state='failed',elapsed_seconds=time.perf_counter()-layer_start,traceback=traceback.format_exc())
                atomic_json(event_path,ev);raise
        committed=[validate_layer_commit(path,int(path.stem.split('_')[1]),freeze_sha,expected_devs) for path in sorted((out/'layers').glob('layer_*.json'))]
        expected_paths={f'layer_{i:02d}.json' for i in range(36)}
        if any(Path(row['factor_path'])!=out/'layers'/f"layer_{row['layer']:02d}"/'controls.pt' for row in committed):raise RuntimeError('Unexpected factor naming')
        if {p.name for p in (out/'layers').glob('layer_*.json')}-expected_paths:raise RuntimeError('Unexpected layer commits')
        verify_runtime_sources(freeze);verify_model(freeze['model_identity'])
        verify_files(freeze['raw_capture_sha256'])
        complete=len(committed)==36
        state='complete' if complete else ('probe_complete_partial' if args.stage=='probe' and {r['layer'] for r in committed}>={0,7} else 'budget_exhausted_partial')
        summary=dict(state=state,completed_layers=len(committed),expected_layers=36,
            evaluated_dev_parent_layers=6*len(committed),expected_dev_parent_layers=216,
            completed_layer_ids=[r['layer'] for r in committed],freeze_sha256=freeze_sha,
            layer_payload_sha256={str(out/'layers'/f"layer_{r['layer']:02d}.json"):sha(out/'layers'/f"layer_{r['layer']:02d}.json") for r in committed},
            current_attempt_seconds=time.perf_counter()-PROCESS_START,cumulative_attempt_seconds=prior+time.perf_counter()-PROCESS_START,
            predecessor_process_seconds=predecessor_cost,soft_budget_seconds=600,budget_overshoot_seconds=max(0.,prior+time.perf_counter()-PROCESS_START-600),
            GPU_calls=0,native_QA_calls=0,confirmation_parents=0,
            warnings=['64 sampled nonanchor rows per parent; correlated rows/layers are not independent images.',
                      'PCA/ridge is an initializer, not optimal RRR/SFT; native BF16 gap is not subtracted.',
                      'Layer35 visual FFN output has no subsequent attention/readout consumer in native generation; its error is an operator diagnostic, not answer-CE-causal.',
                      'Whole-FFN reuse and actual native generation remain subsequent controls.'])
        result_path=out/'result.json'
        if complete and result_path.exists():
            old=json.loads(result_path.read_text())
            if old.get('state')!='complete' or old.get('freeze_sha256')!=freeze_sha:
                raise RuntimeError('Existing final result is inconsistent')
            atomic_json(out/f'completed_resume_{time.time_ns()}.json',summary)
        else:
            atomic_json(result_path if complete else out/f'partial_{time.time_ns()}.json',summary)
        atomic_json(out/'status.json',summary)
        attempt.update(state=state,elapsed_seconds=time.perf_counter()-PROCESS_START)
        atomic_json(attempt_path,attempt)
        print(json.dumps({k:v for k,v in summary.items() if k!='layer_payload_sha256'}),flush=True)
    except Exception:
        attempt.update(state='failed',elapsed_seconds=time.perf_counter()-PROCESS_START,traceback=traceback.format_exc())
        atomic_json(attempt_path,attempt);atomic_json(out/'status.json',attempt);raise


if __name__=='__main__':main()
