"""Bounded native sequence training and exploratory QA for the gate hypothesis.

Four trained arms share eight exposed FIT parents and 32 updates. Six dev
parents remain exploratory. Controls are staged explicitly; this is not a
competitive-method result or a confirmation experiment.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import time
import traceback

import torch
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, atomic_torch_save, sha256
from scripts.multistream_oracle.oracle import answer_token_ids, build_gold_batch, forward_gold, frozen_decoder
from scripts.research20 import common, data
from scripts.research20.audit_sources import dependency_paths, model_identity
from scripts.idea_sweep.storage import freeze_phase, verify_phase
from scripts.context_substitution.run import other_compute_pids
from .collect_shared_gate import context_for,event
from .shared_gate_native import GateBank,gate_scope

ACTIVE=tuple(range(35))  # Final visual FFN cannot affect any subsequent text prediction.
UPDATES=32
TRAIN_ARMS={
    'local32':('anchor_residual','anchor_residual',32),
    'global32':('global_lowrank','global_lowrank_32',32),
    'global412':('global_lowrank','global_lowrank_412',412),
    'exact_positive32':('exact_residual_positive','exact_residual_positive_init',32),
}
QA_ARMS=('full','dense768','rres','anchor_only','whole_ffn_reuse','split_native_shape_control',
         'local32','global32','global412','exact_positive32','local32_fp32')


def update_work_spent(out):
    total=0.
    for path in (out/'events').glob('*_update_*.json'):
        row=json.loads(path.read_text())
        if 'elapsed_ms' not in row:raise RuntimeError('Unknown interrupted optimization cost; preserve and resolve: '+str(path))
        total+=row['elapsed_ms']/1000
    return total


def build_bank(initializers,key,rank,device,expected_hashes):
    controls=[]
    for li in ACTIVE:
        path=initializers/f'layers/layer_{li:02d}/controls.pt'
        if expected_hashes.get(str(path))!=sha256(path):raise ValueError('Frozen initializer changed')
        row=torch.load(path,map_location='cpu',weights_only=True)
        controls.append(row[key])
    bank=GateBank(4096,12288,rank,36,layer_indices=ACTIVE)
    bank.initialize(controls)
    return bank.to(device)


def checkpoint_save(path,bank,optimizer,rows):
    atomic_torch_save(path,dict(bank=bank.state_dict(),optimizer=optimizer.state_dict(),rows=rows,
        schema='shared_gate_training_checkpoint_v1',arm=path.parent.name,
        protocol_sha256=sha256(path.parents[2]/'protocol.json'),active_layers=list(ACTIVE),
        cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))


def validate_checkpoint(saved,arm,protocol_hash,items):
    if (saved.get('schema'),saved.get('arm'),saved.get('protocol_sha256'),saved.get('active_layers')) != \
       ('shared_gate_training_checkpoint_v1',arm,protocol_hash,list(ACTIVE)):
        raise ValueError('Training checkpoint identity differs')
    rows=saved['rows']
    if len(rows)>UPDATES:raise ValueError('Too many committed updates')
    for step,row in enumerate(rows):
        item=items[step%len(items)]
        if row['step']!=step or row['item_id']!=item['item_id'] or row['parent_id']!=item['parent_id']:
            raise ValueError('Committed cyclic FIT order differs')
        if not row['decoder_no_parameter_grad'] or len(row['per_active_layer_grad_norm'])!=35:
            raise ValueError('Invalid committed gradient audit')
    return rows


def prediction_path(out,phase,arm,item):return out/'predictions'/phase/arm/(item['item_id']+'.json')


def validate_complete_queue(out,items):
    fit=[i for i in items if i['role']=='fit'];dev=[i for i in items if i['role']=='dev']
    expected={(phase,arm,i['item_id']) for phase,arms,roster in (
        ('dev_exploratory',QA_ARMS,dev),('fit_positive_only',('full','exact_positive32'),fit)) for arm in arms for i in roster}
    paths=list((out/'predictions').rglob('*.json'));actual=set()
    by_id={i['item_id']:i for i in items};protocol_hash=sha256(out/'protocol.json')
    for path in paths:
        row=json.loads(path.read_text());phase,arm,item_id=row['phase'],row['arm'],row['item_id']
        validate_qa(row,by_id[item_id],arm,protocol_hash,phase=='fit_positive_only')
        actual.add((phase,arm,item_id))
    if actual!=expected or len(paths)!=len(expected):raise RuntimeError('Native QA queue keys are incomplete, duplicate or unexpected')
    return len(paths)


def train_arm(engine,out,freeze,items,contexts,initializers,arm,expected_hashes):
    mode,key,rank=TRAIN_ARMS[arm]
    bank=build_bank(initializers,key,rank,next(engine.text.parameters()).device,expected_hashes)
    optimizer=torch.optim.AdamW(bank.parameters(),lr=3e-4,weight_decay=0.)
    checkpoint=out/'training'/arm/'checkpoint.pt';rows=[]
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        rows=validate_checkpoint(saved,arm,sha256(out/'protocol.json'),items)
        bank.load_state_dict(saved['bank']);optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
    targets=[answer_token_ids(engine.tok,i['answers'][0],contexts[0]['V'].device,append_eos=True) for i in items]
    def ce_panel(label):
        result=[]
        for item,ctx,target in zip(items,contexts,targets):
            path=out/'training'/arm/'ce'/label/(item['item_id']+'.json')
            if path.exists():result.append(json.loads(path.read_text()));continue
            verify_phase(freeze)
            def run():
                with torch.no_grad(),gate_scope(engine,ctx['prep'],mode,bank,answer_tokens=len(target),active_layers=ACTIVE):
                    batch=build_gold_batch(engine,ctx['prep'],ctx['V'],ctx['DS'],target)
                    logits,loss=forward_gold(engine,batch)
                    per_token=torch.nn.functional.cross_entropy(logits.float(),target,reduction='none')
                    return dict(mean_ce=float(loss),per_target_nll=per_token.cpu().tolist(),target_token_ids=target.cpu().tolist())
            row,ev=event(out,'ce_'+arm+'_'+label+'_'+item['item_id'],run)
            row.update(item_id=item['item_id'],parent_id=item['parent_id'],completed_updates=len(rows),event=ev,fit_only=True)
            atomic_json(path,row,frozen=True);result.append(row)
        return result
    # Initial CE files belong to the initializer. A resume cannot relabel a
    # trained checkpoint as initialization if they were never written.
    if rows and len(list((out/'training'/arm/'ce/initial').glob('*.json')))!=8:
        raise RuntimeError('Resumed arm lacks complete initializer CE panel')
    before=ce_panel('initial')
    while len(rows)<UPDATES and update_work_spent(out)<900:
        verify_phase(freeze)
        if other_compute_pids():raise RuntimeError('Other CUDA compute started; stop own work between updates')
        step=len(rows);index=step%len(items);item,ctx,target=items[index],contexts[index],targets[index]
        torch.cuda.reset_peak_memory_stats()
        def update():
            optimizer.zero_grad(set_to_none=True)
            with gate_scope(engine,ctx['prep'],mode,bank,answer_tokens=len(target),active_layers=ACTIVE):
                with torch.enable_grad(),frozen_decoder(engine,checkpointing=True):
                    batch=build_gold_batch(engine,ctx['prep'],ctx['V'],ctx['DS'],target)
                    _,loss=forward_gold(engine,batch)
                    if not bool(torch.isfinite(loss)):raise FloatingPointError('Nonfinite answer CE')
                    loss.backward()
                    norms=[sum(float(p.grad.float().square().sum()) for p in f.parameters() if p.grad is not None)**.5 for f in bank.factors]
                    if not all(0<=v<float('inf') for v in norms) or not any(v>0 for v in norms):raise RuntimeError('Invalid external factor gradients')
                    total=float(torch.nn.utils.clip_grad_norm_(bank.parameters(),1.))
                    optimizer.step()
                    return dict(step=step,item_id=item['item_id'],parent_id=item['parent_id'],loss=float(loss.detach()),
                        target_token_ids=target.cpu().tolist(),per_active_layer_grad_norm=norms,total_unclipped_grad_norm=total,
                        decoder_no_parameter_grad=all(p.grad is None for p in engine.model.parameters()))
        row,ev=event(out,'update_'+arm+'_'+str(step),update)
        row.update(event=ev,elapsed_ms=ev['elapsed_ms'],peak_allocated_bytes=torch.cuda.max_memory_allocated())
        rows.append(row)
        atomic_json(out/'training'/arm/'updates'/f'{step:03d}_{time.time_ns()}.json',row,frozen=True)
        # Every full FIT pass is an atomic commit. Lost uncommitted updates
        # remain raw orphan rows and their time still consumes the budget.
        if len(rows)%8==0 or len(rows)==UPDATES:checkpoint_save(checkpoint,bank,optimizer,rows)
        atomic_json(out/'status.json',dict(state='training',arm=arm,completed_updates=len(rows),expected=UPDATES,
            cumulative_all_arm_optimization_seconds=update_work_spent(out)))
        print(json.dumps(dict(arm=arm,step=step,loss=row['loss'],elapsed_ms=row['elapsed_ms'])),flush=True)
    if not rows or len(rows)!=UPDATES:
        if rows:checkpoint_save(checkpoint,bank,optimizer,rows)
        atomic_json(out/'training'/arm/'partial.json',dict(completed=len(rows),expected=UPDATES))
        return False
    after=ce_panel('final')
    initial=sum(r['mean_ce'] for r in before)/8;final=sum(r['mean_ce'] for r in after)/8
    atomic_json(out/'training'/arm/'result.json',dict(state='complete',updates=len(rows),expected=UPDATES,
        initial_mean_parent_ce=initial,final_mean_parent_ce=final,relative_fit_ce_reduction=(initial-final)/initial,
        fit_only=True,parameters=sum(p.numel() for p in bank.parameters()),active_layers=list(ACTIVE),
        declared_optimizer='AdamW lr3e-4 weight_decay0 gradclip1; 32 cyclic updates, 8 FIT parents',
        parameter_dtype='torch.float32',gradient_norms_by_layer=[max(r['per_active_layer_grad_norm'][i] for r in rows) for i in range(35)]),frozen=True)
    del bank,optimizer;torch.cuda.empty_cache()
    return True


def load_trained_bank(engine,out,initializers,arm,dtype,expected_hashes,fit_items):
    _,key,rank=TRAIN_ARMS[arm]
    bank=build_bank(initializers,key,rank,next(engine.text.parameters()).device,expected_hashes)
    saved=torch.load(out/'training'/arm/'checkpoint.pt',map_location='cpu',weights_only=True)
    validate_checkpoint(saved,arm,sha256(out/'protocol.json'),fit_items)
    if len(saved['rows'])!=UPDATES:raise RuntimeError('Incomplete training arm cannot be called trained')
    bank.load_state_dict(saved['bank']);return bank.to(dtype=dtype).eval()


def qa_identity(item,arm,protocol_hash,fit):
    return dict(item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
        phase='fit_positive_only' if fit else 'dev_exploratory',arm=arm,protocol_sha256=protocol_hash)


def validate_qa(row,item,arm,protocol_hash,fit):
    if row.get('identity')!=qa_identity(item,arm,protocol_hash,fit):raise ValueError('QA identity differs')
    n=576 if arm=='dense768' else 256 if arm=='rres' else 1024
    if row.get('actual_visual_count')!=n or row.get('ds_lengths')!=[n]*3:raise ValueError('QA visual stream budget differs')
    if row.get('fresh_kv') is not True or row.get('answer_in_selection') is not False or row.get('native_positions') is not True:
        raise ValueError('Native QA interface differs')
    if len(row.get('token_ids',[]))>128 or row.get('fixed_generation_length') is not False:raise ValueError('Generation cap/rule differs')


def durable_qa_event(out,name,fn,identity):
    """An event commits raw output before scoring; recover without another call."""
    prior=list((out/'events').glob('*_'+name+'.json'))
    if prior:
        if len(prior)!=1:raise RuntimeError('Ambiguous orphan QA events; preserve and resolve')
        record=json.loads(prior[0].read_text())
        if record.get('state')!='complete' or 'raw_result' not in record or record['raw_result'].get('identity')!=identity:
            raise RuntimeError('Failed/unknown-cost QA event requires explicit recovery; no silent regeneration')
        return record['raw_result'],{**{k:v for k,v in record.items() if k!='raw_result'},'artifact_path':str(prior[0]),'recovered_without_new_model_call':True}
    path=out/'events'/f'{time.time_ns()}_{name}.json'
    record=dict(name=name,state='running',identity=identity);atomic_json(path,record)
    native.sync();start=time.perf_counter()
    try:
        value=fn();native.sync()
        record.update(state='complete',elapsed_ms=(time.perf_counter()-start)*1000,
            raw_result=json.loads(json.dumps(value,allow_nan=False)))
        atomic_json(path,record)
        return value,{**{k:v for k,v in record.items() if k!='raw_result'},'artifact_path':str(path)}
    except Exception:
        native.sync();record.update(state='failed',elapsed_ms=(time.perf_counter()-start)*1000,traceback=traceback.format_exc())
        atomic_json(path,record);raise


def qa(engine,out,freeze,items,arm,bank=None,*,fit=False):
    mode=TRAIN_ARMS.get(arm.removesuffix('_fp32'),(arm,None,None))[0]
    phase='fit_positive_only' if fit else 'dev_exploratory'
    for item in items:
        path=prediction_path(out,phase,arm,item)
        protocol_hash=sha256(out/'protocol.json')
        if path.exists():validate_qa(json.loads(path.read_text()),item,arm,protocol_hash,fit);continue
        verify_phase(freeze)
        if other_compute_pids():raise RuntimeError('Other CUDA compute started')
        side=768 if arm=='dense768' else 512 if arm=='rres' else 1024
        def run():
            native.sync();started=time.perf_counter()
            ctx=context_for(engine,item) if fit else common.prepare(engine,common.public_item(item),side)
            scope=nullcontext({}) if arm in ('full','dense768','rres') else gate_scope(engine,ctx['prep'],mode,bank,active_layers=ACTIVE)
            with scope as audit:prediction=common.generate_packet(engine,ctx,common.packet(ctx),cap=128)
            prediction['request_to_generation_ready_ms']=(prediction['generation_ready_perf_counter']-started)*1000
            prediction['scope_audit']=audit
            prediction['identity']=qa_identity(item,arm,protocol_hash,fit)
            return prediction
        row,ev=durable_qa_event(out,'qa_'+phase+'_'+arm+'_'+item['item_id'],run,qa_identity(item,arm,protocol_hash,fit))
        validate_qa(row,item,arm,protocol_hash,fit)
        score,detail=data.score(item,row['text'])
        row.update(item_id=item['item_id'],parent_id=item['parent_id'],image_sha256=item['image_sha256'],
            score=score,metric=detail,phase=phase,arm=arm,event=ev,
            cost_classification='graphics_contended_exploratory_request_cost_not_formal_latency',
            cost_scope='cached input features, no preprocessor/encoder' if fit else 'fresh pixels/preprocess/vision/layout/all executed projections/prefill/natural decode to generation-ready; post-output metric/source audit excluded',
            active_approximation_layers=[] if arm in ('full','dense768','rres') else list(ACTIVE),
            factor_dtype=None if bank is None else str(bank.factors[0].A.dtype),confirmation_used=False)
        atomic_json(path,row,frozen=True)
        print(json.dumps(dict(phase=phase,arm=arm,item=item['item_id'],score=score)),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--original-run',required=True);p.add_argument('--collection',required=True)
    p.add_argument('--initializers',required=True);p.add_argument('--output',required=True);p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if not args.execute:raise RuntimeError('Explicit --execute required')
    started=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(20261116)
    original,collection,initializers,out=map(lambda x:Path(x).resolve(),(args.original_run,args.collection,args.initializers,args.output))
    out.mkdir(parents=True,exist_ok=True)
    captures=json.loads((collection/'result.json').read_text());protocol_old=json.loads((collection/'protocol.json').read_text())
    if captures['state']!='complete' or captures['parents']!=14:raise RuntimeError('Complete frozen collection required')
    if protocol_old.get('confirmation_used') is not False or protocol_old['model_identity']!=model_identity():raise ValueError('Collection identity/usage differs')
    items=protocol_old['items'];fit=[i for i in items if i['role']=='fit'];dev=[i for i in items if i['role']=='dev']
    if len(fit)!=8 or len(dev)!=6:raise ValueError('Roster differs')
    controls_paths=[initializers/f'layers/layer_{li:02d}/controls.pt' for li in ACTIVE]
    for path in controls_paths:
        if not path.is_file():raise FileNotFoundError('Missing frozen initializer: '+str(path))
        li=int(path.parent.name.split('_')[-1])
        commit=json.loads((initializers/f'layers/layer_{li:02d}.json').read_text())
        if commit['state']!='complete' or commit['layer']!=li or commit['factor_sha256']!=sha256(path):raise ValueError('Initializer commit differs')
        if commit['fit_parent_ids']!=[i['parent_id'] for i in fit]:raise ValueError('Initializer FIT parent order differs')
    protocol=dict(schema='shared_gate_native_training_v1',items=items,train_arms=TRAIN_ARMS,qa_arms=QA_ARMS,
        updates_per_arm=UPDATES,total_updates=128,dev_calls=66,fit_positive_calls=16,cap=128,
        source_collection=str(collection),collection_result_sha256=sha256(collection/'result.json'),
        initializer_paths={str(path):sha256(path) for path in controls_paths},
        active_layers=list(ACTIVE),final_layer='native in every arm; final visual FFN has no answer-loss path',
        optimizer='AdamW lr3e-4 weight_decay0 clip1; deterministic cyclic FIT order; one seed20261116',
        budget='900 seconds inclusive update work across all arms and attempts, including failed/orphan updates; before-step soft boundary, one-step overrun preserved. Load/cache/CE/QA events separately measured; checkpoint IO and setup included in process wall but not individually timed. Calibration has its own frozen CPU ledger.',
        positive_control='exact native gate plus same rank32 external residual at same 35 locations; same FIT/update budget',
        target='first frozen original human answer alias, complete answer plus tokenizer EOS; train only',
        arithmetic='same-parameter global32 and same-gate-GEMM global412 are separate controls; neither claimed RRR optimum',
        phase_scope='Initial native training/QA screen. All dev repeatedly exposed. Not confirmation or competitive superiority.',
        missing_controls='Random/nonspatial grouping not trained in this phase. CAPA/MWOP strong public competition and fully quiet timing required before any method-success claim.',
        precision='FP32 factors/optimizer in training; BF16 factors for main QA, additional local32 FP32 QA quantization diagnostic',
        cost_classification='contended exploratory E2E requests, not formal competitive timing',
        model_identity=model_identity(),confirmation_used=False)
    atomic_json(out/'protocol.json',protocol,frozen=True)
    cpu_path=original/'audits/round3_shared_gate_training_v1/cpu_final/result.json'
    cpu=json.loads(cpu_path.read_text())
    tested=[Path(__file__).resolve(),Path(__file__).with_name('test_train_shared_gate.py'),
        Path(__file__).with_name('shared_gate_native.py'),Path(__file__).with_name('shared_gate.py')]
    if cpu.get('exit_code')!=0 or cpu.get('gpu_visible_devices')!='':raise RuntimeError('Matching CPU gates required')
    if any(cpu['source_sha256'].get(str(p))!=sha256(p) for p in tested):raise RuntimeError('CPU source identity differs')
    own=[Path(__file__).resolve(),Path(__file__).with_name('shared_gate_native.py'),Path(__file__).with_name('shared_gate.py')]
    sources=sorted(set(dependency_paths()+own+tested+[cpu_path,out/'protocol.json',collection/'protocol.json',collection/'result.json']))
    initial=freeze_phase(out,'initial',sources,dict(model_identity=protocol['model_identity']));verify_phase(initial)
    if (out/'freeze_loaded.json').exists():verify_phase(json.loads((out/'freeze_loaded.json').read_text()))
    if (out/'result.json').exists():
        result=json.loads((out/'result.json').read_text())
        if result['state']=='complete':
            validate_complete_queue(out,items)
            atomic_json(out/'status.json',dict(state='complete',resumed_without_model=True));return
    if update_work_spent(out)>=900 and any(not (out/'training'/arm/'result.json').exists() for arm in TRAIN_ARMS):
        atomic_json(out/'status.json',dict(state='optimization_budget_exhausted_partial',resumed_without_model=True));return
    if other_compute_pids():raise RuntimeError('Other CUDA compute present')
    attempt=out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True)
    atomic_json(attempt/'start.json',dict(state='running'))
    atomic_json(out/'status.json',dict(state='loading'))
    try:
        engine,load=event(out,'load_engine',native.load_engine)
        versions=tuple(p._version for p in engine.model.parameters())
        loaded=freeze_phase(out,'loaded',sorted(set(sources+dependency_paths())),dict(model_identity=protocol['model_identity']));verify_phase(loaded)
        for path,digest in loaded['files'].items():
            target=out/'sources'/digest/Path(path).name
            if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
            if sha256(target)!=digest:raise ValueError('Source snapshot mismatch')
        contexts=[]
        for item in fit:
            ctx,ev=event(out,'fit_cache_'+item['item_id'],lambda item=item:context_for(engine,item));contexts.append(ctx)
        for arm in TRAIN_ARMS:
            if not train_arm(engine,out,loaded,fit,contexts,initializers,arm,protocol['initializer_paths']):
                atomic_json(out/'status.json',dict(state='optimization_budget_exhausted_partial',arm=arm))
                atomic_json(attempt/'end.json',dict(state='partial',process_wall_seconds=time.perf_counter()-started));return
        for arm in QA_ARMS:
            if arm.removesuffix('_fp32') in TRAIN_ARMS:
                dtype=torch.float32 if arm.endswith('_fp32') else torch.bfloat16
                bank=load_trained_bank(engine,out,initializers,arm.removesuffix('_fp32'),dtype,protocol['initializer_paths'],fit)
            else:bank=None
            qa(engine,out,loaded,dev,arm,bank)
            if arm in ('full','exact_positive32'):qa(engine,out,loaded,fit,arm,bank,fit=True)
            if bank is not None:del bank;torch.cuda.empty_cache()
        verify_phase(loaded)
        if tuple(p._version for p in engine.model.parameters())!=versions:raise RuntimeError('Frozen parameter tensor version changed')
        if validate_complete_queue(out,items)!=82:raise RuntimeError('Unexpected queue size')
        atomic_json(out/'result.json',dict(state='complete',training_arms=4,updates_per_arm=UPDATES,
            dev_qa_calls=66,fit_positive_qa_calls=16,total_qa_calls=82,dev_parents=6,fit_parents=8,
            model_success=False,confirmation_calls=0,optimization_seconds=update_work_spent(out),
            load_ms=load['elapsed_ms'],process_wall_seconds=time.perf_counter()-started,
            frozen_parameter_tensor_versions_unchanged=True,missing_controls=protocol['missing_controls']),frozen=True)
        atomic_json(out/'status.json',dict(state='complete',total_qa_calls=82))
        atomic_json(attempt/'end.json',dict(state='complete',process_wall_seconds=time.perf_counter()-started))
    except Exception:
        atomic_json(attempt/'failure.json',dict(state='failed_preserved',process_wall_seconds=time.perf_counter()-started,traceback=traceback.format_exc()))
        atomic_json(out/'status.json',dict(state='failed_preserved',attempt=str(attempt)));raise


if __name__=='__main__':main()
