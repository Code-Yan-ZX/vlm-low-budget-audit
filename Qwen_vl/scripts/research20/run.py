"""Resumable, per-request research screen. Failed runs are never successes."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback

import torch
from scripts.idea_sweep.storage import Store,freeze_phase,verify_phase
from scripts.paired_pruning.artifacts import atomic_json,sha256
from scripts.paired_pruning import runtime as native
from scripts.context_substitution.run import wait_gpu,other_compute_pids
from . import common,data,execution,decoder,catalog

QWEN=Path(__file__).resolve().parents[2]


def snapshot(run,phase):
    from .audit_sources import model_identity,dependency_paths
    current_model=model_identity()
    target=run/f'freeze_{phase}.json'
    if target.exists():
        frozen=json.loads(target.read_text());verify_phase(frozen)
        if frozen.get('model_identity')!=current_model:raise ValueError('Frozen/current model or environment differs')
        return frozen
    import transformers
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    paths=list(Path(__file__).parent.glob('*.py'))
    # Report/history tools do not change inference but retain their initial code.
    paths=[p for p in paths if p.name not in ('report.py','history.py')]
    paths+=native.source_paths()
    paths+=dependency_paths()
    paths+=list((QWEN.parent/'docs').glob('research20_*.md'))
    paths.append(QWEN.parent/'docs/project_handoff.md')
    for directory in ('scripts/idea_sweep','scripts/context_substitution','scripts/student_broad','model/baselines'):
        paths+=list((QWEN/directory).glob('*.py'))
    paths+=[QWEN/'VLMEvalKit/vlmeval/smp/misc.py',Path(modeling_qwen3_vl.__file__),
            Path(transformers.__file__).parent/'cache_utils.py',Path(transformers.__file__).parent/'masking_utils.py',run/'manifest.json']
    paths+=[QWEN/f'outputs/paired_pruning/run_20261111/checkpoints/bag_rank__seed_{s}.pt' for s in (11,23,37)]
    if (run/'resource_plan.json').exists():paths.append(run/'resource_plan.json')
    if (run/'transport').exists():paths+=list((run/'transport').glob('seed_*.pt'))
    paths=[p for p in set(paths) if p.exists()]
    frozen=freeze_phase(run,phase,paths,dict(arms=catalog.ARMS,ideas=catalog.IDEAS,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        git_branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        torch=torch.__version__,transformers=transformers.__version__,python=__import__('sys').version,
        phase=phase,answer_free_inference=True,confirmation_used=False,model_identity=current_model))
    archive=run/'source_snapshots'/phase
    for p in paths:
        if p.suffix not in ('.py','.sh','.md','.json'):continue
        dest=archive/str(p.resolve()).lstrip('/');dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    return frozen


def status(run,phase,store,**extra):
    atomic_json(run/'status.json',dict(pid=os.getpid(),phase=phase,time=datetime.now(timezone.utc).isoformat(),
        rows=store.db.execute('SELECT COUNT(*) FROM calls').fetchone()[0],
        phase_rows=store.db.execute('SELECT COUNT(*) FROM calls WHERE phase=?',(phase,)).fetchone()[0],**extra))


def exclusive(run):
    while True:
        others=other_compute_pids()
        if not others:return
        atomic_json(run/'resource_wait.json',dict(time=time.time(),other_compute=others,own_pid=os.getpid()))
        print(json.dumps(dict(status='waiting_for_other_compute',pids=others)),flush=True)
        time.sleep(20)


def request(engine,item,a,run,store,phase,cap,block=0,context=None,fixed=False):
    name=a['name']
    if store.has(phase,item['item_id'],name,cap,block):return None
    if phase in ('screen','bundle') and name in ('i01_source','i10_harddrop'):
        source='i10_harddrop' if name=='i01_source' else 'i01_source'
        previous=store.db.execute('SELECT payload FROM calls WHERE phase=? AND item=? AND arm=? AND cap=? AND block=?',
                                 (phase,item['item_id'],source,cap,block)).fetchone()
        if previous:
            row=json.loads(previous[0]);row.update(arm_config=a,quality_alias_of=source,
                alias_source_payload_sha256=hashlib.sha256(previous[0].encode()).hexdigest(),
                newly_executed_model_calls=0,elapsed_ms=0.,wall_seconds_including_audit=0.,
                stages_ms={},fresh_request=False,quality_context_cache_used=True,
                cost_scope='QA alias: exact same prepare_packed(source) computation; no new model call and no cost sample')
            store.put(phase,item['item_id'],name,row,cap,block);return row
    if phase in ('timing','warmup'):decoder.clear_prefix_cache(engine)
    exclusive(run);before=other_compute_pids();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    try:
        result=execution.run(engine,common.public_item(item),a,cap,fixed,context,run/'transport')
        peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        after=other_compute_pids()
        score,details=data.score(item,result['text']) if not fixed else (None,{})
        row=dict(dataset=item['dataset'],item_id=item['item_id'],parent_id=item['parent_id'],
            image_sha256=item['image_sha256'],score=score,score_details=details,status='complete',newly_executed_model_calls=1,
            **result,peak_allocated_bytes=peak,peak_reserved_bytes=reserved,
            other_compute_before=before,other_compute_after=after,contaminated=bool(before or after),
            wall_seconds_including_audit=time.perf_counter()-started,completed_utc=datetime.now(timezone.utc).isoformat())
        if phase in ('timing','warmup') and row['contaminated']:
            failed=run/'contaminated_timings';failed.mkdir(exist_ok=True)
            atomic_json(failed/f'{time.time_ns()}.json',dict(phase=phase,arm=name,cap=cap,block=block,**row))
            return request(engine,item,a,run,store,phase,cap,block,None,fixed)
        store.put(phase,item['item_id'],name,row,cap,block)
        print(json.dumps(dict(phase=phase,item=item['item_id'],arm=name,cap=cap,score=score,
                              seconds=row['elapsed_ms']/1000,status='complete')),flush=True)
        return row
    except Exception:
        error=dict(phase=phase,item_id=item['item_id'],arm=name,cap=cap,block=block,
                   traceback=traceback.format_exc(),seconds=time.perf_counter()-started,time=time.time())
        path=run/'failures';path.mkdir(exist_ok=True);atomic_json(path/f'{time.time_ns()}_{name}.json',error)
        print(json.dumps(dict(phase=phase,item=item['item_id'],arm=name,status='failed',error=error['traceback'])),flush=True)
        torch.cuda.empty_cache()
        # Leave the missing result absent. A repair/new frozen attempt is required.
        return error


def gates(engine,manifest,run):
    from .gpu_gates import freeze_numerical_gate
    rows=[]
    for domain in ('DocVQA_TRAIN','TextVQA_TRAIN','InfoVQA_TRAIN'):
        item=manifest['datasets'][domain]['dev'][0];ctx=common.prepare(engine,common.public_item(item))
        for baseline in ('full','uniform'):
            a=catalog.ARMS[baseline];p=execution.select(engine,ctx,a)
            expected=native.generate(engine,ctx,p['keep'],max_tokens=16,ignore_eos=True)
            actual=common.generate_packet(engine,ctx,p,16,True)
            rows.append(dict(dataset=domain,check=baseline,passed=expected['token_ids']==actual['token_ids'],
                             expected=expected['token_ids'],actual=actual['token_ids']))
        # Custom hooks must agree on their exact identity/control contracts.
        for idea in (4,10):
            a=dict(catalog.ARMS[f'i{idea:02d}_candidate'],variant='full')
            actual=execution.run(engine,common.public_item(item),a,16,True)
            expected=common.generate_packet(engine,ctx,common.packet(ctx),16,True)
            rows.append(dict(dataset=domain,check=f'i{idea:02d}_full',passed=actual['token_ids']==expected['token_ids'],
                             expected=expected['token_ids'],actual=actual['token_ids']))
        for main,control in [('i15_method','i15_compute_control'),('i17_method','i17_dynamic')]:
            configs=[dict(catalog.ARMS[n],debug_selection_identity=(n=='i17_method')) for n in (main,control)]
            outputs=[execution.run(engine,common.public_item(item),a,16,True,ctx) for a in configs]
            strict=outputs[0]['token_ids']==outputs[1]['token_ids']
            def natural_prefix(tokens):
                return tokens[:next((i for i,t in enumerate(tokens) if t in engine.eos_ids),len(tokens))]
            natural=natural_prefix(outputs[0]['token_ids'])==natural_prefix(outputs[1]['token_ids'])
            rows.append(dict(dataset=domain,check=main+'_identity',passed=natural if main=='i15_method' else strict,
                             strict_fixed_tokens_equal=strict,natural_prefix_equal=natural,
                             criterion='natural prefix identity; post-EOS forced-cost continuation is diagnostic' if main=='i15_method' else 'all fixed tokens identity',
                             expected=outputs[1]['token_ids'],actual=outputs[0]['token_ids'],
                             audits=[x.get('audit') for x in outputs]))
            if main=='i17_method':
                audit=outputs[0]['audit']
                rows.append(dict(dataset=domain,check='i17_every_head_selection',
                    passed=audit.get('debug_selection_mismatches')==0 and audit.get('debug_selection_checks',0)>0,
                    checks=audit.get('debug_selection_checks'),mismatches=audit.get('debug_selection_mismatches')))
        numeric=freeze_numerical_gate(engine,ctx,cap=16)
        rows.append(dict(dataset=domain,check='i15_shared_path_numerical',passed=numeric['gate_pass'],details=numeric))
        atomic_json(run/'native_gates.json',dict(rows=rows,complete=False))
    result=dict(rows=rows,complete=True,passed=all(r['passed'] for r in rows))
    atomic_json(run/'native_gates.json',result);return result


def quality_pair(engine,item,names,ctx,run,store,phase,cap):
    from .parallel_quality import execute_pair
    exclusive(run);before=other_compute_pids()
    group=execute_pair(engine,ctx,common.public_item(item),[catalog.ARMS[n] for n in names],cap,run/'transport')
    after=other_compute_pids();folder=run/'parallel_workloads';folder.mkdir(exist_ok=True)
    resource={k:v for k,v in group.items() if k!='outcomes'}
    atomic_json(folder/f'{group["pair_id"]}.json',dict(resource,phase=phase,item_id=item['item_id'],
        arms=names,other_compute_before=before,other_compute_after=after))
    for outcome in group['outcomes']:
        name=outcome['arm']
        if outcome['status']!='complete':
            folder=run/'failures';folder.mkdir(exist_ok=True)
            atomic_json(folder/f'{time.time_ns()}_{name}.json',dict(outcome,phase=phase,item_id=item['item_id']))
            continue
        result=outcome['result'];score,details=data.score(item,result['text'])
        row={**result,'dataset':item['dataset'],'item_id':item['item_id'],'parent_id':item['parent_id'],
             'image_sha256':item['image_sha256'],'score':score,'score_details':details,'status':'complete',
             'peak_allocated_bytes':group['peak_allocated_bytes'],'peak_reserved_bytes':group['peak_reserved_bytes'],
             'memory_scope':'entire concurrent pair, not additive','other_compute_before':before,'other_compute_after':after,
             'contaminated':bool(before or after),'wall_seconds_including_audit':0.,
             'shared_pair_wall_ms':group['shared_wall_ms'],'completed_utc':datetime.now(timezone.utc).isoformat()}
        store.put(phase,item['item_id'],name,row,cap)
        print(json.dumps(dict(phase=phase,item=item['item_id'],arm=name,cap=cap,score=score,
                             pair_id=group['pair_id'],status='complete')),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    parser.add_argument('--phase',choices=['validate','pilot','train','screen','bundle','multiquestion','timing'],required=True)
    parser.add_argument('--arms',default='');parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args();run=Path(args.run_dir);run.mkdir(parents=True,exist_ok=True)
    manifest=data.build(run);phase=args.phase
    if phase!='train':snapshot(run,phase)
    store=Store(run/'results.sqlite');status(run,phase,store,state='loading')
    wait_gpu(run);activity_id=time.time_ns();start=time.perf_counter();activity_start=start
    activity_path=run/f'activity_{phase}_{activity_id}.json'
    atomic_json(activity_path,dict(pid=os.getpid(),phase=phase,state='loading',started_utc=datetime.now(timezone.utc).isoformat()))
    engine=native.load_engine();load_s=time.perf_counter()-start
    execution.models(engine)
    atomic_json(run/f'load_{phase}_{time.time_ns()}.json',dict(seconds=load_s,pid=os.getpid(),
        model_config=engine.model.config.to_dict(),gpu=torch.cuda.get_device_name(),
        memory_total=torch.cuda.get_device_properties(0).total_memory))
    try:
        if phase=='validate':
            from .gpu_gates import decoder_revision_gate
            from .parallel_quality import gpu_gate
            current=gates(engine,manifest,run)
            reference=run/'pilot_v2/source_snapshots/pilot'/str(Path(decoder.__file__).resolve()).lstrip('/')
            revised=[]
            for domain in ('DocVQA_TRAIN','TextVQA_TRAIN','InfoVQA_TRAIN'):
                ctx=common.prepare(engine,common.public_item(manifest['datasets'][domain]['dev'][0]))
                revised.append(dict(dataset=domain,**decoder_revision_gate(engine,ctx,reference,cap=16)))
            group=manifest['multiquestion'][0]
            ctx=common.prepare(engine,common.public_item(group[0]))
            later=common.prepare(engine,common.public_item(group[1]))
            revised.append(dict(dataset='multiquestion',**decoder_revision_gate(engine,ctx,reference,cap=16,next_question_packet=later)))
            atomic_json(run/'decoder_revision_gates.json',revised)
            parallel=gpu_gate(engine,manifest,run/'parallel_gate.json',cap=16)
            status(run,phase,store,state='checks_finished',native_pass=current['passed'])
            print(json.dumps(dict(native_pass=current['passed'],revision=revised,parallel=parallel)),flush=True)
            return
        if phase=='train':
            from . import state_transport
            state_transport.collect_training_states(engine,run/'transport',expected_counts={'fit':144,'val':36})
            state_transport.train_transport(run/'transport')
            status(run,phase,store,state='complete');return
        if phase=='pilot':
            gate=gates(engine,manifest,run)
            if not gate['passed']:raise RuntimeError('8B native/control identity gate failed; see native_gates.json')
            items=[manifest['datasets']['DocVQA_TRAIN']['dev'][0]]
            arms=[n for n in catalog.names() if catalog.ARMS[n]['kind']!='transport' or (run/'transport/training_report.json').exists()]
            cap=16
        elif phase=='screen':
            items=[r for splits in manifest['datasets'].values() for r in splits['screen']]
            items=data.order(items,'research20-execution-v1');arms=catalog.names();cap=128
        elif phase=='bundle':items=manifest['bundles'];arms=catalog.workload_names('bundle');cap=256
        elif phase=='multiquestion':items=[r for group in manifest['multiquestion'] for r in group];arms=catalog.workload_names('multiquestion');cap=128
        else:
            items=[splits['dev'][0] for splits in manifest['datasets'].values()]
            arms=['full','rres','dense768','dense896','eadp','bag11','divprune','cdpruner','visionzip','attention_kv']
            arms+=list(dict.fromkeys(v for idea in catalog.IDEAS.values() for v in (idea['main'],idea['control'])))
            cap=16
        if args.arms:arms=args.arms.split(',')
        if args.limit:items=items[:args.limit]
        parallel_enabled=False
        if phase=='screen':
            from .parallel_quality import enable_from_gate,is_supported
            eligibility=enable_from_gate(engine,run/'parallel_gate.json')
            parallel_enabled=eligibility['enabled'] and eligibility['preferred']=='parallel2'
        if phase=='multiquestion':
            # Each arm gets a new one-image cache. First question is included.
            for group in manifest['multiquestion'][:args.limit or None]:
                for name in arms:
                    if all(store.has(phase,item['item_id'],name,cap) for item in group):continue
                    decoder.clear_prefix_cache(engine)
                    engine._research20_visual_cache={}
                    for item in group:
                        # Always execute cache history on resume; existing rows remain immutable.
                        if store.has(phase,item['item_id'],name,cap):
                            if name.startswith('i19_') or catalog.ARMS[name].get('visual_cache'):
                                exclusive(run);restart=time.perf_counter()
                                try:
                                    replay=execution.run(engine,common.public_item(item),catalog.ARMS[name],cap,False)
                                    replay_record=dict(status='complete',seconds=time.perf_counter()-restart,
                                        arm=name,item=item['item_id'],token_ids=replay['token_ids'])
                                except Exception:
                                    replay_record=dict(status='failed',seconds=time.perf_counter()-restart,
                                        arm=name,item=item['item_id'],error=traceback.format_exc())
                                    raise
                                finally:
                                    path=run/'cache_replays';path.mkdir(exist_ok=True)
                                    atomic_json(path/f'{time.time_ns()}.json',replay_record)
                            continue
                        request(engine,item,catalog.ARMS[name],run,store,phase,cap)
                    status(run,phase,store,state='running',group=group[0]['parent_id'],arm=name)
            decoder.clear_prefix_cache(engine)
        else:
            for item in items:
                pending=[n for n in arms if phase=='timing' or not store.has(phase,item['item_id'],n,cap)]
                random.Random(f'{phase}:{item["item_id"]}').shuffle(pending)
                ctx=None
                if phase!='timing' and any(execution.can_share(catalog.ARMS[n]) for n in pending):
                    exclusive(run);prepare_start=time.perf_counter();ctx=common.prepare(engine,common.public_item(item))
                    folder=run/'shared_preparations';folder.mkdir(exist_ok=True)
                    atomic_json(folder/f'{phase}_{time.time_ns()}.json',dict(phase=phase,item_id=item['item_id'],
                        image_sha256=item['image_sha256'],seconds=time.perf_counter()-prepare_start,
                        stages_ms=ctx['stages_ms'],quality_only_not_deployment_cache=True))
                if parallel_enabled:
                    eligible=[n for n in pending if is_supported(catalog.ARMS[n],engine)]
                    for j in range(0,len(eligible)-1,2):
                        pair=eligible[j:j+2]
                        quality_pair(engine,item,pair,ctx,run,store,phase,cap)
                        pending=[n for n in pending if n not in pair]
                        status(run,phase,store,state='running',item=item['item_id'],pair=pair)
                if phase=='timing':
                    if item is items[0]:
                        for name in pending:
                            request(engine,item,catalog.ARMS[name],run,store,'warmup',1,0,None,True)
                    for block in range(3):
                        order=list(pending);random.Random(f'timing:{item["item_id"]}:{block}').shuffle(order)
                        for name in order:
                            budgets=[1,16,128];random.Random(f'{item["item_id"]}:{name}:{block}').shuffle(budgets)
                            for budget in budgets:
                                request(engine,item,catalog.ARMS[name],run,store,phase,budget,block,None,budget!=128)
                            status(run,phase,store,state='running',item=item['item_id'],arm=name,block=block)
                    continue
                for name in pending:
                    a=catalog.ARMS[name]
                    decoder.clear_prefix_cache(engine)
                    request(engine,item,a,run,store,phase,cap,context=ctx if execution.can_share(a) else None)
                    status(run,phase,store,state='running',item=item['item_id'],arm=name)
                del ctx;torch.cuda.empty_cache()
        status(run,phase,store,state='queue_exhausted_not_completion_claim')
    except Exception:
        atomic_json(run/f'phase_failure_{phase}_{time.time_ns()}.json',dict(error=traceback.format_exc(),pid=os.getpid()))
        status(run,phase,store,state='failed');raise
    finally:
        from .parallel_quality import close_workers
        close_workers(engine)
        store.close()
        atomic_json(activity_path,dict(pid=os.getpid(),phase=phase,state='process_phase_ended',
            ended_utc=datetime.now(timezone.utc).isoformat(),seconds_from_model_load_start=time.perf_counter()-activity_start,
            scope='Allocated model process wall time including loading, audits, waits and serialization; not measured GPU kernel-seconds'))


if __name__=='__main__':main()
