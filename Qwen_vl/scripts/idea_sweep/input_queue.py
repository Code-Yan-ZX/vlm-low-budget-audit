"""Three-seed native input-adaptation pilots, matched controls and real QA."""
from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
import time
import traceback

import torch

from scripts.paired_pruning.artifacts import atomic_json,sha256
from . import runtime
from .resolution_training import train_input_adapter,load_trained_input,adapted_context,numeric_negative


def _items(manifest,role):
    return [r for splits in manifest['datasets'].values() for r in splits[role]]


def with_numeric_negative(item):
    """A declared synthetic digit rival, not a human-verified counterfactual."""
    result=dict(item)
    if item['role'] not in ('fit','val'):raise ValueError('No numeric rival construction on held-out QA')
    answer=item['answers'][0]
    if re.fullmatch(r'\s*[$€£]?\s*[+−-]?\d[\d,.]*\s*%?\s*',answer):
        positions=[i for i,c in enumerate(answer) if c.isdigit()]
        if positions:
            i=positions[-1]
            for step in range(1,10):
                candidate=answer[:i]+str((int(answer[i])+step)%10)+answer[i+1:]
                if candidate.casefold().strip() not in {a.casefold().strip() for a in item['answers']}:
                    try:numeric_negative(dict(item,silver_numeric_negative=candidate))
                    except ValueError:continue
                    result['silver_numeric_negative']=candidate
                    result['silver_numeric_negative_source']='deterministic single-digit mutation; not independently verified visual counterfactual'
                    break
    return result


def input_rosters(run_dir,manifest):
    """All masks come from precomputed independent source OCR geometry silver."""
    run=Path(run_dir);index=json.loads((run/'cache/index.json').read_text())
    if not index.get('complete'):raise ValueError('Complete teacher cache required before input training')
    by_id={r['item_id']:r for role in ('fit','val') for r in _items(manifest,role)}
    eligible={'fit':[],'val':[]};coverage=[]
    for entry in index['rows']:
        if sha256(entry['path'])!=entry['sha256']:raise ValueError('Input roster cache SHA changed')
        row=torch.load(entry['path'],map_location='cpu',weights_only=False)
        label=row.get('answer_readability',{})
        item=by_id[row['item_id']]
        if any(row.get(k)!=item[k] or entry.get(k)!=item[k] for k in ('item_id','parent_id','role','dataset')):
            raise ValueError('Input roster cache identity/role changed')
        if row.get('image_sha256')!=item['image_sha256']:raise ValueError('Input roster image SHA changed')
        good=label.get('available') and type(row.get('readability_mask')) is bool and row.get('readability_source')
        coverage.append(dict(item_id=item['item_id'],role=item['role'],available=bool(good),reason=row.get('pending',{}).get('readability_mask')))
        if good:
            eligible[item['role']].append(dict(item,readability_mask=row['readability_mask'],
                readability_source=row['readability_source'],
                human_legibility_verified=False,readability_scope='silver_projection_height_KD'))
    atomic_json(run/'input_rosters.json',dict(eligible={k:[r['item_id'] for r in v] for k,v in eligible.items()},coverage=coverage,
        scope='Same DocVQA OCR-labelled subset for ordinary/random/visibility KD. Silver projected character size, not verified legibility.'))
    return eligible


def train_inputs(engine,run_dir,manifest,progress=None,steps=300,seeds=(11,23,37)):
    run=Path(run_dir);out=run/'input_training';out.mkdir(exist_ok=True)
    ledger_path=out/'ledger.json'
    ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(jobs={},pilot_steps=steps)
    if ledger['pilot_steps']!=steps:raise ValueError('Input-training pilot budget changed; use a new run')
    from .screen import SOURCE
    provenance=dict(manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
        cache_index_sha256=sha256(run/'cache/index.json'),
        sources={p.name:sha256(p) for p in (Path(__file__),Path(__file__).with_name('resolution_training.py'),
            Path(__file__).with_name('runtime.py'),Path(__file__).with_name('resolution.py'))},
        model_protocol_sha256=sha256(SOURCE/'protocol.json'),steps=steps,seeds=list(seeds))
    if any(j.get('status')=='trained' for j in ledger['jobs'].values()) and ledger.get('provenance')!=provenance:
        raise ValueError('Input roster/cache/model/training provenance changed after fitting; use a new run')
    ledger['provenance']=provenance
    eligible=input_rosters(run,manifest)
    for kind in ('ordinaryKD','randommaskKD','visibilityKD','ordinary_resizer','discriminative_resizer'):
        if kind.endswith('resizer'):
            fit,val=[with_numeric_negative(i) for i in _items(manifest,'fit')],[with_numeric_negative(i) for i in _items(manifest,'val')];low='once_bicubic';idea=3
        else:fit,val=eligible['fit'],eligible['val'];low='stock';idea=5
        for seed in seeds:
            key=f'{kind}__seed_{seed}';directory=out/key
            if ledger['jobs'].get(key,{}).get('status')=='trained':
                job=ledger['jobs'][key]
                if sha256(job['checkpoint'])!=job['checkpoint_sha256']:raise ValueError('Input checkpoint changed')
                continue
            if len(fit)<4 or len(val)<2:
                ledger['jobs'][key]=dict(status='pending_input',idea=idea,kind=kind,seed=seed,
                    reason='Need at least four fit and two validation source-OCR-labelled independent images',fit=len(fit),val=len(val))
                atomic_json(ledger_path,ledger);continue
            if progress:progress(phase='input_training',job=key,steps=steps)
            ledger['jobs'][key]=dict(status='running',idea=idea,kind=kind,seed=seed)
            atomic_json(ledger_path,ledger)
            try:
                summary=train_input_adapter(engine,fit,val,runtime.prepare_context,directory,kind,seed,steps,
                    low_variant=low,side=512,teacher_fn=runtime.teacher_logits,checkpointing=True)
                if summary['status']=='complete':
                    ledger['jobs'][key]=dict(status='trained',idea=idea,kind=kind,seed=seed,
                        checkpoint=summary['checkpoint'],checkpoint_sha256=sha256(summary['checkpoint']),
                        low_variant=low,fit=len(fit),val=len(val),updates=steps,summary=str(directory/'summary.json'))
                else:ledger['jobs'][key]=dict(status='pending_input',idea=idea,kind=kind,seed=seed,summary=summary)
            except Exception:
                ledger['jobs'][key]=dict(status='failed',idea=idea,kind=kind,seed=seed,error=traceback.format_exc())
                torch.cuda.empty_cache()
            atomic_json(ledger_path,ledger)
    ledger['status']='complete' if all(j['status']=='trained' for j in ledger['jobs'].values()) else 'partial'
    atomic_json(ledger_path,ledger);return ledger


def infer_input(engine,item,module,config,cap=128,fixed=False):
    runtime.sync();start=time.perf_counter();clean=runtime.public_item(item)
    ctx=runtime.prepare_context(engine,clean,variant=config['low_variant'],side=config['side'])
    with torch.no_grad():changed=adapted_context(engine,ctx,module,config['kind'],item=clean)
    result=runtime.generate(engine,changed,None,cap,fixed)
    result['elapsed_ms']=1000*(result.pop('generation_ready_perf_counter')-start)
    result.update(source_visual_count=changed['prep']['n_vis'],input_adapter_cost_included=True,
        visual_encoder_calls=2 if config['kind'].endswith('resizer') else 1,
        resizer_cost_scope='Current unoptimized pilot includes baseline and adapted visual encoding' if config['kind'].endswith('resizer') else None)
    return result


def evaluate_inputs(engine,run_dir,manifest,store,progress=None,role='screen',job_keys=None):
    if role not in ('screen','confirm'):raise ValueError('Input QA only accepts held-out screen/confirm roles')
    run=Path(run_dir);ledger=json.loads((run/'input_training/ledger.json').read_text())
    if job_keys is not None and set(job_keys)-set(ledger['jobs']):raise ValueError('Unknown input evaluation jobs')
    completed=[];selected=[];coverage={}
    for key,job in ledger['jobs'].items():
        if job['status']!='trained' or job_keys is not None and key not in job_keys:continue
        selected.append(key)
        if sha256(job['checkpoint'])!=job['checkpoint_sha256']:raise ValueError('Input evaluation checkpoint changed')
        module,config=load_trained_input(job['checkpoint'],engine.model.device)
        module.eval().requires_grad_(False)
        for item in _items(manifest,role):
            if store.has(role,item['item_id'],key):continue
            result=infer_input(engine,item,module,config)
            result.update(score=runtime.score_item(item,result['text']),dataset=item['dataset'],parent_id=item['parent_id'])
            store.put(role,item['item_id'],key,result)
            if progress:progress(phase='input_qa',job=key,item=item['item_id'])
        if role=='screen':
            for item in _items(manifest,'dev'):
                for cap in (1,16):
                    if all(store.has('input_timing',item['item_id'],key,cap,b) for b in range(3)):continue
                    for _ in range(2):infer_input(engine,item,module,config,cap,True)
                    for block in range(3):
                        if store.has('input_timing',item['item_id'],key,cap,block):continue
                        result=infer_input(engine,item,module,config,cap,True)
                        result.update(dataset=item['dataset'],parent_id=item['parent_id'])
                        store.put('input_timing',item['item_id'],key,result,cap,block)
        expected=len(_items(manifest,role))
        actual=sum(store.has(role,item['item_id'],key) for item in _items(manifest,role))
        coverage[key]=dict(expected=expected,actual=actual)
        if expected>0 and actual==expected:completed.append(key)
        del module
    result=dict(status=('pending_training' if not selected else 'complete' if len(completed)==len(selected) else 'partial'),
                role=role,jobs=completed,selected_jobs=selected,coverage=coverage)
    atomic_json(run/f'input_evaluation_{role}.json',result);return result
