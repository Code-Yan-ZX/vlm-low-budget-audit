"""Real fit/validation labels and answer-free inference for ideas 7 and 30."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import time

from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from scripts.paired_pruning.artifacts import atomic_json,sha256
from scripts.paired_pruning.train import atomic_torch
from . import runtime
from .resolution import detail_loss_features
from .screen import infer,context_for,keep_for
from .systems import RepairBreakRouter,router_loss,router_decision


def _provenance(run,manifest):
    from .screen import SOURCE
    model=json.loads((SOURCE/'protocol.json').read_text())
    value=dict(manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
        student_checkpoints={str(seed):sha256(SOURCE/f'checkpoints/bag_rank__seed_{seed}.pt') for seed in (11,23,37)},
        model_path=model['model_path'],model_weight_stat=model['model_weight_stat'],
        code_sha256=sha256(Path(__file__)))
    value['sha256']=hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
    atomic_json(run/'routing/provenance.json',value,frozen=True)
    return value


@torch.no_grad()
def feature_vector(ctx,public,mode='base'):
    """Only image pixels, image-only low-grid V/DS and question embeddings."""
    streams=torch.stack([ctx['V'],*ctx['DS']]).float().mean(1)
    streams=streams/(streams.square().mean(-1,keepdim=True).sqrt()+1e-6)
    q=ctx['question_embeddings'].float().mean(0)
    q=q/(q.square().mean().sqrt()+1e-6)
    core=torch.cat((streams[:,:16].reshape(-1),q[:16])).cpu()
    if mode=='base':return core
    with Image.open(public['image_path']) as image:
        values=detail_loss_features(image)['features']
    names=('detail_mean','original_aspect_log') if mode=='edge' else (
        'residual_mean','residual_p90','residual_max','detail_mean','original_aspect_log')
    return torch.cat((core,torch.tensor([values[k] for k in names])))


@torch.inference_mode(False)
@torch.enable_grad()
def train_failure_head(features,targets,seed,steps=300):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(features.shape[1],32),nn.GELU(),nn.Linear(32,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.001)
    history=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(model(features).squeeze(-1),targets)
        loss.backward();opt.step()
        if step%50==0:history.append(dict(step=step,loss=float(loss.detach())))
    return model.eval(),history


def _rows(manifest,role):
    return [i for splits in manifest['datasets'].values() for i in splits[role]]


@torch.inference_mode(False)
@torch.enable_grad()
def train_routers(engine,run_dir,manifest,models,store,progress=None):
    run=Path(run_dir);output=run/'routing';output.mkdir(exist_ok=True)
    provenance=_provenance(run,manifest)
    index_path=output/'label_index.json'
    label_index=json.loads(index_path.read_text()) if index_path.exists() else dict(items={})
    labels=[]
    for role in ('fit','val'):
        for item in _rows(manifest,role):
            path=output/(item['item_id']+'.pt')
            identity={key:item[key] for key in ('item_id','parent_id','role','dataset','image_sha256')}
            entry=label_index['items'].get(item['item_id'])
            if entry is not None:
                if entry['identity']!=identity or not path.exists() or sha256(path)!=entry['sha256']:
                    raise ValueError('Routing label payload/identity changed')
                saved=torch.load(path,map_location='cpu',weights_only=False)
                if saved.get('provenance_sha256')!=provenance['sha256'] or any(saved.get(k)!=v for k,v in identity.items()):
                    raise ValueError('Routing label cache source or identity changed')
                labels.append(saved);continue
            if path.exists():
                # An interruption may have saved a payload before publishing
                # its checksum. Preserve it, then regenerate from source QA.
                path.replace(path.with_suffix('.unindexed.'+str(time.time_ns())+'.pt'))
            public=runtime.public_item(item)
            low=context_for(engine,item,'rres512')
            low_answer=runtime.generate(engine,low,None,128)
            vectors={mode:feature_vector(low,public,mode) for mode in ('base','edge','detail')}
            low_score=runtime.score_item(item,low_answer['text'])
            high=context_for(engine,item,'full');answers={}
            for seed in (11,23,37):
                keep=keep_for(engine,high,f'bag{seed}',models)
                answer=runtime.generate(engine,high,keep,128)
                answers[seed]=dict(score=runtime.score_item(item,answer['text']),text=answer['text'],truncated=answer['truncated'])
            record=dict(item_id=item['item_id'],parent_id=item['parent_id'],dataset=item['dataset'],role=role,
                image_sha256=item['image_sha256'],
                features=vectors,low_score=low_score,low_text=low_answer['text'],high=answers,
                provenance_sha256=provenance['sha256'],
                label_scope='fit/val QA only; all inference features exclude answers')
            atomic_torch(path,record);labels.append(record)
            label_index['items'][item['item_id']]=dict(identity=identity,path=str(path),sha256=sha256(path))
            atomic_json(index_path,label_index)
            if progress:progress(phase='routing_labels',items=len(labels),item=item['item_id'])
            del low,high
    fit=[r for r in labels if r['role']=='fit'];val=[r for r in labels if r['role']=='val']
    if {r['parent_id'] for r in fit}&{r['parent_id'] for r in val}:raise ValueError('Routing parent leakage')
    jobs=[]
    for seed in (11,23,37):
        for mode in ('base','edge','detail'):
            name=f'failure_{mode}__seed_{seed}';path=output/(name+'.pt')
            if not path.exists():
                x=torch.stack([r['features'][mode] for r in fit]);mean=x.mean(0);scale=x.std(0).clamp_min(1e-4)
                x=((x-mean)/scale).clamp(-5,5)
                target=torch.tensor([1-r['low_score'] for r in fit])
                model,history=train_failure_head(x,target,seed)
                vx=((torch.stack([r['features'][mode] for r in val])-mean)/scale).clamp(-5,5)
                with torch.no_grad():vl=float(F.binary_cross_entropy_with_logits(model(vx).squeeze(-1),torch.tensor([1-r['low_score'] for r in val])))
                atomic_torch(path,dict(kind='failure',mode=mode,seed=seed,state_dict=model.state_dict(),
                    mean=mean,scale=scale,history=history,validation_loss=vl,steps=300,
                    provenance_sha256=provenance['sha256'],
                    threshold=.5,threshold_source='fixed_before_discovery'))
            elif torch.load(path,map_location='cpu',weights_only=False).get('provenance_sha256')!=provenance['sha256']:
                raise ValueError('Failure-risk checkpoint provenance changed')
            jobs.append(dict(name=name,path=str(path),idea=7,sha256=sha256(path)))
        name=f'repair_break__seed_{seed}';path=output/(name+'.pt')
        if not path.exists():
            x=torch.stack([r['features']['base'] for r in fit]);mean=x.mean(0);scale=x.std(0).clamp_min(1e-4)
            x=((x-mean)/scale).clamp(-5,5)
            torch.manual_seed(seed);model=RepairBreakRouter(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.001)
            low=torch.tensor([r['low_score'] for r in fit]);high=torch.tensor([r['high'][seed]['score'] for r in fit])
            history=[]
            for step in range(300):
                opt.zero_grad(set_to_none=True);loss=router_loss(model(x),low,high);loss.backward();opt.step()
                if step%50==0:history.append(dict(step=step,loss=float(loss.detach())))
            vx=((torch.stack([r['features']['base'] for r in val])-mean)/scale).clamp(-5,5)
            with torch.no_grad():vl=float(router_loss(model(vx),torch.tensor([r['low_score'] for r in val]),torch.tensor([r['high'][seed]['score'] for r in val])))
            atomic_torch(path,dict(kind='repair_break',mode='base',seed=seed,state_dict=model.state_dict(),
                mean=mean,scale=scale,history=history,validation_loss=vl,steps=300,
                provenance_sha256=provenance['sha256'],
                cost_weight=.00005,min_net_gain=.01,threshold_source='fixed_before_discovery'))
        elif torch.load(path,map_location='cpu',weights_only=False).get('provenance_sha256')!=provenance['sha256']:
            raise ValueError('Repair/break checkpoint provenance changed')
        jobs.append(dict(name=name,path=str(path),idea=30,sha256=sha256(path)))
    summary=dict(status='trained',jobs=jobs,n_fit=len(fit),n_val=len(val),
        fit_parent_ids=[r['parent_id'] for r in fit],validation_parent_ids=[r['parent_id'] for r in val],
        limitation='Small TRAIN routing panel; failure confidence alone does not identify repairability.')
    atomic_json(output/'summary.json',summary)
    return summary


def load_router(job):
    if sha256(job['path'])!=job['sha256']:raise ValueError('Router checkpoint changed')
    cp=torch.load(job['path'],map_location='cpu',weights_only=False)
    d=len(cp['mean'])
    model=(RepairBreakRouter(d) if cp['kind']=='repair_break' else
           nn.Sequential(nn.Linear(d,32),nn.GELU(),nn.Linear(32,1)))
    model.load_state_dict(cp['state_dict']);model.eval().requires_grad_(False)
    return model,cp


def infer_router(engine,item,models,model,cp,extra_cost_ms,cap=128,fixed=False):
    runtime.sync();start=time.perf_counter();public=runtime.public_item(item)
    low=context_for(engine,item,'rres512')
    x=feature_vector(low,public,cp['mode'])
    x=((x-cp['mean'])/cp['scale']).clamp(-5,5)
    with torch.no_grad():
        logits=model(x[None])
        if cp['kind']=='repair_break':
            decision=router_decision(logits,extra_cost_ms,cost_weight=cp['cost_weight'],min_net_gain=cp['min_net_gain'])
            upgrade=bool(decision['use_repair'].item())
        else:upgrade=bool(logits.sigmoid().item()>cp['threshold'])
    if upgrade:
        ctx=context_for(engine,item,'full');keep=keep_for(engine,ctx,f'bag{cp["seed"]}',models)
    else:ctx=low;keep=None
    result=runtime.generate(engine,ctx,keep,cap,fixed)
    result['elapsed_ms']=1000*(result.pop('generation_ready_perf_counter')-start)
    result.update(upgraded=upgrade,low_encoder_always_charged=True,
                  source_visual_count=ctx['prep']['n_vis'],router_logits=logits[0].tolist(),
                  decision_uses_answer=False,estimated_extra_cost_ms=extra_cost_ms)
    return result


def evaluate_routers(engine,run_dir,manifest,models,store,progress=None,role='screen',job_keys=None):
    if role not in ('screen','confirm'):raise ValueError('Router QA only accepts held-out screen/confirm roles')
    run=Path(run_dir);summary=json.loads((run/'routing/summary.json').read_text())
    available={j['name'] for j in summary['jobs']}
    if job_keys is not None and set(job_keys)-available:raise ValueError('Unknown router evaluation jobs')
    p0=json.loads((run/'p0_report.json').read_text())
    # A frozen dev timing estimate enters the decision; real routed time below
    # includes the initial low encoder even when the high path is selected.
    extra=float(p0['timing']['bag11']['1'])
    jobs=[j for j in summary['jobs'] if job_keys is None or j['name'] in job_keys]
    coverage={}
    for job in jobs:
        model,cp=load_router(job)
        for item in _rows(manifest,role):
            if store.has(role,item['item_id'],job['name']):continue
            result=infer_router(engine,item,models,model,cp,extra)
            result.update(score=runtime.score_item(item,result['text']),dataset=item['dataset'],parent_id=item['parent_id'])
            store.put(role,item['item_id'],job['name'],result)
            if progress:progress(phase='routing_qa',job=job['name'],item=item['item_id'])
        if role=='screen':
            for item in _rows(manifest,'dev'):
                for cap in (1,16):
                    if all(store.has('routing_timing',item['item_id'],job['name'],cap,b) for b in range(3)):continue
                    for _ in range(2):infer_router(engine,item,models,model,cp,extra,cap,True)
                    for block in range(3):
                        if store.has('routing_timing',item['item_id'],job['name'],cap,block):continue
                        result=infer_router(engine,item,models,model,cp,extra,cap,True)
                        result.update(dataset=item['dataset'],parent_id=item['parent_id'])
                        store.put('routing_timing',item['item_id'],job['name'],result,cap,block)
        items=_rows(manifest,role)
        coverage[job['name']]=dict(expected=len(items),actual=sum(store.has(role,i['item_id'],job['name']) for i in items))
    result=dict(status=('pending_training' if not jobs else 'complete' if all(
        r['expected']>0 and r['actual']==r['expected'] for r in coverage.values()) else 'partial'),
        role=role,jobs=[j['name'] for j in jobs],coverage=coverage)
    atomic_json(run/f'routing/evaluation_{role}.json',result);return result
