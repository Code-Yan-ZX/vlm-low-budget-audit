"""Validate real coordinate/field interventions before consistency training.

Original, re-rendering-control and edited full-model QA must all succeed for a
field-edit pair. This is an exploratory teacher validator, not human proof of
semantic irrelevance. Failed proposals remain recorded and never gain labels.
"""
from __future__ import annotations

import hashlib
import json
import re
import random
from pathlib import Path

from PIL import Image
import torch

from scripts.paired_pruning.artifacts import atomic_json,sha256
from scripts.paired_pruning.train import atomic_torch as atomic_torch_save
from . import runtime
from .annotations import build_structure_metadata,propose_field_edit


def shift_image(image,dx=32,dy=0,fill=(127,127,127)):
    changed=Image.new('RGB',image.size,fill);changed.paste(image,(dx,dy))
    return changed


def grid_correspondence(rows=32,cols=32,dx=1,dy=0):
    values=[]
    for y in range(rows):
        for x in range(cols):
            nx,ny=x+dx,y+dy
            values.append(ny*cols+nx if 0<=nx<cols and 0<=ny<rows else -1)
    return torch.tensor(values,dtype=torch.long)


def evidence_group(question):
    """Declared question-only silver mechanism groups, not dataset IDs/answers."""
    q=question.casefold()
    if re.search(r'\b(how many|number of|count)\b',q):return 'counting'
    if re.search(r'\b(left|right|above|below|between|arrow|connected|direction)\b',q):return 'spatial_relation'
    if re.search(r'\b(compare|difference|higher|lower|less|more|sum|total|percentage)\b',q):return 'comparison_or_aggregation'
    if re.match(r'\s*(is there|are there|does|do any|can you see)\b',q):return 'existence'
    if re.search(r'\b(name|word|read|written|text|date|year|address|phone|serial)\b',q):return 'literal_reading'
    return 'other_direct_qa'


def _saved_public(public,image,run,name):
    path=run/'interventions'/f'{name}.png';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists(): image.save(path)
    else:
        with Image.open(path) as stored:
            if stored.size!=image.size or stored.convert('RGB').tobytes()!=image.convert('RGB').tobytes():
                raise ValueError('Existing intervention pixels differ from the current candidate')
    return dict(public,image_path=str(path),image_sha256=sha256(path))


def synthetic_options(item,fit_answers):
    """Explicit silver MCQ construction, using FIT rivals for both fit and val.

    The correct reference becomes public option content, as in any MCQ dataset.
    This is not an inference route or evidence that rivals are human verified.
    """
    if item['role'] not in ('fit','val'):raise ValueError('Synthetic TRAIN MCQs only')
    aliases={' '.join(a.casefold().split()) for a in item['answers']}
    correct=item['answers'][0]
    candidates=sorted({a for a in fit_answers if ' '.join(a.casefold().split()) not in aliases},
        key=lambda a:(abs(len(a)-len(correct)),hashlib.sha256((item['item_id']+a).encode()).hexdigest()))
    if len(candidates)<3:return None
    selected=[correct,*candidates[:3]]
    random.Random('2026111503:'+item['item_id']).shuffle(selected)
    options={chr(65+i):value for i,value in enumerate(selected)}
    prompt='Question: '+item['question']+'\nOptions:\n'+''.join(f'{key}. {value}\n' for key,value in options.items())+'Answer with the option letter only.'
    return dict(options=options,prompt=prompt,label=next(k for k,v in options.items() if v==correct),
        scope='Synthetic MCQ from original TRAIN QA with FIT-only silver distractors; not human verified MCQ annotation')


@torch.no_grad()
def option_view(engine,item,fit_answers,row):
    built=synthetic_options(item,fit_answers)
    if built is None:return dict(eligible=False,reason='fewer_than_three_distinct_fit_rivals')
    def embed(text):
        ids=engine.tok(text,add_special_tokens=True,return_tensors='pt',truncation=False)['input_ids'].to(engine.model.device)
        if ids.shape[1]>4096:raise ValueError('Synthetic option exceeds explicit length guard')
        return engine.model.get_input_embeddings()(ids)[0].cpu().to(torch.bfloat16)
    q=embed(built['prompt']);options=[embed(v) for v in built['options'].values()]
    size=max(len(v) for v in options);dimension=q.shape[-1]
    packed=torch.zeros(4,size,dimension,dtype=torch.bfloat16);mask=torch.zeros(4,size,dtype=torch.bool)
    for i,values in enumerate(options):packed[i,:len(values)]=values;mask[i,:len(values)]=True
    return dict(eligible=True,question=q,question_content=row['question_content'],
        option_embeddings=packed,option_mask=mask,synthetic_mcq=built,
        supervision_scope='Original QA gradient teacher shared with matched bag control; public option structure added')


def build_augmentations(engine,run_dir,manifest,progress=None):
    run=Path(run_dir);index_path=run/'cache/index.json'
    index=json.loads(index_path.read_text())
    if not index.get('complete'):raise ValueError('Finish base feature/teacher cache first')
    items={r['item_id']:r for splits in manifest['datasets'].values() for role in ('fit','val') for r in splits[role]}
    fit_answers=[answer for r in items.values() if r['role']=='fit' for answer in r['answers']]
    audit_path=run/'cache/augmentation_audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else dict(items={},scope='full_QA_validated_silver_interventions')
    for entry in index['rows']:
        item=items[entry['item_id']];path=Path(entry['path'])
        if sha256(path)!=entry['sha256']:raise ValueError('Cache row bytes changed before augmentation')
        if item['item_id'] in audit['items']:
            continue
        row=torch.load(path,map_location='cpu',weights_only=False)
        if any(row.get(k)!=item[k] for k in ('item_id','parent_id','role','dataset')):
            raise ValueError('Cache identity/role differs from source manifest')
        if row.get('image_sha256')!=item['image_sha256']:raise ValueError('Cache image SHA differs from manifest')
        row.setdefault('dataset_group',row['group']);row['group']=evidence_group(item['question'])
        row['group_source']='predeclared question-only rules; silver evidence type; no answer or heldout outcome'
        public=runtime.public_item(item)
        ctx=runtime.prepare_context(engine,public)
        original=runtime.generate(engine,ctx,None,128)
        original_score=runtime.score_item(item,original['text'])
        image,affine=runtime.stock_image(engine,public)
        views=row.setdefault('variant_inputs',{})
        views['role_options']=option_view(engine,item,fit_answers,row)
        info=dict(original_text=original['text'],original_score=original_score)
        # A one-token horizontal translation has an exact grid correspondence.
        shifted=runtime.prepare_context(engine,public,'explicit',image=shift_image(image))
        shifted_answer=runtime.generate(engine,shifted,None,128)
        changed_score=runtime.score_item(item,shifted_answer['text'])
        eligible=original_score>=.8 and changed_score>=.8 and not original['truncated'] and not shifted_answer['truncated']
        views['equivariant']=dict(eligible=eligible,
            aug_features=torch.stack([shifted['V'],*shifted['DS']]).cpu().to(torch.bfloat16),
            correspondence=grid_correspondence(),aug_question=row['question'],
            validation='full-original and full-shifted QA >=.8; silver label-preservation check')
        info['equivariant']=dict(eligible=eligible,shifted_score=changed_score,shifted_text=shifted_answer['text'])
        del shifted
        # Prompt consistency uses real changed question embeddings, same image.
        prompt=item['question']+'\nProvide a short answer.'
        ids=engine.tok(prompt,add_special_tokens=True,return_tensors='pt')['input_ids'].to(ctx['V'].device)
        with torch.no_grad():q=engine.model.get_input_embeddings()(ids)[0].cpu().to(torch.bfloat16)
        views['prompt_consistency']=dict(eligible=True,aug_question=q,
            validation='Same literal question; only concise output-format suffix changes')
        views['irrelevant_consistency']=dict(eligible=False,reason='no_validated_edit')
        if item['dataset']=='DocVQA_TRAIN':
            structure=build_structure_metadata(item,affine)
            candidate,reason=propose_field_edit(item,structure,allow_validation=item['role']=='val')
            if candidate is not None:
                control_public=_saved_public(public,candidate.original_image,run,item['item_id']+'_control')
                edit_public=_saved_public(public,candidate.edited_image,run,item['item_id']+'_edit')
                control=runtime.prepare_context(engine,control_public)
                ca=runtime.generate(engine,control,None,128);cs=runtime.score_item(item,ca['text'])
                del control
                edited=runtime.prepare_context(engine,edit_public)
                ea=runtime.generate(engine,edited,None,128);es=runtime.score_item(item,ea['text'])
                good=original_score>=.8 and cs>=.8 and es>=.8 and not any((original['truncated'],ca['truncated'],ea['truncated']))
                views['irrelevant_consistency']=dict(eligible=good,
                    aug_features=torch.stack([edited['V'],*edited['DS']]).cpu().to(torch.bfloat16),
                    aug_question=row['question'],unchanged_mask=~torch.tensor(candidate.token_edit_mask,dtype=torch.bool),
                    validation='source/control/edited full QA >=.8; model-validated silver, not human semantic gold',
                    edit_metadata=candidate.metadata)
                info['irrelevant_consistency']=dict(eligible=good,control_score=cs,edited_score=es,
                    control_text=ca['text'],edited_text=ea['text'],metadata=candidate.metadata)
                del edited
            else:
                info['irrelevant_consistency']=dict(eligible=False,reason=reason)
        else:info['irrelevant_consistency']=dict(eligible=False,reason='no_connected_OCR_fields')
        # Keep original teacher rows immutable. Publishing the index after a
        # new payload is durable makes an interrupted update safely repeatable.
        destination=run/'cache/augmented'/path.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        atomic_torch_save(destination,row)
        entry['path']=str(destination.resolve());entry['sha256']=sha256(destination)
        audit['items'][item['item_id']]=info
        # Save index before audit; a crash can safely repeat one deterministic
        # item but never silently accept a modified old cache file.
        atomic_json(index_path,index)
        atomic_json(audit_path,audit)
        if progress:progress(phase='augmentation',items=len(audit['items']),item=item['item_id'])
        del ctx,row
    audit['complete']=len(audit['items'])==len(index['rows'])
    for variant in ('equivariant','irrelevant_consistency','prompt_consistency','role_options'):
        counts={role:0 for role in ('fit','val')}
        for entry in index['rows']:
            row=torch.load(entry['path'],map_location='cpu',weights_only=False)
            if row.get('variant_inputs',{}).get(variant,{}).get('eligible'): counts[entry['role']]+=1
        audit.setdefault('eligible_counts',{})[variant]=counts
    atomic_json(audit_path,audit)
    return audit
