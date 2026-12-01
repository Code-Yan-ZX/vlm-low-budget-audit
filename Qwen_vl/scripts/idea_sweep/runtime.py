"""Native Qwen3 inference and explicitly offline teacher construction.

The original stock decoder, all three DeepStack streams and spatial positions
are retained. A PIL override only replaces input sampling; it does not mask a
full-resolution encoder and call that a low-resolution execution.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time
import types

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from scripts.paired_pruning import runtime as native
from scripts.multistream_oracle.oracle import answer_token_ids, build_gold_batch, forward_gold
from .resolution import transform_image

PUBLIC = {'dataset','item_id','image_path','image_sha256','question'}
load_engine = native.load_engine
sync = native.sync
generate = native.generate


def public_item(item):
    return {key:item[key] for key in PUBLIC}


def dataset_name(name):
    return {'DocVQA_TRAIN':'DocVQA_VAL','InfoVQA_TRAIN':'InfoVQA_VAL',
            'TextVQA_TRAIN':'TextVQA_VAL'}.get(name,name)


def message_for(item, prompt=None):
    if set(item) != PUBLIC:
        raise ValueError('Inference accepts exactly public input fields')
    return [{'type':'image','value':item['image_path']},
            {'type':'text','value':prompt if prompt is not None else item['question']+native.PROMPT_SUFFIX}]


@contextmanager
def image_processor_override(engine, images):
    """Keep the native chat template, use explicitly sized images, no resize."""
    vlm=engine.vlm
    existed='_processor_inputs' in vlm.__dict__
    old=vlm.__dict__.get('_processor_inputs')
    def process(self,messages):
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        values=self.processor(text=text,images=images,do_resize=False,return_tensors='pt')
        return self._move_inputs_to_model(values)
    vlm._processor_inputs=types.MethodType(process,vlm)
    try:
        yield
    finally:
        if existed: vlm._processor_inputs=old
        else: del vlm._processor_inputs


def stock_image(engine,item,side=1024):
    """The exact RGB raster presented by the existing FixedRes wrapper."""
    from qwen_vl_utils import process_vision_info
    from vlmeval.vlm.qwen3_vl.model_fixed_res import expand2square
    with native.low_resolution(engine,side):
        messages=engine.vlm._build_messages(message_for(item),dataset=dataset_name(item['dataset']))
        images,_,_=process_vision_info(messages,image_patch_size=16,
            return_video_kwargs=True,return_video_metadata=True)
        mean=getattr(engine.vlm.processor.image_processor,'image_mean',[.5,.5,.5])
        result=expand2square(images[0],tuple(int(x*255) for x in mean)).resize((side,side))
        w,h=images[0].size; large=max(w,h)
        with Image.open(item['image_path']) as raw: ow,oh=raw.size
        matrix=[[w/ow*side/large,0,(large-w)//2*side/large],
                [0,h/oh*side/large,(large-h)//2*side/large],[0,0,1]]
        return result,dict(source_to_output=matrix,smart_resize_size=[w,h],side=side,
                           interpolation='stock_default_PIL_BICUBIC',resampling_count=2)


@torch.no_grad()
def prepare_context(engine,item,variant='stock',side=1024,*,image=None,prompt=None,**kwargs):
    if set(item) != PUBLIC or native.sha256(item['image_path']) != item['image_sha256']:
        raise ValueError('Nonpublic or changed image input')
    message=message_for(item,prompt)
    metadata=dict(variant=variant,side=side)
    if variant=='stock' and image is None:
        with native.low_resolution(engine,side):
            prep=engine.prepare(message,dataset_name(item['dataset']))
    else:
        if image is None:
            with Image.open(item['image_path']) as original:
                image,metadata=transform_image(original.convert('RGB'),variant,
                                               budget=(side//32)**2,**kwargs)
        if image.width%32 or image.height%32:
            raise ValueError('Explicit sampling must yield a valid native grid')
        with image_processor_override(engine,[image]):
            prep=engine.prepare(message,dataset_name(item['dataset']))
        expected=(image.width//32)*(image.height//32)
        if prep['n_vis'] != expected or int(prep['gthw'].prod())//4 != expected:
            raise ValueError('Processor changed actual visual token budget')
    V,DS=engine.encode(prep)
    if V.shape[0]!=prep['n_vis'] or len(DS)!=3 or any(d.shape!=V.shape for d in DS):
        raise ValueError('Native visual stream mismatch')
    ids=engine.tok(message[-1]['value'],add_special_tokens=True,return_tensors='pt',truncation=False)['input_ids']
    if not 0<ids.shape[1]<=4096:
        raise ValueError('Question outside explicit length guard; no truncation')
    q=engine.model.get_input_embeddings()(ids.to(V.device))[0].detach()
    return dict(message=message,prep=prep,V=V,DS=DS,question_embeddings=q.to(torch.bfloat16),
                question_token_ids=ids[0].cpu(),source_image_sha256=item['image_sha256'],
                dataset=item['dataset'],sampling=metadata)


@torch.no_grad()
def scorer_output(model,ctx,*,question=None,k=256):
    features=torch.stack([ctx['V'],*ctx['DS']])[None].to(torch.bfloat16)
    question=ctx['question_embeddings'] if question is None else question
    q=question[None]; mask=torch.ones(q.shape[:2],dtype=torch.bool,device=q.device)
    return model(features,q,mask)


def score_keep(scores,k=256):
    scores=scores.detach().reshape(-1)
    if not torch.isfinite(scores).all() or not 0<k<=scores.numel():
        raise ValueError('Invalid finite ranking/budget')
    return torch.argsort(scores,descending=True,stable=True)[:k].sort().values


@torch.no_grad()
def teacher_logits(engine,ctx,answer):
    targets=answer_token_ids(engine.tok,answer,ctx['V'].device,max_answer_tokens=128)
    logits,loss=forward_gold(engine,build_gold_batch(engine,ctx['prep'],ctx['V'],ctx['DS'],targets))
    return logits.detach(),targets.detach(),float(loss)


def teacher_map(engine,ctx,answer,*,wrong=None,visual_words=False):
    """Offline TRAIN/val input-gradient labels; never an inference selector."""
    with torch.inference_mode(False),torch.enable_grad():
        V=ctx['V'].detach().clone().requires_grad_(True)
        DS=[d.detach().clone() for d in ctx['DS']]
        targets=answer_token_ids(engine.tok,answer,V.device,max_answer_tokens=128)
        logits,loss=forward_gold(engine,build_gold_batch(engine,ctx['prep'],V,DS,targets))
        full_nll=F.cross_entropy(logits.float(),targets,reduction='none')
        word_weights=None
        if visual_words:
            with torch.no_grad():
                blank,unused=forward_gold(engine,build_gold_batch(engine,ctx['prep'],
                    torch.zeros_like(V),[torch.zeros_like(d) for d in DS],targets))
                absent=F.cross_entropy(blank.float(),targets,reduction='none')
                sensitivity=(absent-full_nll.detach()).clamp_min(0)
                word_weights=.2+sensitivity/sensitivity.mean().clamp_min(1e-6)
                word_weights=word_weights/word_weights.mean()
            loss=(word_weights*full_nll).mean()
        if wrong is not None:
            wrong_ids=answer_token_ids(engine.tok,wrong,V.device,max_answer_tokens=128)
            _,rival=forward_gold(engine,build_gold_batch(engine,ctx['prep'],V,DS,wrong_ids))
            loss=loss-rival
        gradient,=torch.autograd.grad(loss,V)
        values=(V.detach().float()*gradient.detach().float()).abs().sum(-1).cpu()
        if not torch.isfinite(values).all(): raise FloatingPointError('Nonfinite teacher')
        return dict(scores=values,nll=float(full_nll.detach().mean()),
                    word_weights=word_weights.detach().cpu() if word_weights is not None else None,
                    answer_dependent=True,scope='offline_training_signal_not_deletion_effect')


@torch.no_grad()
def contextual_question(engine,embeddings,depth=2):
    """Two frozen TEXT-ONLY layers; their full runtime is measured by caller."""
    class Captured(Exception): pass
    values={}
    def stop(module,inputs,output):
        values['hidden']=output[0] if isinstance(output,tuple) else output
        raise Captured()
    hook=engine.text.layers[depth-1].register_forward_hook(stop)
    try:
        try:
            engine.text(inputs_embeds=embeddings[None].to(engine.model.dtype),
                        attention_mask=torch.ones((1,len(embeddings)),device=embeddings.device,dtype=torch.long),
                        use_cache=False)
        except Captured: pass
    finally: hook.remove()
    if 'hidden' not in values: raise RuntimeError('Frozen question layers not executed')
    return values['hidden'][0].detach().to(torch.bfloat16)


def score_item(item,text):
    from scripts.student_transfer.metrics import score_item as metric
    name=dataset_name(item['dataset'])
    if name=='InfoVQA_VAL': name='DocVQA_VAL'
    return float(metric(name,text,item['answers']))


def patchify_normalized(images,mean,std,patch_size=16,merge_size=2,temporal_size=2):
    """Differentiable stock group-major pixel rows for single-frame images."""
    if images.ndim!=4 or images.shape[0]!=1 or images.shape[1]!=3:
        raise ValueError('One [1,3,H,W] image required')
    _,channels,height,width=images.shape; ph=pw=patch_size; m=merge_size
    if height%(ph*m) or width%(pw*m): raise ValueError('Image grid is not merge-aligned')
    x=(images-images.new_tensor(mean)[None,:,None,None])/images.new_tensor(std)[None,:,None,None]
    x=x[:,:,None].expand(1,channels,temporal_size,height,width)
    gh,gw=height//ph,width//pw
    x=x.reshape(1,channels,1,temporal_size,gh//m,m,ph,gw//m,m,pw)
    return x.permute(0,2,4,7,5,8,1,3,6,9).reshape(gh*gw,channels*temporal_size*ph*pw)
