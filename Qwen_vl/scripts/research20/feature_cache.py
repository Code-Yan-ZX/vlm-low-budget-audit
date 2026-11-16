"""Explicit V-only cache control shared by all repeated-image workload arms."""
import time
import torch
from . import common


@torch.inference_mode()
def prepare(engine,public,cache,side=1024):
    if not cache or cache['image_sha256']!=public['image_sha256'] or cache['side']!=side:
        ctx=common.prepare(engine,public,side)
        cache.clear();cache.update(image_sha256=public['image_sha256'],V=ctx['V'],DS=ctx['DS'],
                                   pv=ctx['prep']['pv'],grid=ctx['prep']['gthw'],side=side)
        ctx['visual_feature_cache_hit']=False;return ctx
    if set(public)!=common.PUBLIC:raise ValueError('Only public fields allowed')
    common.sync();start=time.perf_counter()
    if common.native.sha256(public['image_path'])!=public['image_sha256']:raise ValueError('Source changed')
    message=common.message_for(public)
    with common.native.low_resolution(engine,side):
        prep=engine.prepare(message,common.old.dataset_name(public['dataset']))
    if not torch.equal(prep['gthw'],cache['grid']) or not torch.equal(prep['pv'],cache['pv']):
        raise ValueError('Cached features are not for these exact preprocessed pixels')
    common.sync();prepared=time.perf_counter()
    ids=engine.tok(message[-1]['value'],add_special_tokens=True,return_tensors='pt',truncation=False)['input_ids']
    if not 0<len(ids[0])<=4096:raise ValueError('Question token guard exceeded')
    q=engine.model.get_input_embeddings()(ids.to(cache['V'].device))[0].detach()
    common.sync();done=time.perf_counter()
    return dict(prep=prep,V=cache['V'],DS=cache['DS'],message=message,question_embeddings=q,
        question_token_ids=ids[0].cpu(),source_image_sha256=public['image_sha256'],
        public=public,dataset=public['dataset'],engine=engine,visual_feature_cache_hit=True,
        stages_ms=dict(preprocess_and_cache_validation=(prepared-start)*1000,vision=0.,query_embedding=(done-prepared)*1000))
