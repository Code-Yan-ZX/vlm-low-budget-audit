"""Answer-free decoder/KV interventions for the research20 mechanism screen.

These are experimental adaptations, NOT official reproductions or claims of
novelty.  KV interventions pay a dense native prefill unless explicitly stated.
The first generated token then comes from that dense prefill.  Full cache banks
retained for dynamic retrieval are included in the memory audit.

Public entry: infer_packet(engine, packet, arm, cap=128, fixed=False).
packet contains prep/V/DS; arm is a string or {key, k, ...}.  Public questions
and images suffice; this module never accepts or reads reference answers.
"""
from __future__ import annotations

import copy
import math
import time
from contextlib import contextmanager, nullcontext

import torch
import torch.nn.functional as F


def _sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def _q(module, hidden, cos, sin):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    q = module.q_norm(module.q_proj(hidden).view(*hidden.shape[:-1], -1,
                                               module.head_dim)).transpose(1, 2)
    q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    return q


def _gather(x, indices):
    # indices [Hkv,K], x [1,Hkv,L,D].
    return x.gather(2, indices[None, :, :, None].expand(1, -1, -1, x.shape[-1]))


def _cache_bytes(cache):
    return sum(x.numel()*x.element_size() for layer in cache.layers
               for x in (layer.keys, layer.values) if x is not None)


@contextmanager
def capture_queries(engine, start, end, last=8, position_offset=0):
    """Capture only input-side question queries, with native q_norm/mRoPE."""
    probes, handles = {}, []
    def make_hook(i):
        def hook(module, args, kwargs):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            if hidden.shape[1] <= 1:
                return
            cos, sin = kwargs['position_embeddings']
            first = max(int(end), hidden.shape[1]-int(last))
            rows = torch.arange(first, hidden.shape[1], device=hidden.device)
            if not rows.numel():
                raise ValueError('Need text following the image for query probes')
            probes[i] = (_q(module, hidden[:, rows], cos[:, rows], sin[:, rows]).detach(), rows+position_offset)
        return hook
    try:
        for i, layer in enumerate(engine.text.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True))
        yield probes
    finally:
        for h in handles:
            h.remove()


def probe_attention(q, rows, keys, scaling):
    """Actual causal probe probabilities; future prompt keys are masked."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
    groups = q.shape[1] // keys.shape[1]
    logits = q.float() @ repeat_kv(keys, groups).float().transpose(-1, -2)
    logits *= float(scaling)
    future = torch.arange(keys.shape[-2], device=keys.device)[None, :] > rows[:, None]
    logits.masked_fill_(future[None, None], -torch.inf)
    return logits.softmax(-1)


def _group_probs(probs, hkv):
    return probs[0].reshape(hkv, -1, probs.shape[-2], probs.shape[-1])


def selection_scores(q, rows, keys, values, scaling, start, end, mode='attention'):
    probs = probe_attention(q, rows, keys, scaling)
    gp = _group_probs(probs, keys.shape[1])
    attn = gp.mean((1, 2))[:, start:end]
    if mode == 'attention':
        return attn
    value = values[0, :, start:end].float()
    if mode == 'value_norm':
        return attn * value.norm(dim=-1)
    if mode == 'influence':
        # Exact singleton-eviction perturbation for each probe (before o_proj),
        # averaged across grouped query heads and causal prompt probes.
        y = torch.einsum('hgql,hld->hgqd', gp, values[0].float())
        a = gp[..., start:end]
        delta = value[:, None, None] - y[..., None, :]
        return ((a/(1-a).clamp_min(1e-6))*delta.norm(dim=-1)).mean((1, 2))
    raise ValueError(mode)


def cancellation_selection(q,rows,keys,values,scaling,start,end,k):
    """Greedy signed-response matching, in a declared scalar top-2K pool.

    c_i = mean_probe,group a_i (v_i - y).  Matching sum_i c_i targets
    the mean attention response, not every individual probe response. This
    averaging and the scalar candidate pool are explicit approximations.
    """
    probs=_group_probs(probe_attention(q,rows,keys,scaling),keys.shape[1])
    y=torch.einsum('hgql,hld->hgqd',probs,values[0].float())
    a=probs[...,start:end]
    mass=a.mean((1,2))
    vec=mass[...,None]*values[0,:,start:end].float()
    vec-=torch.einsum('hgqn,hgqd->hnd',a,y)/(a.shape[1]*a.shape[2])
    scalar=selection_scores(q,rows,keys,values,scaling,start,end,'influence')
    pool_size=min(end-start,2*k)
    pool=scalar.topk(pool_size,dim=-1).indices
    h,d=vec.shape[0],vec.shape[-1]
    candidates=vec.gather(1,pool[:,:,None].expand(h,pool_size,d))
    weights=mass.gather(1,pool)
    residual=vec.sum(1)
    retained_mass=(1-mass.sum(-1)).clamp_min(1e-8)
    used=torch.zeros(h,pool_size,dtype=torch.bool,device=vec.device)
    output=torch.empty(h,k,dtype=torch.long,device=vec.device)
    heads=torch.arange(h,device=vec.device)
    for j in range(k):
        numerator=(residual[:,None]-candidates).square().sum(-1)
        objective=numerator/(retained_mass[:,None]+weights).square().clamp_min(1e-12)
        objective.masked_fill_(used,torch.inf)
        chosen=objective.argmin(-1)
        output[:,j]=pool[heads,chosen]
        residual-=candidates[heads,chosen]
        retained_mass+=weights[heads,chosen]
        used[heads,chosen]=True
    return output.sort(-1).values,pool_size


def _indices(scores, k, start, end, length):
    vis = scores.topk(k, dim=-1).indices.sort(-1).values + start
    prefix = torch.arange(start, device=scores.device).expand(scores.shape[0], -1)
    suffix = torch.arange(end, length, device=scores.device).expand(scores.shape[0], -1)
    return torch.cat([prefix, vis, suffix], dim=-1), vis-start


def _farthest(keys, k):
    """Deterministic key-space k-center, per KV head; never sees answers."""
    x = F.normalize(keys.float(), dim=-1)
    h, n, _ = x.shape
    first = x.square().sum(-1).argmax(-1)
    selected = torch.empty(h, k, dtype=torch.long, device=x.device)
    dist = torch.full((h, n), torch.inf, device=x.device)
    heads = torch.arange(h, device=x.device)
    nxt = first
    for j in range(k):
        selected[:, j] = nxt
        d = (x-x[heads, nxt][:, None]).square().sum(-1)
        dist = torch.minimum(dist, d)
        dist.scatter_(1, selected[:, :j+1], -1)
        nxt = dist.argmax(-1)
    return selected.sort(-1).values


def _clusters(keys, values, k, mode='spatial', need_variance=True):
    """Fixed raster blocks: paired means plus diagonal key logit variance."""
    h, n, d = keys.shape
    assignments = (torch.arange(n, device=keys.device)*k//n).clamp_max(k-1)
    counts = torch.bincount(assignments, minlength=k).float()
    index = assignments[None, :, None].expand(h, n, d)
    km = torch.zeros(h, k, d, device=keys.device).scatter_add_(1, index, keys.float())
    vm = torch.zeros_like(km).scatter_add_(1, index, values.float())
    second = (torch.zeros_like(km).scatter_add_(1,index,keys.float().square())
              if need_variance else None)
    km /= counts[None, :, None]
    vm /= counts[None, :, None]
    var = ((second/counts[None,:,None]-km.square()).clamp_min(0)
           if need_variance else None)
    return km, vm, var, counts


def importance_sample(scores, k, seed, variant='method', uniform_mix=0.1):
    """With-replacement Hansen--Hurwitz visual attention estimates.

    Weighted numerator and denominator are individually unbiased conditional
    on fixed Q/K/V. Their ratio is NOT an unbiased attention estimator.
    Duplicates are combined; padding has -inf logit weight and still occupies
    physical cache storage. Proposal has nonzero support on every visual key.
    """
    h,n=scores.shape
    p=scores.float().clamp_min(0)
    total=p.sum(-1,keepdim=True)
    p=torch.where(total>0,p/total.clamp_min(1e-30),torch.full_like(p,1/n))
    p=(1-uniform_mix)*p+uniform_mix/n
    gen=torch.Generator(device=scores.device).manual_seed(int(seed))
    draws=torch.multinomial(p,k,replacement=True,generator=gen)
    selected=torch.zeros(h,k,dtype=torch.long,device=scores.device)
    bias=torch.full((h,k),-torch.inf,device=scores.device)
    unique_counts=[]
    for head in range(h):
        indices,counts=draws[head].unique(sorted=True,return_counts=True)
        count=len(indices);unique_counts.append(count)
        selected[head,:count]=indices
        if variant=='method':
            weight=counts.float().log()-(k*p[head,indices]).log()
        elif variant=='count':weight=counts.float().log()
        elif variant=='no_weight':weight=torch.zeros(count,device=scores.device)
        else:raise ValueError(f'Unknown sampling variant {variant}')
        bias[head,:count]=weight
    return selected,bias,p,unique_counts


def _ridge_values(q, rows, keys, values, selected, scaling, ridge=0.01):
    """Fix selected keys; fit values to native prompt attention outputs.

    This is per-request adaptation, not external-label training.  Only the
    visual values are changed; all text values stay exact. Ridge is relative
    to unchanged selected values, preventing arbitrary null-space solutions.
    """
    hkv = keys.shape[1]
    full = _group_probs(probe_attention(q, rows, keys, scaling), hkv)
    kk, vv = _gather(keys, selected), _gather(values, selected)
    # Every selected key retains its ORIGINAL causal position.
    from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
    groups = q.shape[1]//hkv
    logits = q.float() @ repeat_kv(kk, groups).float().transpose(-1, -2)*scaling
    orig = selected.repeat_interleave(groups, dim=0)
    logits.masked_fill_(orig[None, :, None, :] > rows[None, None, :, None], -torch.inf)
    aa = _group_probs(logits.softmax(-1), hkv)
    target = torch.einsum('hgql,hld->hgqd', full, values[0].float())
    current = torch.einsum('hgql,hld->hgqd', aa, vv[0].float())
    return aa, target-current, vv


def compact_cache(engine, state, probes, prep, key, k, variant='method', seed=11):
    start, end = int(prep['img_start']), int(prep['img_end'])
    n = end-start
    k = min(int(k), n)
    summary, selection = {}, []
    sampling_unique=[];proposal_min=[]
    dense_bytes = _cache_bytes(state.cache)
    for i, layer in enumerate(state.cache.layers):
        keys, values = layer.keys, layer.values
        scaling = engine.text.layers[i].self_attn.scaling
        vis=None
        if key not in ('moments','phase'):
            q,rows=probes[i]
            score_mode = 'influence' if key == 'influence' and variant in ('method','scalar') else 'attention'
            if variant == 'value_norm':score_mode = 'value_norm'
            scores = selection_scores(q,rows,keys,values,scaling,start,end,score_mode)
            selected,vis = _indices(scores,k,start,end,keys.shape[-2])
        if key=='influence' and variant=='method':
            vis,pool_size=cancellation_selection(q,rows,keys,values,scaling,start,end,k)
            sparse_score=torch.zeros_like(scores).scatter_(1,vis,1)
            selected,vis=_indices(sparse_score,k,start,end,keys.shape[-2])
        if key == 'phase':
            candidates = keys[0, :, start:end]
            if variant == 'method':
                from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half
                pos = state.positions_prefill
                dummy = torch.zeros(1, pos.shape[-1], engine.text.config.hidden_size,
                                    device=keys.device, dtype=keys.dtype)
                cos, sin = engine.text.rotary_emb(dummy, pos)
                c, s = cos[:, start:end], sin[:, start:end]
                candidates = candidates*c[0, None] - rotate_half(candidates)*s[0, None]
            vis = _farthest(candidates, k)
            prefix=torch.arange(start,device=keys.device).expand(keys.shape[1],-1)
            suffix=torch.arange(end,keys.shape[-2],device=keys.device).expand(keys.shape[1],-1)
            selected=torch.cat([prefix,start+vis,suffix],-1)
        if key == 'importance_sample':
            vis,bias,proposal,unique=importance_sample(scores,k,seed+997*i,variant)
            prefix=torch.arange(start,device=keys.device).expand(keys.shape[1],-1)
            suffix=torch.arange(end,keys.shape[-2],device=keys.device).expand(keys.shape[1],-1)
            selected=torch.cat([prefix,start+vis,suffix],-1)
            layer.keys=_gather(keys,selected).contiguous();layer.values=_gather(values,selected).contiguous()
            summary[i]=dict(variance=None,log_count=bias,start=start,count=k)
            sampling_unique.append(unique);proposal_min.append(float(proposal.min()))
        elif key == 'moments':
            km,vm,var,counts = _clusters(keys[0,:,start:end],values[0,:,start:end],k,
                                         need_variance=variant=='method')
            layer.keys = torch.cat([keys[:, :, :start], km[None].to(keys.dtype), keys[:, :, end:]], 2)
            layer.values = torch.cat([values[:, :, :start], vm[None].to(values.dtype), values[:, :, end:]], 2)
            summary[i] = dict(variance=var if variant=='method' else None,
                              log_count=counts.log(), start=start, count=k)
        else:
            newk, newv = _gather(keys, selected), _gather(values, selected)
            if key == 'value_refit' and variant == 'method':
                aa, residual, _ = _ridge_values(q, rows, keys, values, selected, scaling)
                av = aa[..., start:start+k].reshape(keys.shape[1], -1, k)
                residual = residual.reshape(keys.shape[1], -1, values.shape[-1])
                gram = av @ av.transpose(-1, -2)
                eye = torch.eye(gram.shape[-1], device=gram.device)[None]
                correction = av.transpose(-1, -2) @ torch.linalg.solve(gram+0.01*eye, residual)
                newv[:, :, start:start+k] += correction[None].to(newv.dtype)
            layer.keys, layer.values = newk.contiguous(), newv.contiguous()
        if vis is not None:selection.append(vis.detach().cpu().tolist())
    # Decode coordinates remain absolute native mRoPE coordinates, independent
    # of compact KV length. Different heads/layers may retain different indices.
    state.lk -= n-k
    state.rope_delta = state.prefill_max_pos+1-state.lk
    return summary, dict(dense_cache_bytes=dense_bytes, compact_cache_bytes=_cache_bytes(state.cache),
                         visual_kv_per_layer=k, per_layer_head_indices=selection if key!='moments' else None,
                         cluster_assignment_rule='floor(source_index*K/N)' if key=='moments' else None,
                         first_token_from_dense_prefill=True,
                         sampling_unique_per_layer_head=sampling_unique,
                         sampling_min_proposal_per_layer=proposal_min,
                         sampling_seed=int(seed) if key=='importance_sample' else None,
                         ratio_estimator_is_unbiased=False if key=='importance_sample' else None,
                         physical_padding_counted=key=='importance_sample',
                         cancellation_candidate_pool=min(n,2*k) if key=='influence' and variant=='method' else None,
                         cancellation_target='mean_prompt_response_vector' if key=='influence' and variant=='method' else None)


@contextmanager
def moment_bias(engine, summaries):
    handles=[]
    def make_hook(i):
        def hook(module, args, kwargs):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            if hidden.shape[1] != 1:
                return
            cache=kwargs['past_key_values']; s=summaries[i]
            hquery=module.q_proj.out_features//module.head_dim
            groups=hquery//cache.layers[i].keys.shape[1]
            if s['log_count'].ndim==1:
                correction=s['log_count'][None,None,None].expand(1,hquery,1,-1)
            else:
                correction=s['log_count'].repeat_interleave(groups,0)[None,:,None,:]
            if s['variance'] is not None:
                q=_q(module,hidden,*kwargs['position_embeddings']).float()
                variance=s['variance'].repeat_interleave(groups,0)
                correction=correction+0.5*module.scaling**2*torch.einsum('bhqd,hkd->bhqk',q.square(),variance)
            length=cache.layers[i].keys.shape[-2]+1
            mask=torch.zeros(1,hquery,1,length,device=hidden.device,dtype=torch.float32)
            mask[...,s['start']:s['start']+s['count']]=correction
            old=kwargs.get('attention_mask')
            if old is not None:
                mask=mask+old
            kwargs=dict(kwargs,attention_mask=mask.to(hidden.dtype))
            return args,kwargs
        return hook
    try:
        for i, layer in enumerate(engine.text.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(make_hook(i),with_kwargs=True))
        yield
    finally:
        for h in handles:h.remove()


@contextmanager
def freeze_visual_layers(engine, start, end, after=3, compute_control=False):
    """After native DeepStack, stop visual residual updates but retain fresh KV.

    The control executes the original full layer before restoring visual rows.
    The intervention computes Q/attention/MLP only for text rows. It uses stock
    projections/norms/RoPE and SDPA; no trained parameters are introduced.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb, repeat_kv
    saved=[]
    def make_forward(layer, original):
        def forward(hidden_states, *args, **kwargs):
            if hidden_states.shape[1] <= 1:
                return original(hidden_states,*args,**kwargs)
            if compute_control:
                out=original(hidden_states,*args,**kwargs)
                out=out.clone(); out[:,start:end]=hidden_states[:,start:end]
                return out
            h=hidden_states
            idx=torch.cat([torch.arange(start,device=h.device),torch.arange(end,h.shape[1],device=h.device)])
            norm=layer.input_layernorm(h); attn=layer.self_attn
            cos,sin=kwargs['position_embeddings']; hd=attn.head_dim
            q=attn.q_norm(attn.q_proj(norm[:,idx]).view(1,len(idx),-1,hd)).transpose(1,2)
            kk=attn.k_norm(attn.k_proj(norm).view(1,h.shape[1],-1,hd)).transpose(1,2)
            vv=attn.v_proj(norm).view(1,h.shape[1],-1,hd).transpose(1,2)
            q,_=apply_rotary_pos_emb(q,q,cos[:,idx],sin[:,idx])
            kk,_=apply_rotary_pos_emb(kk,kk,cos,sin)
            cache=kwargs.get('past_key_values')
            if cache is not None:
                kk,vv=cache.update(kk,vv,attn.layer_idx,dict(cos=cos,sin=sin,cache_position=kwargs.get('cache_position')))
            kk=repeat_kv(kk,attn.num_key_value_groups); vv=repeat_kv(vv,attn.num_key_value_groups)
            allowed=torch.arange(kk.shape[-2],device=h.device)[None,:] <= idx[:,None]
            out=F.scaled_dot_product_attention(q,kk,vv,attn_mask=allowed[None,None],
                                               dropout_p=0.,is_causal=False,scale=attn.scaling)
            out=attn.o_proj(out.transpose(1,2).reshape(1,len(idx),-1).contiguous())
            text=h[:,idx]+out
            text=text+layer.mlp(layer.post_attention_layernorm(text))
            result=h.clone(); result[:,idx]=text
            return result
        return forward
    try:
        for i,layer in enumerate(engine.text.layers):
            if i>=after:
                original=layer.forward; saved.append((layer,original))
                layer.forward=make_forward(layer,original)
        yield
    finally:
        for layer,original in saved:layer.forward=original


def ordered_prefill(engine, packet, k, variant, seed=11):
    """Change causal traversal while source positions and four streams follow."""
    prep,V,DS=packet['prep'],packet['V'],packet['DS']; n=len(V)
    is_full=variant=='full' or variant.startswith('full_')
    mode=variant[5:] if variant.startswith('full_') else variant
    if mode in ('method','full'):mode='snake'
    keep=(torch.arange(n,device=V.device) if is_full else
          torch.linspace(0,n-1,min(k,n),device=V.device).round().long().unique())
    width=int(round(math.sqrt(n)))
    if width*width != n:raise ValueError('Causal traversal currently requires square visual grid')
    if mode=='random':
        generator=torch.Generator(device='cpu').manual_seed(int(seed))
        order=torch.randperm(len(keep),generator=generator).to(V.device)
    elif mode=='raster':order=torch.arange(len(keep),device=V.device)
    elif mode=='reverse':order=torch.arange(len(keep)-1,-1,-1,device=V.device)
    elif mode=='snake':
        row,col=keep//width,keep%width
        order=(row*width+torch.where(row%2==0,col,width-1-col)).argsort()
    else:raise ValueError(f'Unknown causal traversal {variant}')
    traversal=keep[order]
    start,end=int(prep['img_start']),int(prep['img_end'])
    ids=prep['ids']; length=ids.shape[1]
    seq=torch.cat([torch.arange(start,device=V.device),start+traversal,
                   torch.arange(end,length,device=V.device)])
    emb=engine.inner.get_input_embeddings()(ids)[0,seq].clone()
    mask=(seq>=start)&(seq<end); emb[mask]=V[traversal]
    full_pos=engine.positions_full(prep)[0]; pos=full_pos[:,:,seq]
    state=engine._forward_prefill(emb[None],seq,mask[None],[x[traversal] for x in DS],pos,
        int(full_pos.max())+1-len(seq),True,'mrope3d',length,keep_idx=traversal)
    return state,dict(causal_traversal=traversal.cpu().tolist(),positions_follow_source_tokens=True,
                      causal_order_mode=mode,causal_order_seed=int(seed) if mode=='random' else None,
                      actual_visual_count=len(traversal),first_token_from_dense_prefill=bool(len(traversal)==n))


def _retrieval_logits(q, keys, scaling):
    """Declared FP32 retrieval arithmetic; never dispatches a TF32 GEMM."""
    with torch.autocast(device_type=q.device.type,enabled=False):
        scale=torch.tensor(scaling,device=q.device,dtype=torch.float32)
        return (q.float()[:,None,:]*keys.float()).sum(-1,dtype=torch.float32)*scale


def _up(x):
    return torch.nextafter(x,torch.full_like(x,torch.inf))


def _positive_sum_upper(x):
    # The inflation covers the entire FP64 reduction, not just its final ulp.
    # For d < 2**20, 1+4*d*u64 > 1/(1-gamma_(d-1)^64).
    d=x.shape[-1]
    if d>=2**20:raise ValueError('Certificate bound reduction is too large')
    return _up(x.sum(-1)*(1+4*d*2.**-53))


def _retrieval_error_bound(q, max_abs, scaling):
    """FP64 outward upper bound for declared FP32 dot/scale error.

    Conditional arithmetic model: IEEE FP32 products/reduction/scale with at
    most 2D+1 rounding operations, optional result FTZ; finite normal inputs.
    Subnormal inputs and possible intermediate overflow fail closed.
    """
    d=q.shape[-1];steps=2*d+1;u=2.**-24
    gamma=math.nextafter(steps*u/(1-steps*u),math.inf)
    scale=torch.tensor(scaling,device=q.device,dtype=torch.float32).double().abs()
    absolute_sum=_positive_sum_upper(_up(q.double().abs()*max_abs))
    magnitude=_up(absolute_sum*scale)
    # Covers flushed results of products, sums and final scalar multiplication.
    tiny=torch.finfo(torch.float32).tiny
    # Factor 4 also dominates accumulation of these absolute errors; gamma<1
    # under the dimension guard in _positive_sum_upper.
    underflow=_up(_up(1+scale)*(4*steps*tiny))
    error=_up(_up(magnitude*gamma)+underflow)
    normal=((q==0)|(q.abs()>=tiny)).all(-1)
    safe=(torch.isfinite(q).all(-1)&torch.isfinite(error)&normal&
          (absolute_sum<torch.finfo(torch.float32).max/4)&(magnitude<torch.finfo(torch.float32).max/4))
    return error,safe


def _retrieval_movement_bound(q, old, max_abs, scaling):
    difference=_up((q.double()-old.double()).abs())
    scale=torch.tensor(scaling,device=q.device,dtype=torch.float32).double().abs()
    return _up(_positive_sum_upper(_up(difference*max_abs))*scale)


@contextmanager
def lazy_retrieval(engine,state,probes,prep,k,certificate=True,debug_selection_identity=False):
    """Exact same top-K retrieval sets as dynamic linear-logit selection.

    Coordinate key bounds and an outward-rounded margin certify unchanged
    computed FP32 top-K under a declared arithmetic model. No Q variance
    proxies or answer labels are used. Original
    full visual KV remains resident; this reduces reads, not cache capacity.
    """
    start,end=int(prep['img_start']),int(prep['img_end']); n=end-start
    banks={}; handles=[]; stats=dict(certified_head_steps=0,total_head_steps=0,full_scans=0,
        debug_selection_identity=bool(debug_selection_identity),debug_selection_checks=0,
        debug_selection_mismatches=0,debug_selection_matches=[],debug_validation_ms=0.)
    for i,layer in enumerate(state.cache.layers):
        keys,values=layer.keys,layer.values
        banks[i]=dict(keys=keys[:,:,start:end].clone(),values=values[:,:,start:end].clone(),
                      last_q=None,selection=None,gap=None,last_error=None,
                      max_abs=keys[0,:,start:end].double().abs().amax(1) if certificate else None,
                      key_safe=(torch.isfinite(keys[0,:,start:end]).all((1,2))&
                          ((keys[0,:,start:end]==0)|(keys[0,:,start:end].float().abs()>=torch.finfo(torch.float32).tiny)).all((1,2))) if certificate else None)
    _,audit=compact_cache(engine,state,probes,prep,'attention_kv',k)
    def make_hook(i):
        def hook(module,args,kwargs):
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            if hidden.shape[1]!=1:return
            q=_q(module,hidden,*kwargs['position_embeddings']).float()[0,:,0]
            bank=banks[i]; hkv=bank['keys'].shape[1]
            # Linear logits after averaging grouped query heads. This is the
            # declared retrieval rule, not averaged softmax attention.
            qq=q.reshape(hkv,-1,q.shape[-1]).mean(1)
            stable=torch.zeros(hkv,dtype=torch.bool,device=q.device)
            if certificate:error,safe=_retrieval_error_bound(qq,bank['max_abs'],module.scaling)
            else:
                error=torch.zeros(hkv,device=q.device,dtype=torch.float64)
                safe=torch.zeros(hkv,device=q.device,dtype=torch.bool)
            if certificate and bank['last_q'] is not None:
                movement=_retrieval_movement_bound(qq,bank['last_q'],bank['max_abs'],module.scaling)
                bound=_up(2*_positive_sum_upper(torch.stack([movement,bank['last_error'],error],-1)))
                stable=(bound < bank['gap'])&safe&bank['key_safe']&torch.isfinite(bound)
            chosen=bank['selection']
            if chosen is None:chosen=torch.empty(hkv,k,dtype=torch.long,device=q.device)
            refresh=(~stable).nonzero(as_tuple=True)[0]
            if len(refresh):
                logits=_retrieval_logits(qq[refresh],bank['keys'][0,refresh],module.scaling)
                top=logits.topk(min(k+1,n),dim=-1)
                chosen=chosen.clone(); chosen[refresh]=top.indices[:,:k].sort(-1).values
                gap=(torch.nextafter(top.values[:,k-1].double()-top.values[:,k].double(),
                                    torch.full((len(refresh),),-torch.inf,device=q.device,dtype=torch.float64))
                     if k<n else torch.full((len(refresh),),torch.inf,device=q.device,dtype=torch.float64))
                if bank['last_q'] is None:
                    bank['last_q']=qq.clone();bank['gap']=torch.empty(hkv,device=q.device,dtype=torch.float64)
                    bank['last_error']=torch.empty(hkv,device=q.device,dtype=torch.float64)
                bank['last_q'][refresh]=qq[refresh];bank['gap'][refresh]=gap
                bank['last_error'][refresh]=torch.where(safe[refresh],error[refresh],torch.inf)
            bank['selection']=chosen
            if debug_selection_identity:
                _sync(q.device);debug_start=time.perf_counter()
                expected=_retrieval_logits(qq,bank['keys'][0],module.scaling).topk(k,dim=-1).indices.sort(-1).values
                matches=(expected==chosen).all(-1).cpu().tolist()
                stats['debug_selection_checks']+=hkv
                stats['debug_selection_mismatches']+=sum(not x for x in matches)
                stats['debug_selection_matches'].append(dict(layer=i,matches=matches))
                _sync(q.device);stats['debug_validation_ms']+=(time.perf_counter()-debug_start)*1000
            layer=kwargs['past_key_values'].layers[i]
            layer.keys=torch.cat([layer.keys[:,:,:start],_gather(bank['keys'],chosen),layer.keys[:,:,start+k:]],2)
            layer.values=torch.cat([layer.values[:,:,:start],_gather(bank['values'],chosen),layer.values[:,:,start+k:]],2)
            stats['certified_head_steps']+=int(stable.sum());stats['total_head_steps']+=hkv
            stats['full_scans']+=int((~stable).sum())
        return hook
    try:
        for i,layer in enumerate(engine.text.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(make_hook(i),with_kwargs=True))
        audit['resident_bank_bytes']=sum(x.numel()*x.element_size() for b in banks.values() for x in (b['keys'],b['values']))
        audit['certificate_arithmetic']='FP32 elementwise product/sum/scale; normal finite inputs; gamma_(2D+1), FTZ allowance, FP64 outward bounds'
        audit['debug_scan_cost_is_diagnostic_only']=bool(debug_selection_identity)
        yield audit,stats
    finally:
        for h in handles:h.remove()


def decode_retirement(engine,state,probes,prep,k,variant='method',threshold=0.1,fixed_step=1):
    """Retire KV after a decode query shows low visual-attention mass.

    Screening rule: last-layer mean visual attention <= 0.1 on one step.
    This is a proxy for dependence, NOT proof of text-memory absorption.
    Fixed-step control retires after fixed_step generated tokens. Both pay their
    actual executed selection cost; no reference-answer statistics are used.
    """
    marker=dict(retired=False,retired_at=None,visual_mass=[],generated_steps=0,
                retirement_trigger='fixed_step' if variant=='fixed' else 'decode_last_layer_visual_attention_mass',
                absorption_not_causally_established=True,fixed_step=int(fixed_step) if variant=='fixed' else None)
    if variant=='fixed':return marker,{},None
    start,end=int(prep['img_start']),int(prep['img_end'])
    i=len(engine.text.layers)-1; module=engine.text.layers[i].self_attn
    latest={}
    def hook(mod,args,kwargs):
        hidden=kwargs.get('hidden_states',args[0] if args else None)
        if hidden.shape[1]!=1 or marker['retired']:return
        q=_q(mod,hidden,*kwargs['position_embeddings'])
        cache=kwargs['past_key_values'].layers[i]
        from transformers.models.qwen3_vl.modeling_qwen3_vl import repeat_kv
        keys=repeat_kv(cache.keys,mod.num_key_value_groups)
        p=(q.float()@keys.float().transpose(-1,-2)*mod.scaling).softmax(-1)
        # Diagnostic reads existing cache, excludes current unappended key.
        marker['visual_mass'].append(float(p[...,start:end].sum(-1).mean()))
        marker['generated_steps']+=1
        latest['trigger']=marker['visual_mass'][-1]<=threshold
    handle=module.register_forward_pre_hook(hook,with_kwargs=True)
    return marker,latest,handle


def _decode_step_loop(engine,state,cap,fixed,after_step=None):
    ids=[];logits=state.logits
    for step in range(cap):
        token=int(logits.argmax(-1).item())
        if not fixed and token in engine.eos_ids:break
        ids.append(token)
        if len(ids)>=cap:break
        p=state.prefill_max_pos+1+step
        cp=state.cache.get_seq_length()
        out=engine.text(input_ids=torch.tensor([[token]],device=logits.device),
            position_ids=torch.full((3,1,1),p,dtype=torch.long,device=logits.device),
            attention_mask=torch.ones(1,cp+1,dtype=torch.long,device=logits.device),
            past_key_values=state.cache,cache_position=torch.tensor([cp],device=logits.device))
        logits=engine.model.lm_head(out.last_hidden_state[:,-1:])
        state.decode_positions.append(p)
        if after_step is not None:after_step(step)
    return ids,engine.tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)


def clear_prefix_cache(engine):
    engine._research20_prefix_cache={}


def _shared_prefill(engine,packet,variant):
    """Exact causal image-prefix reuse across actual different questions.

    First requests pay a full prefill; no hidden amortization. Input V/DS is
    still freshly encoded by the caller unless it explicitly shares that cost.
    Cache is limited to one image per variant to bound persistent GPU memory.
    """
    prep,V,DS=packet['prep'],packet['V'],packet['DS']
    start,end=int(prep['img_start']),int(prep['img_end'])
    signature=(packet.get('source_image_sha256'),tuple(prep['ids'][0,:end].tolist()))
    if signature[0] is None:raise ValueError('Shared prefix requires an input image SHA')
    stores=getattr(engine,'_research20_prefix_cache',{})
    stored=stores.get(variant)
    hit=stored is not None and stored['signature']==signature
    if not hit:
        with (capture_queries(engine,start,end) if variant!='full' else nullcontext({})) as probes:
            state=engine.prefill(prep,V,DS,None,deepstack=True)
        saved=copy.deepcopy(state.cache);saved.crop(end)
        stores[variant]=dict(signature=signature,cache=saved,uses=1)
        engine._research20_prefix_cache=stores
    else:
        from model.native_qwen3 import PrefillState
        saved=stored['cache'];cache=copy.deepcopy(saved);stored['uses']+=1
        pos=engine.positions_full(prep)[0];length=prep['ids'].shape[1]
        with (capture_queries(engine,0,0,position_offset=end) if variant!='full' else nullcontext({})) as probes:
            output=engine.text(input_ids=prep['ids'][:,end:],position_ids=pos[:,:,end:],
                past_key_values=cache,cache_position=torch.arange(end,length,device=V.device),
                attention_mask=torch.ones(1,length,device=V.device,dtype=torch.long),use_cache=True)
        state=PrefillState(cache=output.past_key_values,
            logits=engine.model.lm_head(output.last_hidden_state[:,-1:]),n_vis=len(V),
            keep_idx=torch.arange(len(V),device=V.device),keep_seq=torch.arange(length,device=V.device),
            seq_full=length,lk=length,rope_delta=int(pos.max())+1-length,pos_mode='mrope3d',
            deepstack=True,prefill_max_pos=int(pos.max()),layer_calls_prefill=len(engine.text.layers),
            positions_prefill=pos,ds_lengths=[len(V)]*3)
    return state,probes,dict(shared_prefix_hit=hit,shared_prefix_uses=stores[variant]['uses'],
                             shared_prefix_resident_bytes=_cache_bytes(stores[variant]['cache']),
                             prefix_causal_identity_required=True)


def _graft_prefill(engine,packet,k,variant):
    """Factorial diagnostic: source of text KV and visual KV independently.

    Dense visual cache graft is deliberately charged TWO prefills. It is not a
    deployable compression result. First-token logits always originate in the
    same text path as its text cache, preventing hidden full-logit substitution.
    """
    prep,V,DS=packet['prep'],packet['V'],packet['DS']
    keep=torch.linspace(0,len(V)-1,min(k,len(V)),device=V.device).round().long().unique()
    start,end=int(prep['img_start']),int(prep['img_end'])
    if variant=='dense_pruned':
        dense=engine.prefill(prep,V,DS,None,deepstack=True)
        seq=engine.keep_sequence(prep,keep)
        for layer in dense.cache.layers:
            layer.keys=layer.keys[:,:,seq].contiguous();layer.values=layer.values[:,:,seq].contiguous()
        dense.lk=len(seq);dense.rope_delta=dense.prefill_max_pos+1-dense.lk
        return dense,dict(diagnostic_only=True,prefill_passes=1,first_token_source='dense')
    hard=engine.prefill(prep,V,DS,keep,deepstack=True)
    if variant=='hard':return hard,dict(diagnostic_only=True,prefill_passes=1,first_token_source='compressed')
    dense=engine.prefill(prep,V,DS,None,deepstack=True)
    for h,d in zip(hard.cache.layers,dense.cache.layers):
        h.keys=torch.cat([h.keys[:,:,:start],d.keys[:,:,start:end],h.keys[:,:,start+len(keep):]],2)
        h.values=torch.cat([h.values[:,:,:start],d.values[:,:,start:end],h.values[:,:,start+len(keep):]],2)
    hard.lk=hard.cache.get_seq_length();hard.rope_delta=hard.prefill_max_pos+1-hard.lk
    return hard,dict(diagnostic_only=True,prefill_passes=2,first_token_source='compressed',
                     graft_dense_visual_kv=True,compressed_text_kv=True,visual_kv_per_layer=len(V))


@torch.inference_mode()
def infer_packet(engine, packet, arm, cap=128, fixed=False):
    config={'key':arm} if isinstance(arm,str) else dict(arm)
    key=config['key']; variant=config.get('variant','method'); k=int(config.get('k',256))
    prep,V,DS=packet['prep'],packet['V'],packet['DS']
    device=V.device
    _sync(device); begun=time.perf_counter()
    audit={};summaries={};probes={}
    if key=='freeze':
        with freeze_visual_layers(engine,int(prep['img_start']),int(prep['img_end']),
                                  after=3,compute_control=variant=='compute_control'):
            state=engine.prefill(prep,V,DS,None,deepstack=True)
        audit=dict(frozen_after_native_deepstack=True,visual_queries_computed=variant=='compute_control',
                   visual_kv_per_layer=len(V),first_token_from_dense_prefill=False)
    elif key=='causal_order':
        state,audit=ordered_prefill(engine,packet,k,variant,int(config.get('seed',11)))
    elif key=='graft':
        state,audit=_graft_prefill(engine,packet,k,variant)
    elif key=='shared_prefix':
        state,probes,audit=_shared_prefill(engine,packet,variant)
    else:
        with (capture_queries(engine,prep['img_start'],prep['img_end'])
              if key not in ('moments','phase') else nullcontext({})) as probes:
            state=engine.prefill(prep,V,DS,None,deepstack=True)
    _sync(device); prefill_done=time.perf_counter()
    if key in ('influence','moments','value_refit','phase','attention_kv','importance_sample'):
        summaries,audit=compact_cache(engine,state,probes,prep,key,k,variant,int(config.get('seed',11)))
    elif key=='shared_prefix' and variant!='full':
        _,ca=compact_cache(engine,state,probes,prep,'attention_kv',k)
        audit.update(ca)
    elif key not in ('freeze','causal_order','graft','lazy_retrieval','retirement','shared_prefix'):
        raise ValueError(f'Unsupported decoder intervention {key}')
    _sync(device); selection_done=time.perf_counter()
    if key=='lazy_retrieval':
        with lazy_retrieval(engine,state,probes,prep,k,certificate=variant=='method',
                            debug_selection_identity=bool(config.get('debug_selection_identity',False))) as (ca,stats):
            ids,text=engine.decode(state,int(cap),ignore_eos=bool(fixed))
        audit.update(ca);audit.update(stats)
        audit['retrieval_cost_charged_to_decode']=True
    elif key=='retirement':
        marker,latest,handle=decode_retirement(engine,state,probes,prep,k,variant,
                                              fixed_step=int(config.get('fixed_step',1)))
        def after_step(step):
            if variant=='fixed' and not marker['retired']:
                marker['generated_steps']=step+1
                latest['trigger']=marker['generated_steps']>=int(config.get('fixed_step',1))
            if latest.get('trigger') and not marker['retired']:
                _,ca=compact_cache(engine,state,probes,prep,'attention_kv',k)
                audit.update(ca);marker['retired']=True;marker['retired_at']=step+1
        try:ids,text=_decode_step_loop(engine,state,int(cap),bool(fixed),after_step)
        finally:
            if handle is not None:handle.remove()
        audit.update(marker);audit['retirement_overhead_charged_to_decode']=True
    elif summaries:
        with moment_bias(engine,summaries):
            ids,text=engine.decode(state,int(cap),ignore_eos=bool(fixed))
    else:
        ids,text=engine.decode(state,int(cap),ignore_eos=bool(fixed))
    _sync(device); done=time.perf_counter()
    return dict(text=text,token_ids=ids,truncated=len(ids)>=cap,elapsed_ms=(done-begun)*1000,
                stages_ms=dict(prefill=(prefill_done-begun)*1000,selector=(selection_done-prefill_done)*1000,
                               decode=(done-selection_done)*1000),
                audit=dict(audit,answer_in_selection=False,deepstack=True,native_mrope=True,
                           probe_capture_charged_to_prefill=bool(probes),cache_length=state.cache.get_seq_length(),
                           input_visual_tokens=int(prep['n_vis']),kind='decoder_kv_screen'),
                actual_visual_count=int(audit.get('visual_kv_per_layer',audit.get('actual_visual_count',len(V)))),
                source_visual_count=len(V),ds_lengths=[len(V)]*3,answer_in_selection=False,
                fixed_generation_length=bool(fixed),execution_batch_size=1,
                cached_generation_ms=(done-begun)*1000,generation_ready_perf_counter=done,
                metadata=dict(decoder_key=key,decoder_variant=variant))


def infer(engine,public,arm,cap,fixed,context=None):
    if context is None:
        from .common import prepare
        context=prepare(engine,public)
        fresh=True
    else:fresh=False
    result=infer_packet(engine,context,arm,cap,fixed)
    stages=dict(context.get('stages_ms',{})) if fresh else {}
    result['stages_ms']={**stages,**result['stages_ms']}
    result['elapsed_ms']+=sum(stages.values())
    result['audit']['preprocess_vision_fresh_in_this_call']=fresh
    result['audit']['quality_context_cache_used']=not fresh
    return result
