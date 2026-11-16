"""Answer-free representation interventions for the Research20 screen.

Each candidate changes an explicitly documented approximation. These operators
are experimental controls, not implementations claimed to reproduce a paper.
Float32 work tensors are cast back to the native stream dtype at the boundary.
No answer, teacher label, generated response, or fitted checkpoint is accepted.
"""
from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F


def _check(V, DS, budget, grid_shape):
    if V.ndim != 2 or len(DS) != 3 or any(x.shape != V.shape for x in DS):
        raise ValueError('Four aligned native streams required')
    n = len(V)
    if not 0 < budget <= n:
        raise ValueError('Budget outside source sequence')
    if grid_shape is None:
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError('Non-square source requires an explicit grid_shape')
        grid_shape = (side, side)
    if math.prod(grid_shape) != n:
        raise ValueError('Grid does not cover all native source tokens')
    return tuple(map(int, grid_shape))


def _sketch(x, dims=48):
    """Fixed evenly spaced channel sketch; not a learned or answer-aware map."""
    indices = torch.linspace(0, x.shape[1]-1, min(dims, x.shape[1]), device=x.device).round().long()
    return x[:, indices].float()


def _coords(hw, device):
    h, w = hw
    return torch.stack(torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij'), -1).reshape(-1, 2).float()


def uniform_anchors(n, budget, hw, device):
    if budget == n:
        return torch.arange(n, device=device)
    h,w = hw
    ah = max(1, min(h, int(round(math.sqrt(budget*h/w)))))
    aw = max(1, min(w, budget//ah))
    rows = torch.linspace(0, h-1, ah, device=device).round().long()
    cols = torch.linspace(0, w-1, aw, device=device).round().long()
    anchors = (rows[:, None]*w+cols[None]).flatten().unique(sorted=True)
    if len(anchors) < budget:
        # Fill deterministically by spatial max-min, never a content score.
        xy = _coords(hw, device)
        d = torch.cdist(xy, xy[anchors]).amin(1)
        d[anchors] = -1
        extra=[]
        for _ in range(budget-len(anchors)):
            i=d.argmax(); extra.append(i)
            d=torch.minimum(d,(xy-xy[i]).square().sum(1).sqrt()); d[i]=-1
        anchors=torch.cat((anchors,torch.stack(extra))).sort().values
    return anchors[:budget]


def _spatial_assignment(n, anchors, hw):
    xy = _coords(hw, anchors.device)
    return torch.cdist(xy, xy[anchors]).argmin(1)


def _hard_matrix(labels, k):
    return F.one_hot(labels, k).float().T


def _assignment(features, anchors, hw, *, mode='raw', neighbours=4):
    """Local, row-normalized aggregation matrix [K,N]."""
    xy = _coords(hw, features.device)
    spatial = torch.cdist(xy, xy[anchors])
    local = spatial.topk(min(neighbours, len(anchors)), largest=False).indices
    x = _sketch(features)
    if mode == 'deflate':
        centered=x-x.mean(0,keepdim=True)
        # Fixed power iteration avoids backend-random randomized SVD.
        direction=centered.square().sum(0).sqrt().clamp_min(1e-6)
        direction=F.normalize(direction,dim=0)
        for _ in range(5):
            direction=F.normalize(centered.T@(centered@direction),dim=0)
        x=centered-(centered@direction)[:,None]*direction[None]
    elif mode == 'random_deflate':
        centered=x-x.mean(0,keepdim=True)
        direction=F.normalize(torch.cos(torch.arange(x.shape[1],device=x.device).float()*1.618),dim=0)
        x=centered-(centered@direction)[:,None]*direction[None]
    elif mode not in ('raw','given'):
        raise ValueError(mode)
    z=F.normalize(x,dim=1)
    scores=(z[:,None,:]*z[anchors[local]]).sum(-1)
    weights=(scores*4).softmax(-1)
    B=torch.zeros((len(features),len(anchors)),device=x.device,dtype=torch.float32)
    B.scatter_(1,local,weights)
    # Every receiving anchor contributes to its own content and remains nonempty.
    B[anchors]=0; B[anchors,torch.arange(len(anchors),device=x.device)]=1
    A=B.T
    return A/A.sum(1,keepdim=True).clamp_min(1e-8), B


def _apply(A, streams):
    return [(A@x.float()).to(x.dtype) for x in streams]


def _result(anchors, out, name, **metadata):
    order=anchors.argsort(); anchors=anchors[order]
    return dict(keep=anchors.long(),V=out[0][order],DS=[x[order] for x in out[1:]],
                metadata=dict(representation=name,training_samples=0,training_updates=0,
                              answer_in_selection=False,**metadata))


def _two_representatives(streams, budget, hw, variant):
    n=len(streams[0]); device=streams[0].device
    if budget%2:
        raise ValueError('Two-representative control requires even budget')
    centers=uniform_anchors(n,budget//2,hw,device)
    labels=_spatial_assignment(n,centers,hw)
    reps=[]; output=[[] for _ in streams]
    for c in range(len(centers)):
        members=(labels==c).nonzero().flatten()
        if len(members)<2:
            raise ValueError('Each second-moment cluster must contain two distinct native positions')
        z=_sketch(streams[0][members]); z=z-z.mean(0,keepdim=True)
        direction=F.normalize(z.square().sum(0).sqrt().clamp_min(1e-8),dim=0)
        for _ in range(4): direction=F.normalize(z.T@(z@direction),dim=0)
        values=z@direction
        lo=values.argmin(); hi=values.argmax()
        if lo==hi: lo=torch.tensor(0,device=device); hi=torch.tensor(1,device=device)
        reps.extend((members[lo],members[hi]))
        coeff=values/(values.square().mean().sqrt().clamp_min(1e-8))
        principal_coeff=coeff
        if variant=='random':
            coeff=torch.cos(torch.arange(len(members),device=device).float()*2.399963)
            coeff=(coeff-coeff.mean())/coeff.std(unbiased=False).clamp_min(1e-8)
        for j,stream in enumerate(streams):
            x=stream[members].float(); mean=x.mean(0)
            if variant=='medoids': pair=x[torch.stack((lo,hi))]
            elif variant=='mean': pair=mean[None].expand(2,-1)
            elif variant in ('candidate','random'):
                residual=(x-mean).T@coeff/len(members)
                if variant=='random':
                    reference=(x-mean).T@principal_coeff/len(members)
                    residual=residual*reference.norm()/residual.norm().clamp_min(1e-8)
                pair=torch.stack((mean-residual,mean+residual))
            else: raise ValueError(variant)
            output[j].append(pair.to(stream.dtype))
    return _result(torch.stack(reps),[torch.cat(x) for x in output],'two_representatives',variant=variant,
                   cluster_count=len(centers),preserves_cluster_mean=True,
                   second_moment_scope='rank-one projected; not complete covariance',
                   native_extreme_control_is_kmedoids=False)


def _graph_anchors(V,budget,hw,variant):
    """Grid-edge inter-region contrast, with explicit simple-score controls.

    This is a graph-boundary screen, not exact effective resistance or a proof
    that an edge is a semantic relation. Never call it a graph-cut guarantee.
    """
    n=len(V); device=V.device; h,w=hw
    x=F.normalize(_sketch(V),dim=1)
    index=torch.arange(n,device=device).reshape(h,w)
    left=torch.cat((index[:,:-1].reshape(-1),index[:-1,:].reshape(-1)))
    right=torch.cat((index[:,1:].reshape(-1),index[1:,:].reshape(-1)))
    edge=(x[left]-x[right]).square().sum(-1)
    coarse=uniform_anchors(n,max(4,budget//8),hw,device)
    labels=_spatial_assignment(n,coarse,hw)
    crossing=labels[left]!=labels[right]
    if variant=='candidate':
        # Rare cross-region edges receive more weight than dense boundaries.
        pair=torch.minimum(labels[left],labels[right])*len(coarse)+torch.maximum(labels[left],labels[right])
        count=torch.bincount(pair,minlength=len(coarse)**2).float()
        weights=edge*crossing/count[pair].clamp_min(1)
    elif variant=='edge': weights=edge
    elif variant=='degree': weights=torch.ones_like(edge)
    elif variant=='random': weights=torch.sin(torch.arange(len(edge),device=device).float()*12.9898).abs()
    else: raise ValueError(variant)
    score=torch.zeros(n,device=device); score.scatter_add_(0,left,weights);score.scatter_add_(0,right,weights)
    fixed=uniform_anchors(n,budget//2,hw,device); score[fixed]=-torch.inf
    chosen=score.topk(budget-len(fixed)).indices
    return torch.cat((fixed,chosen)).sort().values


def _tree_labels(streams,budget,hw,variant):
    """Binary spatial refinement (not four-way splitting with impossible K)."""
    device=streams[0].device;h,w=hw
    zs=[_sketch(x).reshape(h,w,-1) for x in streams]
    if variant=='main': zs=zs[:1]
    if variant not in ('candidate','main','uniform','random'):
        raise ValueError(variant)
    normalized=[(z/z.std((0,1),unbiased=False).clamp_min(1e-3)).cpu() for z in zs]
    def node(r0,r1,c0,c1):
        area=(r1-r0)*(c1-c0)
        if area==1: score=-1.
        elif variant=='uniform': score=float(area)
        elif variant=='random': score=math.sin((r0*71+r1*53+c0*37+c1*19)*1.2345)**2
        else:
            score=max(float((z[r0:r1,c0:c1]-z[r0:r1,c0:c1].mean((0,1))).square().sum()) for z in normalized)
        return [score,r0,r1,c0,c1]
    nodes=[node(0,h,0,w)]
    while len(nodes)<budget:
        i=max(range(len(nodes)),key=lambda j:nodes[j][0]);_,r0,r1,c0,c1=nodes.pop(i)
        if r1-r0>=c1-c0 and r1-r0>1:
            m=(r0+r1)//2;children=((r0,m,c0,c1),(m,r1,c0,c1))
        elif c1-c0>1:
            m=(c0+c1)//2;children=((r0,r1,c0,m),(r0,r1,m,c1))
        else: raise RuntimeError('Refinement exhausted before budget')
        nodes.extend(node(*v) for v in children)
    labels=torch.empty((h,w),device=device,dtype=torch.long);anchors=[]
    for i,(_,r0,r1,c0,c1) in enumerate(nodes):
        labels[r0:r1,c0:c1]=i;anchors.append(((r0+r1-1)//2)*w+(c0+c1-1)//2)
    return labels.flatten(),torch.tensor(anchors,device=device)


@torch.no_grad()
def compress_features(idea_id,V,DS,budget=256,grid_shape=None,variant='candidate',projected_geometry=None):
    """Return selected V/DS/keep/metadata; caller wraps with common.packet.

    ID 01 is a pre-encoder intervention and must use prepare_packed below.
    E04/E05/E10 use prepare_special; E08 is the separately trained transport.
    """
    budget=int(budget);hw=_check(V,DS,budget,grid_shape);streams=[V,*DS];n=len(V)
    if int(idea_id) in (1,4,5,8,10):
        raise ValueError('This candidate needs its explicit native preparation or trained transport path')
    if budget==n:
        return _result(torch.arange(n,device=V.device),streams,'identity',variant=variant)
    anchors=uniform_anchors(n,budget,hw,V.device)
    if int(idea_id)==2:
        matrices=[]
        for stream in streams:
            source=stream if variant=='candidate' else V
            A,_=_assignment(source,anchors,hw)
            if variant=='spatial': A=_hard_matrix(_spatial_assignment(n,anchors,hw),budget);A=A/A.sum(1,keepdim=True)
            if variant=='permuted' and stream is not V: A=A.roll(1,0)
            if variant not in ('candidate','shared','spatial','permuted'): raise ValueError(variant)
            matrices.append(A)
        out=[(A@x.float()).to(x.dtype) for A,x in zip(matrices,streams)]
        return _result(anchors,out,'stream_specific_assignments',variant=variant)
    if int(idea_id)==3:
        return _two_representatives(streams,budget,hw,variant)
    if int(idea_id)==6:
        anchors=_graph_anchors(V,budget,hw,variant);A,_=_assignment(V,anchors,hw)
        return _result(anchors,_apply(A,streams),'graph_boundary_bridge_screen',variant=variant,
                       exact_graph_cut=False,semantic_relation_guarantee=False)
    if int(idea_id)==7:
        mode={'candidate':'deflate','raw':'raw','random':'random_deflate','payload':'deflate'}.get(variant)
        if mode is None: raise ValueError(variant)
        A,_=_assignment(V,anchors,hw,mode=mode)
        out=_apply(A,streams)
        if variant=='payload':
            # Explicit destructive payload control; main stream only.
            z=_sketch(V);z=z-z.mean(0,keepdim=True)
            d=F.normalize(z.square().sum(0).sqrt().clamp_min(1e-6),dim=0)
            for _ in range(5):d=F.normalize(z.T@(z@d),dim=0)
            indices=torch.linspace(0,V.shape[1]-1,min(48,V.shape[1]),device=V.device).round().long()
            payload=V.float().clone();payload[:,indices]-=(z@d)[:,None]*d
            out[0]=(A@payload).to(V.dtype)
        return _result(anchors,out,'metric_payload_decoupling',variant=variant)
    if int(idea_id)==9:
        labels,anchors=_tree_labels(streams,budget,hw,variant)
        A=_hard_matrix(labels,budget);A=A/A.sum(1,keepdim=True)
        return _result(anchors,_apply(A,streams),'multistream_spatial_refinement',variant=variant,
                       split_type='binary_longest_axis',full_encoder_cost=True)
    raise ValueError(f'Unknown representation candidate {idea_id}')


@torch.no_grad()
def prepare_packed(engine,public,budget=256,variant='source',side=1024):
    """Actual pixel-row packing before patch embedding, without interpolation.

    Only rectangular Cartesian row/column packs are supported, so source order
    and each native 2x2 merger group are preserved. `source` restores native
    source absolute/RoPE in ViT and original mRoPE in the LLM. `packed` uses the
    compact grid in both. This explicitly differs from feature-only selection.
    No full high-resolution vision forward is executed.
    """
    from . import common
    from scripts.context_substitution.encoder import encode_context
    if set(public)!=common.PUBLIC: raise ValueError('Only public inference fields allowed')
    if variant not in ('source','packed'):raise ValueError(variant)
    common.sync();start=time.perf_counter()
    if common.native.sha256(public['image_path'])!=public['image_sha256']:raise ValueError('Source image changed')
    message=common.message_for(public)
    with common.native.low_resolution(engine,side):
        prep=engine.prepare(message,common.old.dataset_name(public['dataset']))
    visual=engine.inner.visual;ms=int(visual.spatial_merge_size)
    t,h,w=map(int,prep['gthw'][0]);gh,gw=h//ms,w//ms;n=gh*gw
    if t!=1 or h%ms or w%ms:raise ValueError('Static divisible image grid required')
    target=math.isqrt(budget)
    if target*target!=budget or target>min(gh,gw):raise ValueError('Packing requires feasible square merged budget')
    pv=prep['pv'];group=pv.reshape(n,ms*ms,-1).float()
    energy=group.var((1,2),unbiased=False).reshape(gh,gw)
    rows=energy.sum(1).topk(target).indices.sort().values
    cols=energy.sum(0).topk(target).indices.sort().values
    keep=(rows[:,None]*gw+cols[None]).flatten()
    patch_keep=(keep[:,None]*ms*ms+torch.arange(ms*ms,device=keep.device)[None]).flatten()
    common.sync();prepared=time.perf_counter()
    if variant=='source':
        enc=encode_context(visual,prep,keep,mode='drop');v,ds=enc.V,list(enc.DS)
        # Placeholder source lattice only supports common.packet bookkeeping;
        # no uncomputed features are exposed as a valid full-model cache.
        V=torch.zeros((n,v.shape[1]),device=v.device,dtype=v.dtype);V[keep]=v
        DS=[]
        for d in ds:
            expanded=torch.zeros_like(V);expanded[keep]=d;DS.append(expanded)
        active_keep=keep
    else:
        seq=engine.keep_sequence(prep,keep)
        packed=dict(prep);packed['ids']=prep['ids'][:,seq]
        packed['gthw']=torch.tensor([[1,target*ms,target*ms]],device=prep['gthw'].device,dtype=prep['gthw'].dtype)
        packed['pv']=pv[patch_keep];packed['n_vis']=budget
        packed['img_end']=packed['img_start']+budget
        packed['inputs']=dict(prep['inputs'],input_ids=packed['ids'],image_grid_thw=packed['gthw'],pixel_values=packed['pv'])
        V,DS=engine.encode(packed);prep=packed;v,ds=V,DS
        active_keep=torch.arange(budget,device=V.device)
    common.sync();encoded=time.perf_counter()
    ids=engine.tok(message[-1]['value'],add_special_tokens=True,return_tensors='pt',truncation=False)['input_ids']
    if not 0<len(ids[0])<=4096:raise ValueError('Question token guard exceeded')
    q=engine.model.get_input_embeddings()(ids.to(V.device))[0].detach()
    ctx=dict(prep=prep,V=V,DS=DS,message=message,question_embeddings=q,question_token_ids=ids[0].cpu(),
             source_image_sha256=public['image_sha256'],public=public,dataset=public['dataset'],engine=engine,
             stages_ms=dict(preprocess=(prepared-start)*1000,vision=(encoded-prepared)*1000,query_embedding=0.),
             partial_source_lattice=variant=='source')
    p=common.packet(ctx,active_keep,V=v,DS=ds,metadata=dict(representation='pixel_cartesian_packing',variant=variant,
        source_patch_groups=n,encoded_patch_groups=budget,source_group_indices=keep.cpu().tolist(),
        source_rows=rows.cpu().tolist(),source_columns=cols.cpu().tolist(),complete_high_resolution_encoding=False,
        interpolation_after_selection=False,training_samples=0,training_updates=0,answer_in_selection=False))
    return ctx,p


def _native_patch_geometry(visual, n, active_groups, device):
    """Native merge-group-major patch indices and same-phase local neighbors."""
    ms=int(visual.spatial_merge_size);groups=n//(ms*ms);side=math.isqrt(groups)
    if groups*ms*ms!=n or side*side!=groups:
        raise ValueError('Current native screen requires one square source image')
    gkeep=uniform_anchors(groups,active_groups,(side,side),device)
    phase=torch.arange(ms*ms,device=device)
    keep=(gkeep[:,None]*ms*ms+phase[None]).flatten()
    xy=_coords((side,side),device)
    near=torch.cdist(xy,xy[gkeep]).topk(min(4,len(gkeep)),largest=False).indices
    local=(near[:,None,:]*ms*ms+phase[None,:,None]).reshape(n,-1)
    return keep,local


def _vision_ffn_context(visual,variant,audit,active_fraction=.5):
    from contextlib import contextmanager
    @contextmanager
    def manager():
        originals=[]; geometry={}
        try:
            for layer,block in enumerate(visual.blocks):
                if layer<8: continue
                mlp=block.mlp;original=mlp.forward;originals.append((mlp,original))
                def forward(x,*args,_original=original,_layer=layer,**kwargs):
                    if x.ndim!=2:raise ValueError('Vision FFN expected patch-row matrix')
                    n=len(x);groups=n//int(visual.spatial_merge_size)**2
                    if variant=='full':
                        out=_original(x,*args,**kwargs);active=n
                    else:
                        key=(n,str(x.device))
                        if key not in geometry:
                            geometry[key]=_native_patch_geometry(visual,n,max(1,int(groups*active_fraction)),x.device)
                        keep,local=geometry[key]
                        values=_original(x[keep],*args,**kwargs);active=len(keep)
                        if variant=='skip':
                            out=torch.zeros_like(x);out[keep]=values
                        elif variant=='nearest':
                            out=values[local[:,0]];out[keep]=values
                        elif variant=='candidate':
                            z=F.normalize(_sketch(x,32),dim=1);zk=z[keep]
                            weights=((z[:,None]*zk[local]).sum(-1)*4).softmax(-1)
                            out=(values[local].float()*weights[...,None]).sum(1).to(x.dtype)
                            out[keep]=values
                        else:raise ValueError(variant)
                    audit.append(dict(layer=_layer,dense_patch_rows=n,executed_patch_rows=active,
                                      approximation=variant,attention_patch_rows=n))
                    return out
                mlp.forward=forward
            yield
        finally:
            for module,original in originals:module.forward=original
    return manager()


def pack_three_bit(x,group_size=128):
    """Symmetric seven-level quantization plus real 3-bit payload packing.

    Three bytes store eight codes. Scales are serialized FP16 per contiguous
    channel group. The payload is a real bytes object, not a tensor pretending
    to have a lower bit width. No entropy coding or network time is fabricated.
    """
    if x.ndim!=2 or x.shape[1]%group_size or x.numel()%8:
        raise ValueError('3-bit codec requires a compatible native feature width')
    grouped=x.float().reshape(-1,group_size)
    scale=(grouped.abs().amax(-1)/3).clamp_min(2**-14).half()
    # Use exactly the serialized/dequantized scale for both encoder and decoder.
    code=(grouped/scale.float()[:,None]).round().clamp(-3,3).to(torch.int32)+3
    eight=code.reshape(-1,8)
    shifts=torch.arange(8,device=x.device,dtype=torch.int32)*3
    packed=(eight<<shifts).sum(1)
    octets=torch.stack((packed&255,(packed>>8)&255,(packed>>16)&255),1).to(torch.uint8)
    scale_bytes=scale.cpu().numpy().tobytes()
    codes_bytes=octets.cpu().numpy().tobytes()
    payload=scale_bytes+codes_bytes
    info=dict(shape=list(x.shape),group_size=group_size,scale_bytes=len(scale_bytes),
              code_bytes=len(codes_bytes),total_bytes=len(payload),bits=3,
              quantization_levels=7,scale_dtype='float16',network_transfer_measured=False)
    return payload,info


def unpack_three_bit(payload,info,device,dtype):
    size=int(info['scale_bytes']);rows,channels=info['shape'];group=int(info['group_size'])
    scales=torch.frombuffer(bytearray(payload[:size]),dtype=torch.float16).to(device=device)
    octets=torch.frombuffer(bytearray(payload[size:]),dtype=torch.uint8).to(device=device).reshape(-1,3).to(torch.int32)
    packed=octets[:,0]|(octets[:,1]<<8)|(octets[:,2]<<16)
    shifts=torch.arange(8,device=device,dtype=torch.int32)*3
    code=((packed[:,None]>>shifts)&7).reshape(-1,group).float()-3
    return (code*scales.float()[:,None]).reshape(rows,channels).to(dtype)


@torch.no_grad()
def quantize_streams(V,DS,variant='candidate'):
    if variant not in ('candidate','independent','shuffled'):
        raise ValueError(variant)
    if len(DS)!=3 or any(d.shape!=V.shape for d in DS):raise ValueError('Four aligned native streams required')
    previous=torch.zeros_like(V,dtype=torch.float32);out=[];infos=[];payloads=[]
    for i,x in enumerate([V,*DS]):
        current=x.float()
        if variant=='candidate': current=current+previous
        elif variant=='shuffled': current=current+previous.roll(1,0)
        payload,info=pack_three_bit(current)
        reconstructed=unpack_three_bit(payload,info,x.device,x.dtype)
        previous=current-reconstructed.float()
        out.append(reconstructed);infos.append(info);payloads.append(payload)
    metadata=dict(codec='real_3bit_seven_level_group128',variant=variant,
                  input_bytes=sum(x.numel()*x.element_size() for x in [V,*DS]),
                  payload_bytes=sum(len(x) for x in payloads),per_stream=infos,
                  error_feedback_order=['V','DS0','DS1','DS2'],
                  exact_cancellation_claim=False,network_transfer_measured=False,
                  token_count_reduced=False,full_reconstructed_buffers_during_generation=True,
                  peak_runtime_memory_reduction_claim=False,training_samples=0,training_updates=0)
    # Serializing happened above; payload hashes preserve evidence without
    # retaining four large blobs for every answer.
    import hashlib
    metadata['payload_sha256']=[hashlib.sha256(p).hexdigest() for p in payloads]
    return out[0],out[1:],metadata


def _vision_landmark_context(visual,variant,audit):
    from contextlib import contextmanager
    @contextmanager
    def manager():
        originals=[]
        try:
            for layer,block in enumerate(visual.blocks):
                if layer<8:continue
                attn=block.attn;original=attn.forward;originals.append((attn,original))
                def forward(hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,
                            _attn=attn,_original=original,_layer=layer,**kwargs):
                    n=len(hidden_states)
                    if variant=='full':
                        out=_original(hidden_states,cu_seqlens,rotary_pos_emb,position_embeddings,**kwargs)
                        audit.append(dict(layer=_layer,query_rows=n,key_value_rows=n));return out
                    if variant!='candidate':raise ValueError(variant)
                    if len(cu_seqlens)!=2 or int(cu_seqlens[-1])!=n:
                        raise ValueError('Landmark probe supports one image; no silent multi-image mixing')
                    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
                    from scripts.context_substitution.encoder import _attend
                    q,k,v=_attn.qkv(hidden_states).reshape(n,3,_attn.num_heads,-1).permute(1,0,2,3).unbind(0)
                    q,k=apply_rotary_pos_emb_vision(q,k,*position_embeddings)
                    ms=int(visual.spatial_merge_size);ng=n//(ms*ms);side=math.isqrt(ng)
                    if side*side!=ng or side%2:raise ValueError('Even square native merged grid required')
                    def pool(tensor):
                        return tensor.reshape(side//2,2,side//2,2,ms*ms,*tensor.shape[1:]).mean((1,3)).reshape(n//4,*tensor.shape[1:])
                    kp,vp=pool(k),pool(v)
                    out=_attend(_attn,q,kp,vp)
                    audit.append(dict(layer=_layer,query_rows=n,key_value_rows=len(kp),
                                      key_pool_position='after_native_rope',uniform_cluster_mass=4,
                                      mlp_rows_unchanged=True))
                    return out
                attn.forward=forward
            yield
        finally:
            for module,original in originals:module.forward=original
    return manager()


@torch.no_grad()
def prepare_special(engine,public,idea_id,variant='candidate',budget=256):
    """Return (native context, packet) for candidates requiring real execution."""
    from . import common
    if int(idea_id)==1:return prepare_packed(engine,public,budget,variant)
    if int(idea_id)==4:
        audit=[]
        with _vision_ffn_context(engine.inner.visual,variant,audit):ctx=common.prepare(engine,public)
        p=common.packet(ctx,metadata=dict(representation='ffn_update_interpolation',variant=variant,
            mlp_audit=audit,full_attention_preserved=True,final_selection='all_native_tokens',
            training_samples=0,training_updates=0,previous_experiment_delta='interpolated updates versus zero skipped updates'))
        return ctx,p
    if int(idea_id)==5:
        ctx=common.prepare(engine,public)
        V,DS,metadata=quantize_streams(ctx['V'],ctx['DS'],variant)
        return ctx,common.packet(ctx,V=V,DS=DS,metadata=metadata)
    if int(idea_id)==10:
        if variant=='harddrop':
            # Same retained pixel groups as packing, explicitly a different
            # Q/MLP/output count, so this is a cost frontier control.
            ctx,p=prepare_packed(engine,public,budget,'source')
            p['metadata'].update(representation='landmark_attention_harddrop_control',
                                 matched_token_budget=False,matched_actual_cost=False)
            return ctx,p
        audit=[]
        with _vision_landmark_context(engine.inner.visual,variant,audit):ctx=common.prepare(engine,public)
        return ctx,common.packet(ctx,metadata=dict(representation='vision_landmark_kv',variant=variant,
            attention_audit=audit,all_query_and_mlp_rows_preserved=True,full_encoder_output_tokens=len(ctx['V']),
            matched_actual_cost=False,training_samples=0,training_updates=0,
            novelty_status='known_landmark_family; native cost-mechanism screen only'))
    raise ValueError('Only 01/04/05/10 require prepare_special')
