"""Fixed-native-QKV causal coarsening decomposition, CPU only.

Query-dependent prefix K/V are a diagnostic oracle with a different dataflow,
not one deployable compact cache. Rotated keys stay in the captured geometry.
"Future" means a later LLM source index, not an unavailable image or answer;
the entire input image is already known and its ViT is bidirectional.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from scripts.research20 import representations as reps


MODES = ('physical_unit_whole', 'physical_count_whole', 'prefix_count_whole',
         'physical_count_prefix', 'prefix_count_prefix')


def cluster_payload(keys, values, labels, count):
    """Original source order inside each hard cluster; padded rows have no mass."""
    groups = [(labels==j).nonzero().flatten() for j in range(count)]
    if any(len(x)==0 for x in groups): raise ValueError('Empty cluster')
    width=max(map(len,groups));indices=torch.zeros((count,width),dtype=torch.long)
    valid=torch.zeros((count,width),dtype=torch.bool)
    for j,group in enumerate(groups):indices[j,:len(group)]=group;valid[j,:len(group)]=True
    k=keys[:,indices].double()*valid[None,:,:,None]
    v=values[:,indices].double()*valid[None,:,:,None]
    size=valid.sum(1)
    return dict(indices=indices,valid=valid,size=size,
                key_prefix=k.cumsum(2),value_prefix=v.cumsum(2),
                keys=k.sum(2)/size[None,:,None],values=v.sum(2)/size[None,:,None])


def prefix_payload(payload, query_visual_rows):
    mass=((payload['indices'][None]<=query_visual_rows[:,None,None]) & payload['valid'][None]).sum(-1)
    j=torch.arange(len(payload['size']))[None].expand_as(mass)
    def read(x):
        selected=x.permute(1,2,0,3)[j,(mass-1).clamp_min(0)]
        selected=selected/mass.clamp_min(1)[:,:,None,None]
        return (selected*(mass>0)[:,:,None,None]).permute(0,2,1,3)
    return mass,read(payload['key_prefix']),read(payload['value_prefix'])


def readout(queries, keys, values, query_rows, scaling):
    """Dense mathematical FP64 attention, retaining every visible text row."""
    g=keys.shape[0];h=queries.shape[0]//g
    q=queries.double().reshape(g,h,len(query_rows),-1).permute(2,0,1,3)
    logits=torch.einsum('qghd,gtd->qght',q,keys.double())*scaling
    logits.masked_fill_(torch.arange(keys.shape[1])[None,None,None]>query_rows[:,None,None,None],-torch.inf)
    probabilities=logits.softmax(-1)
    output=torch.einsum('qght,gtd->qghd',probabilities,values.double())
    return output.reshape(len(query_rows),-1)


def approximate(queries, keys, values, query_rows, start, end, anchors, payload, scaling, mode):
    if mode not in MODES:raise ValueError(mode)
    g=keys.shape[0];h=queries.shape[0]//g
    q=queries.double().reshape(g,h,len(query_rows),-1).permute(2,0,1,3)
    text_rows=torch.cat((torch.arange(start),torch.arange(end,keys.shape[1])))
    text_logits=torch.einsum('qghd,gtd->qght',q,keys[:,text_rows].double())*scaling
    text_logits.masked_fill_(text_rows[None,None,None]>query_rows[:,None,None,None],-torch.inf)
    visible_mass,pk,pv=prefix_payload(payload,query_rows-start)
    physical=(anchors[None]+start<=query_rows[:,None])
    mass=visible_mass if mode.startswith('prefix_count') else physical*payload['size'][None]
    if mode=='physical_unit_whole':mass=physical.long()
    if mode.endswith('_prefix'):
        visual_logits=torch.einsum('qghd,qgkd->qghk',q,pk)*scaling
        visual_values=pv
    else:
        visual_logits=torch.einsum('qghd,gkd->qghk',q,payload['keys'])*scaling
        visual_values=payload['values']
    visual_logits+=mass.clamp_min(1).double().log()[:,None,None]
    visual_logits.masked_fill_(mass[:,None,None]==0,-torch.inf)
    maximum=torch.maximum(visual_logits.max(-1,keepdim=True).values,text_logits.max(-1,keepdim=True).values)
    av=(visual_logits-maximum).exp();at=(text_logits-maximum).exp()
    if mode.endswith('_prefix'):numerator=torch.einsum('qghk,qgkd->qghd',av,visual_values)
    else:numerator=torch.einsum('qghk,gkd->qghd',av,visual_values)
    numerator+=torch.einsum('qght,gtd->qghd',at,values[:,text_rows].double())
    return (numerator/(av.sum(-1,keepdim=True)+at.sum(-1,keepdim=True))).reshape(len(query_rows),-1)


def cpu_gates():
    generator=torch.Generator().manual_seed(317)
    g,h,d,n,start=2,2,4,12,2;end=start+n;total=end+3;k=4
    labels=torch.tensor([0,1,2,3,0,1,2,3,0,1,2,3]);anchors=torch.tensor([0,1,2,3])
    rows=torch.tensor([start,start+2,start+7,end-1,total-1])
    q=torch.randn(g*h,len(rows),d,generator=generator,dtype=torch.float64)
    keys=torch.randn(g,total,d,generator=generator,dtype=torch.float64)
    values=torch.randn(g,total,d,generator=generator,dtype=torch.float64)
    # Cluster-constant K/V make prefix counts exact, including text denominator.
    ck=torch.randn(g,k,d,generator=generator,dtype=torch.float64)
    cv=torch.randn(g,k,d,generator=generator,dtype=torch.float64)
    keys[:,start:end]=ck[:,labels];values[:,start:end]=cv[:,labels]
    payload=cluster_payload(keys[:,start:end],values[:,start:end],labels,k)
    exact=readout(q,keys,values,rows,d**-.5)
    prefix=approximate(q,keys,values,rows,start,end,anchors,payload,d**-.5,'prefix_count_whole')
    if not torch.allclose(exact,prefix,atol=1e-12,rtol=1e-12):raise AssertionError('Cluster-constant identity')
    plain=approximate(q,keys,values,rows,start,end,anchors,payload,d**-.5,'physical_count_whole')
    if (plain-exact).abs().max()<1e-4:raise AssertionError('Positive visibility mismatch control')
    mass,pk,pv=prefix_payload(payload,rows-start)
    if not torch.equal(mass.sum(1),(rows-start+1).clamp(max=n)):
        raise AssertionError('Visible source conservation')
    if not torch.isfinite(pk).all() or not torch.isfinite(pv).all():raise AssertionError('Zero-prefix handling')
    # Every support is visible for text queries: all count variants must alias.
    full_rows=torch.tensor([end,total-1]);tq=q[:,:2]
    aliases=[approximate(tq,keys,values,full_rows,start,end,anchors,payload,d**-.5,m) for m in MODES[1:]]
    if any(not torch.allclose(aliases[0],x,atol=1e-12,rtol=1e-12) for x in aliases[1:]):
        raise AssertionError('Suffix-query count/payload aliases')
    # Full-budget identity, arbitrary keys/values and GQA.
    keys=torch.randn(g,total,d,generator=generator,dtype=torch.float64)
    values=torch.randn(g,total,d,generator=generator,dtype=torch.float64)
    labels=torch.arange(n);anchors=labels.clone()
    p=cluster_payload(keys[:,start:end],values[:,start:end],labels,n)
    exact=readout(q,keys,values,rows,d**-.5)
    for m in MODES:
        a=approximate(q,keys,values,rows,start,end,anchors,p,d**-.5,m)
        if not torch.allclose(a,exact,atol=1e-12,rtol=1e-12):raise AssertionError('Full-budget identity')
    return dict(passed=True,checks=['cluster_constant_identity','positive_visibility_mismatch',
        'visible_mass_conservation','zero_prefix_finite','suffix_count_aliases','full_budget_GQA_identity'],
        synthetic_only=True)


def evaluate_capture(capture, output, *, visual_queries=64, budget=256, chunk=16):
    """Expected schema is explicitly validated; no dataset labels are consumed."""
    inclusive_began=time.perf_counter()
    row=torch.load(capture,map_location='cpu',weights_only=False)
    if row.get('natural_token_identity') is not True:
        raise ValueError('Unverified native capture identity')
    if row.get('native_output_is_post_o_proj') is not True:
        raise ValueError('Native attention output boundary is unverified')
    weight_source=None
    if 'o_proj_weight' not in row:
        weight_source=Path(capture).parent/row['o_proj_weight_path']
        if hashlib.sha256(weight_source.read_bytes()).hexdigest()!=row['o_proj_weight_file_sha256']:
            raise ValueError('Output projection storage identity')
        stored=torch.load(weight_source,map_location='cpu',weights_only=False)
        row['o_proj_weight']=stored['o_proj_weight'] if isinstance(stored,dict) else stored
        if isinstance(stored,dict) and stored.get('o_proj_bias') is not None:
            row['o_proj_bias']=stored['o_proj_bias']
    required=('queries','query_rows','keys','values','visual_start','visual_end','grid','scaling',
              'o_proj_weight','native_attention_outputs','parent_id','layer')
    absent=[k for k in required if k not in row]
    if absent:raise ValueError(f'Capture schema missing {absent}')
    q,qr,keys,values=row['queries'],row['query_rows'],row['keys'],row['values']
    start,end=int(row['visual_start']),int(row['visual_end']);n=end-start
    if keys.shape!=values.shape or q.ndim!=3 or keys.ndim!=3 or q.shape[1]!=len(qr):raise ValueError('QKV shape')
    if q.shape[0]%keys.shape[0] or q.shape[-1]!=keys.shape[-1]:raise ValueError('GQA shape')
    if not 0<=start<end<=keys.shape[1]:raise ValueError('Visual bounds')
    if qr.dtype!=torch.int64 or qr.ndim!=1 or bool(((qr<0)|(qr>=keys.shape[1])).any()):
        raise ValueError('Query source positions')
    if len(set(qr.tolist()))!=len(qr):raise ValueError('Duplicate captured query row')
    grid=tuple(row['grid'])
    if len(grid)!=2 or grid[0]*grid[1]!=n:raise ValueError('Native visual grid')
    if not 0<budget<=n or chunk<1 or visual_queries<1:raise ValueError('Evaluation sizes')
    for name in ('queries','keys','values','o_proj_weight','native_attention_outputs'):
        if not torch.isfinite(row[name]).all():raise ValueError(f'Nonfinite {name}')
    if not 0<float(row['scaling'])<float('inf'):raise ValueError('Attention scaling')
    anchors=reps.uniform_anchors(n,budget,grid,torch.device('cpu'))
    spatial=reps._spatial_assignment(n,anchors,grid)
    if not torch.equal(spatial[anchors],torch.arange(budget)):raise ValueError('Receiver membership')
    # A deterministic subset of spatial receivers; same source Q for both
    # layouts. Contiguous layout need not physically retain these Q rows.
    chosen=anchors[torch.linspace(0,len(anchors)-1,min(visual_queries,len(anchors))).round().long()]+start
    chosen=torch.cat((chosen,qr[qr>=end]));lookup={int(r):i for i,r in enumerate(qr)}
    selected=torch.tensor([lookup[int(r)] for r in chosen]);q=q[:,selected]
    native=row['native_attention_outputs'][selected].double();wo=row['o_proj_weight'].double()
    if native.shape!=(len(chosen),q.shape[0]*q.shape[-1]) or wo.shape!=(native.shape[1],native.shape[1]):
        raise ValueError('Native/output projection shape')
    if row.get('o_proj_bias') is not None:
        if row['o_proj_bias'].shape!=(native.shape[1],) or not torch.isfinite(row['o_proj_bias']).all():
            raise ValueError('Native output projection bias')
    layouts={ 'spatial':(spatial,anchors)}
    contiguous=torch.div(torch.arange(n)*budget,n,rounding_mode='floor')
    ends=torch.stack([(contiguous==j).nonzero().flatten()[-1] for j in range(budget)])
    layouts['contiguous_end']=(contiguous,ends)
    outputs=[];began=time.perf_counter()
    for layout,(labels,receivers) in layouts.items():
        payload=cluster_payload(keys[:,start:end],values[:,start:end],labels,budget)
        for offset in range(0,len(chosen),chunk):
            sl=slice(offset,offset+chunk);query=q[:,sl];positions=chosen[sl]
            target=readout(query,keys,values,positions,row['scaling'])
            target_projected=target@wo.T
            if row.get('o_proj_bias') is not None:
                target_projected+=row['o_proj_bias'].double()
            predictions={mode:approximate(query,keys,values,positions,start,end,receivers,payload,row['scaling'],mode)
                         for mode in MODES}
            pre_errors={mode:(x-target).square().sum(-1) for mode,x in predictions.items()}
            post_errors={mode:((x-target)@wo.T).square().sum(-1) for mode,x in predictions.items()}
            for j,pos in enumerate(positions):
                errors={mode:dict(pre_Wo_squared_norm=float(pre_errors[mode][j]),
                                 post_Wo_squared_norm=float(post_errors[mode][j])) for mode in MODES}
                aliases=max((predictions[m][j]-predictions[MODES[1]][j]).abs().max().item() for m in MODES[2:])
                if int(pos)>=end and aliases>1e-10:raise AssertionError('Native suffix decomposition alias')
                outputs.append(dict(parent_id=row['parent_id'],layer=row['layer'],layout=layout,
                    query_row=int(pos),query_phase='visual' if int(pos)<end else 'prompt_text',
                    source_query_held_fixed=True,query_is_layout_receiver=bool((receivers+start==pos).any()),
                    dense_output_squared_norm=float(target_projected[j].square().sum()),
                    dense_FP64_minus_native_BF16_squared_norm=float((target_projected[j]-native[offset+j]).square().sum()),
                    mode_errors=errors,count_variant_max_alias_error=aliases if int(pos)>=end else None))
    result=dict(state='complete_fixed_QKV_diagnostic',capture=str(Path(capture).resolve()),
        capture_sha256=hashlib.sha256(Path(capture).read_bytes()).hexdigest(),budget=budget,
        o_proj_storage_path=None if weight_source is None else str(weight_source.resolve()),
        o_proj_storage_sha256=None if weight_source is None else hashlib.sha256(weight_source.read_bytes()).hexdigest(),
        operator_source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (Path(__file__),Path(reps.__file__))},torch_version=torch.__version__,
        cpu_gate=cpu_gates(),arithmetic='CPU explicit FP64; does not reproduce BF16 fused native SDPA',
        selected_source_queries=chosen.tolist(),rows=outputs,elapsed_compute_cpu_wall_seconds=time.perf_counter()-began,
        elapsed_inclusive_cpu_wall_seconds=time.perf_counter()-inclusive_began,
        limitation='Dense fixed queries and query-dependent prefix payload; neither native compressed closed-loop QA nor deployable compact-cache latency. Spatial/contiguous absolute errors cannot identify layout quality without matching query/representation execution.')
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    temporary=output.with_suffix(output.suffix+'.tmp')
    with temporary.open('x') as handle:
        handle.write(json.dumps(result,indent=2)+'\n');handle.flush()
    temporary.replace(output)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--capture');p.add_argument('--output',required=True)
    p.add_argument('--cpu-gates',action='store_true');args=p.parse_args();torch.set_num_threads(2)
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter();gates=cpu_gates()
    gates.update(elapsed_cpu_wall_seconds=time.perf_counter()-started,torch_version=torch.__version__,
        source_sha256={str(x.resolve()):hashlib.sha256(x.read_bytes()).hexdigest()
                       for x in (Path(__file__),Path(reps.__file__))})
    if args.cpu_gates:
        out.write_text(json.dumps(gates,indent=2)+'\n');print(json.dumps(gates));return
    if not args.capture:raise ValueError('Capture required')
    result=evaluate_capture(args.capture,out);print(json.dumps({k:result[k] for k in ('state','capture','elapsed_inclusive_cpu_wall_seconds')}))


if __name__=='__main__':main()
