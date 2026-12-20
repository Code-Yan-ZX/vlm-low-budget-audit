"""Hold generation prompt fixed. Change only the prompt used to allocate two cells."""
import random
import sys
from pathlib import Path

import numpy as np

from study import correct,finish,freeze,intervals,ledger,verify
from plans import GRID,PLAIN

SEED=2026121706
LAYERS=(4,16,28)
KINDS=('own','other','para','neutral')
ARMS=PLAIN+('vz','random','oracle')+tuple(f'{k}{l}' for l in LAYERS for k in KINDS)


def probe(eng,prep,V,DS,check):
    from engine import torch
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb,repeat_kv
    reads={}
    def capture(module,args,kw):
        h=kw['hidden_states']
        shape=(1,h.shape[1],-1,module.head_dim)
        q=module.q_norm(module.q_proj(h).view(shape)).transpose(1,2)
        k=module.k_norm(module.k_proj(h).view(shape)).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,*kw['position_embeddings'])
        k=repeat_kv(k,module.num_key_value_groups)
        assert h.shape[1]==prep['ids'].shape[1] and prep['img_end']<h.shape[1]
        # Last causal row in an unpadded singleton can see every key.
        scores=(q[:,:,-1:].float()@k.float().transpose(-1,-2))*module.scaling
        attn=scores.softmax(-1)[0,:,0,prep['img_start']:prep['img_end']].mean(0)
        assert attn.shape==(1024,) and torch.isfinite(attn).all()
        reads[module.layer_idx+1]=attn.tolist()
    if check:
        clean=eng.prefill(prep,V,DS,None).logits
    handles=[eng.text.layers[l-1].self_attn.register_forward_pre_hook(capture,with_kwargs=True) for l in LAYERS]
    try:
        hooked=eng.prefill(prep,V,DS,None).logits
        if check:
            assert torch.equal(clean,hooked)
            print('probe identity passed')
    finally:
        for h in handles:
            h.remove()
    assert set(reads)==set(LAYERS)
    return reads


def choices(p,t,pair,importance,reads):
    d,a=map(set,pair)
    pool=GRID-d-a
    drop=sorted(d,key=lambda j:(importance[j],j))[:2]
    random_two=random.Random(SEED+p['page']).sample(sorted(pool),2)
    ink={int(j):n for j,n in p['images']['0']['ink'][t][1].items()}
    top=sorted(pool&ink.keys(),key=lambda j:(-ink[j],j))[:2]
    top.extend(j for j in random_two if j not in top)
    adds={'vz':[],'oracle':top[:2],'random':random_two}
    for l in LAYERS:
        for k,h in zip(KINDS,(t,1-t,t+2,4)):
            score=reads[h][l]
            adds[f'{k}{l}']=sorted(pool,key=lambda j:(-score[j],j))[:2]
    return drop,adds


def evaluate(eng,out,p,stream):
    from engine import prepare,encode,emit,sparse
    path=out/p['images']['0']['file']
    texts=p['questions']+[f"Which number is listed next to {p['names'][s]}?" for s in p['slots']]
    texts+=['What is the number of columns in this table?']
    check=p['page']==0
    for side,plain in zip((1024,512,544),PLAIN):
        prompts=prepare(eng,path,texts if side==1024 else texts[:2],side)
        if side==1024:
            V,DS,importance,key,pair=encode(eng,prompts[0])
            reads=[probe(eng,q,V,DS,check and h==0) for h,q in enumerate(prompts)]
            importance=importance.tolist()
        else:
            V,DS=eng.encode(prompts[0])
        for t in range(2):
            emit(eng,stream,p,t,prompts[t],side,[(plain,0,(None,V,DS,None),{})],False)
            if side!=1024:
                continue
            d,a=pair
            drop,adds=choices(p,t,pair,importance,reads)
            batch=[]
            for arm in ARMS[3:]:
                add=adds[arm]
                new=sorted((set(d)-set(drop))|set(add)) if add else d
                meta=dict(dominant=new,anchors=a,drop=drop if add else [],add=add)
                if arm=='vz' and not t:
                    meta.update(probe_questions=texts,importance=importance,reads=reads)
                batch.append((arm,0,sparse(V,DS,key,(new,a)),meta))
            emit(eng,stream,p,t,prompts[t],side,batch,check)


def score(out):
    pages=verify(out)
    idx=ledger(out,len(pages)*2*len(ARMS))
    rows=[]
    for p in pages:
        i=p['page']
        base=idx[i,0,0,'vz']
        reads=[{int(l):v for l,v in rec.items()} for rec in base['reads']]
        pair=base['dominant'],base['anchors']
        for t,s in enumerate(p['slots']):
            gold=p['numbers'][s]
            drop,adds=choices(p,t,pair,base['importance'],reads)
            aliases={}
            for a in ARMS:
                r=idx[i,t,0,a]
                assert r['question']==p['questions'][t]
                add=set(r.get('add',[]))
                if a not in PLAIN:
                    assert adds[a]==r['add'] and r['anchors']==pair[1]
                    assert set(r['dominant'])==((set(pair[0])-set(drop))|add if add else set(pair[0]))
                    assert len(add)==(0 if a=='vz' else 2) and len(set(r['dominant']+r['anchors']))==256
                    sig=tuple(sorted(add))
                    assert aliases.setdefault(sig,r['tokens'])==r['tokens']
                    if a.startswith('other'):
                        assert r['add']==idx[i,1-t,0,a.replace('other','own')]['add']
                def coverage(box):
                    return sum(c for j,c in box.items() if int(j) in add)/sum(box.values())
                name,num=map(coverage,p['images']['0']['ink'][t])
                rows.append(dict(page=i,target=t,dy=0,arm=a,gold=gold,answer=r['prediction'],
                    hit=int(correct(r['prediction'],[gold])),truncated=int(r['truncated']),name=name,number=num))
    ci=intervals(pages,SEED)
    def get(a,k):
        return np.array([r[k] for r in rows if r['arm']==a]).reshape(-1,2)
    stats={}
    contrasts={}
    def effect(a,b):
        x,y=get(a,'hit'),get(b,'hit')
        return dict(accuracy=ci(x-y),number=ci(get(a,'number')-get(b,'number')),
            name=ci(get(a,'name')-get(b,'name')),both=ci(x.prod(1)-y.prod(1)),
            plus=int((x>y).sum()),minus=int((x<y).sum()),
            lost_pairs=int(((x.prod(1)==0)&(y.prod(1)==1)).sum()))
    for a in ARMS:
        h=get(a,'hit')
        stats[a]=dict(number=ci(get(a,'number')),name=ci(get(a,'name')),
            pairs=np.bincount(h.sum(1),minlength=3).tolist(),by_target=h.sum(0).tolist())
    effects={}
    for l in reversed(LAYERS):
        own,other,para,neutral=[k+str(l) for k in KINDS]
        for a,b in [(own,other),(para,other),(own,neutral),(own,'vz'),(own,'random'),(own,para)]:
            key=a+'_minus_'+b
            res=effect(a,b)
            changed=[len(set(idx[i,t,0,a]['add'])-set(idx[i,t,0,b]['add']))
                     for i in range(len(pages)) for t in range(2)]
            res['changed']=np.bincount(changed,minlength=3).tolist()
            effects[key]=res
            if a==own and b==other:
                for metric in ('number','accuracy','both','name'):
                    contrasts[key+'_'+metric]=res[metric]
    effects['oracle_minus_vz']=effect('oracle','vz')
    finish(out,rows,contrasts,dict(stats=stats,effects=effects))


if __name__=='__main__':
    mode,path=sys.argv[1:]
    out=Path(path).resolve()
    if mode=='freeze':
        freeze(out,SEED,32,[0],'symmetry_query_protocol_20261217.md')
    elif mode=='infer':
        from engine import run
        run(out,SEED,evaluate)
    else:
        assert mode=='score'
        score(out)
