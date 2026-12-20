"""Four-way crossover and matched anchor replacements."""
import sys
from pathlib import Path
import numpy as np

from study import OLD,correct,freeze,finish,intervals,ledger,verify
from plans import FACTOR,PLAIN,factorial,preflight

SEED=2026121704
DY=(0,32,64)
ARMS=PLAIN+FACTOR


def evaluate(eng,out,p,stream):
    from engine import prepare,encode,emit,sparse,torch
    for side,plain in zip((1024,512,544),PLAIN):
        batch=[]
        others=[]
        for y in DY:
            path=out/p['images'][str(y)]['file']
            q=prepare(eng,path,p['questions'],side)
            if not y:
                prompts=q
            assert all(torch.equal(a['ids'],b['ids']) for a,b in zip(q,prompts))
            if side==1024:
                V,DS,_,key,current=encode(eng,q[0])
                if not y:
                    original=current
                plans=factorial(p['page'],y,original,current)
                for a in FACTOR:
                    d,h=plans[a]
                    others.append((a,y,sparse(V,DS,key,(d,h)),dict(dominant=d,anchors=h)))
            else:
                V,DS=eng.encode(q[0])
            batch.append((plain,y,(None,V,DS,None),{}))
        for t,prep in enumerate(prompts):
            check=p['page']==0
            emit(eng,stream,p,t,prep,side,batch,check)
            if others:
                emit(eng,stream,p,t,prep,side,others,check)


def score(out):
    pages=verify(out)
    idx=ledger(out,len(pages)*6*len(ARMS))
    rows=[]
    changes=[]
    for p in pages:
        i=p['page']
        for t,slot in enumerate(p['slots']):
            for y in DY:
                rec=idx[i,0,y,'rawF']
                pair=rec['dominant'],rec['anchors']
                if not y:
                    orig=pair
                plans=factorial(i,y,orig,pair)
                if not t and y:
                    changes.append([len(set(plans[a][j])-set(plans[b][j])) for a,b,j in
                        [('rawF','FF',1),('rawT','TT',1),('FF','TT',0),('FF','TT',1)]])
                aliases={}
                for a in ARMS:
                    r=idx[i,t,y,a]
                    assert r['question']==p['questions'][t]
                    assert r['decode_start']==idx[i,t,0,a]['decode_start']
                    if a in plans:
                        assert [r['dominant'],r['anchors']]==plans[a]
                        sig=tuple(map(tuple,plans[a]))
                        assert aliases.setdefault(sig,r['tokens'])==r['tokens']
                    gold=p['numbers'][slot]
                    rows.append(dict(page=i,target=t,dy=y,arm=a,gold=gold,answer=r['prediction'],
                                     hit=int(correct(r['prediction'],[gold])),truncated=int(r['truncated'])))
    ci=intervals(pages,SEED)
    data={a:np.array([r['hit'] for r in rows if r['arm']==a]).reshape(-1,2,3) for a in ARMS}
    base=np.repeat(data['rawF'][:,:,:1],2,axis=2)
    stats={}
    for a,x in data.items():
        z=np.repeat(x[:,:,:1],2,axis=2)
        v=x[:,:,1:]
        stats[a]=dict(by_position=x.sum((0,1)).tolist(),retained=int((v*z).sum()),n_right=int(z.sum()),
                      repaired=int((v*(1-z)).sum()),n_wrong=int((1-z).sum()),flip=ci(abs(v-z)),
                      accuracy=ci(v),retention=ci(v,z),repair=ci(v,1-z))
    contrasts={}
    effects={'dominant':dict(FF=.5,FT=.5,TF=-.5,TT=-.5),
             'anchors':dict(FF=.5,TF=.5,FT=-.5,TT=-.5),
             'interaction':dict(FF=1,FT=-1,TF=-1,TT=1)}
    for a,b in [('rawF','rawT'),('FF','rawF'),('TT','rawT'),('shamF','rawF'),('shamT','rawT'),
                ('FF','shamF'),('TT','shamT'),('FF','TF'),('FT','TT'),('FF','FT'),('TF','TT')]:
        effects[a+'_minus_'+b]={a:1,b:-1}
    all_effects={}
    for name,coef in effects.items():
        v=sum(w*data[a][:,:,1:] for a,w in coef.items())
        diff=v*(1-2*base)
        res=dict(flip=ci(diff),accuracy=ci(v),retention=ci(v,base),repair=ci(v,1-base),
                 flip_by_dy=diff.mean((0,1)).tolist(),acc_by_dy=v.mean((0,1)).tolist())
        all_effects[name]=res
        if name in ('dominant','anchors','interaction','rawF_minus_rawT'):
            for metric in ('flip','accuracy','retention','repair'):
                contrasts[name+'_'+metric]=res[metric]
    contrasts.update(n_right=int(base.sum()),n_wrong=int((1-base).sum()))
    finish(out,rows,contrasts,dict(stats=stats,effects=all_effects,changes=changes))


if __name__=='__main__':
    mode,path=sys.argv[1:]
    out=Path(path).resolve()
    if mode=='freeze':
        freeze(out,SEED,32,DY,'symmetry_factor_protocol_20261217.md',extra=preflight(OLD))
    elif mode=='infer':
        from engine import run
        run(out,SEED,evaluate)
    else:
        assert mode=='score'
        score(out)
