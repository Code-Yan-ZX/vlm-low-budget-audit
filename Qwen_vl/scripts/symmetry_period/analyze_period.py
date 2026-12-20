"""Ledger replay, grid transport checks, paired contrasts and page bootstrap."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from panel_period import ARMS, DY, HERE, SEED, digest, source, verify

sys.path.insert(0,str(HERE.parent/'binding_oracle'))
from analyze import correct


def replay(out,pages):
    records=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    idx={(r['page'],r['target'],r['arm'],r['dy']):r for r in records}
    if len(idx)!=len(records) or len(idx)!=len(pages)*2*len(ARMS)*len(DY):
        raise ValueError(f'Incomplete or duplicate data {len(idx)} unique of {len(records)}')
    rows=[]
    for p in pages:
        i=p['page']
        for t,slot in enumerate(p['slots']):
            gold=p['numbers'][slot]
            for dy in DY:
                identical={}
                for a in ARMS:
                    r=idx[i,t,a,dy]
                    side,k={'full':(1024,1024),'rres':(512,256),'question118':(544,289)}.get(a,(1024,256))
                    assert (r['side'],r['n_vis'])==(side,k) and r['ds_lengths']==[k]*3
                    assert r['question']==p['questions'][t] and r['truncated']==(len(r['tokens'])==24)
                    assert r['decode_start']==idx[i,t,a,0]['decode_start']
                    cov=overlap=None
                    if a in ARMS[3:]:
                        origin,steps=source(dy,a)
                        assert (origin,steps)==(r['origin'],r['shift'])
                        ref=idx[i,0,'fresh',origin]
                        for field,n in [('dominant',205),('anchors',51)]:
                            coords={v%32+32*((v//32+steps)%32) for v in ref[field]}
                            assert len(coords)==len(r[field])==n and coords==set(r[field])
                        assert not set(r['anchors'])&set(r['dominant'])
                        assert r['anchors']==sorted(r['anchors'])
                        signature=(tuple(sorted(r['dominant'])),tuple(r['anchors']))
                        assert identical.setdefault(signature,r['tokens'])==r['tokens']
                        ink=p['images'][str(dy)]['ink'][t][1]
                        dset=set(r['dominant'])
                        cov=sum(v for j,v in ink.items() if int(j) in dset)/sum(ink.values())
                        overlap=len(dset.intersection(idx[i,t,'fresh',dy]['dominant']))/205
                    rows.append(dict(page=i,font=p['font'],target=t,name=p['names'][slot],gold=gold,arm=a,
                                     dy=dy,answer=r['prediction'],hit=int(correct(r['prediction'],[gold])),
                                     truncated=int(r['truncated']),number_coverage=cov,dominant_overlap=overlap))
    return rows


def draws_for(pages):
    fonts=np.array([p['font'] for p in pages])
    rng=np.random.default_rng(SEED)
    return np.hstack([rng.choice(g,(10000,len(g))) for g in
                      (np.flatnonzero(fonts==f) for f in sorted(set(fonts)))])


def metrics(x):
    lag={8*k:abs(x[:,:,k:]-x[:,:,:-k]).mean(2) for k in range(1,9)}
    def d(j):
        a,b,c=x[:,:,j],x[:,:,j+2],x[:,:,j+4]
        return (abs(a-b)+abs(b-c))/2-abs(a-c)
    return dict(D1=d(0),D2=d(4),T=(lag[24]+lag[40])/2-lag[32]),lag


def summarize(rows,pages):
    draws=draws_for(pages)
    def matrix(a,field):
        return np.array([r[field] for r in rows if r['arm']==a]).reshape(len(pages),2,9)
    def ci(x):
        arr=x.reshape(len(pages),-1).mean(1)
        lo,hi=np.percentile(arr[draws].mean(1),[2.5,97.5])
        return [float(arr.mean()),float(lo),float(hi)]
    def paired(x,y):
        return dict(delta=ci(x-y),plus=int((x>y).sum()),minus=int((x<y).sum()))
    hits={a:matrix(a,'hit') for a in ARMS}
    arms={}
    for arm,x in hits.items():
        effects,lags=metrics(x)
        stats=dict(hits=int(x.sum()),accuracy=ci(x),by_position=x.sum((0,1)).tolist(),
                   all9=int(x.all(2).sum()),none=int((~x.any(2)).sum()),
                   truncated=int(matrix(arm,'truncated').sum()),
                   flips=[int(abs(x[:,:,j:]-x[:,:,:-j]).sum()) for j in range(1,9)],
                   lag={k:ci(v) for k,v in lags.items()},**{k:ci(v) for k,v in effects.items()})
        if arm in ARMS[3:]:
            for key in ('dominant_overlap','number_coverage'):
                stats[key]=matrix(arm,key).mean((0,1)).tolist()
        arms[arm]=stats
    # Exact translations. At the two endpoints "up", "down" and "phase" coincide.
    exact={}
    for a in ('fresh','fixed','down'):
        x=hits[a]
        ends=x[:,:,[4,8]]
        flip=abs(ends-x[:,:,:1])
        exact[a]=dict(hits=int(ends.sum()),flips=int(flip.sum()),accuracy=ci(ends),flip=ci(flip))
    for a,b in [('down','fixed'),('fresh','down'),('fresh','fixed')]:
        u=hits[a][:,:,[4,8]]
        v=hits[b][:,:,[4,8]]
        origin=hits['fresh'][:,:,:1]
        exact[a+'_minus_'+b]=dict(accuracy=paired(u,v),flip=paired(abs(u-origin),abs(v-origin)))
    fresh,phase=hits['fresh'],hits['phase']
    companion=dict(accuracy=paired(fresh[:,:,4:],phase[:,:,4:]),
                   flip=paired(abs(fresh[:,:,4:]-fresh[:,:,:-4]),abs(phase[:,:,4:]-phase[:,:,:-4])))
    return dict(arms=arms,exact=exact,same_phase=companion)


def main(out):
    assert json.loads((out/'runtime.json').read_text())['freeze_sha256']==digest(out/'freeze.json')
    pages=verify(out)
    rows=replay(out,pages)
    result=summarize(rows,pages)
    with (out/'answers.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    result['sha256']={p.name:digest(p) for p in
                      [out/'predictions.jsonl',out/'answers.csv',out/'freeze.json',out/'runtime.json',Path(__file__)]}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for a,s in result['arms'].items():
        print(a,{k:v for k,v in s.items() if k not in ('dominant_overlap','number_coverage','lag','accuracy')})
    print(result['exact'],result['same_phase'])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
