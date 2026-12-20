"""Exploratory ranking replay, no model rerun or per-question selection by outcome."""
from pathlib import Path
import sys
import numpy as np
from study import verify,ledger,intervals,save,digest

out=Path(sys.argv[1]).resolve()
pages=verify(out)
idx=ledger(out,1152)
ci=intervals(pages,2026121706)
data={}
for p in pages:
    base=idx[p['page'],0,0,'vz']
    valid=np.ones(1024,dtype=bool)
    valid[base['dominant']+base['anchors']]=False
    for t in (0,1):
        for layer in ('4','16','28'):
            maps=np.array([q[layer] for q in base['reads']])
            q,other,control=maps[t],maps[1-t],maps[-1]
            for mode,v in [('raw',q),('ratio',q/control),('diff',q-control),
                           ('ratio_other',q/other),('diff_other',q-other)]:
                assert np.isfinite(v).all()
                top=np.argsort(-np.where(valid,v,-np.inf),kind='stable')[:2]
                if mode=='raw':
                    assert top.tolist()==idx[p['page'],t,0,'own'+layer]['add']
                def covered(box):
                    return sum(n for j,n in box.items() if int(j) in top)/sum(box.values())
                ink=p['images']['0']['ink']
                data.setdefault(mode+layer,[]).append([*map(covered,ink[t]),covered(ink[1-t][1])])
stats={}
for k,values in data.items():
    x=np.array(values).reshape(-1,2,3)
    stats[k]=dict(name=ci(x[:,:,0]),number=ci(x[:,:,1]),other=ci(x[:,:,2]),
        n=int((x[:,:,1]>0).sum()),selectivity=ci(x[:,:,1]-x[:,:,2]))
    print(k,stats[k]['n'],*[round(100*stats[k][m][0],2) for m in ('name','number','other')])
save(out/'posthoc.json',dict(sha=digest(out/'predictions.jsonl'),stats=stats))
