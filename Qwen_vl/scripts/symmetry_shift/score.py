"""CPU replay of prespecified contrasts with parent-level uncertainty."""
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

from design import ARMS, HERE, SEED, SHIFTS, digest, verify

sys.path.insert(0, str(HERE.parent/'binding_oracle'))
from analyze import correct

SIZES = dict(full=(1024,1024),rres=(512,256),question118=(544,289))


def check_choices(page, dy, t, group):
    ink = page['images'][str(dy)]['ink']
    boxes = [{int(i):v for i,v in box.items()} for box in ink['targets'][t]]
    protected = {int(i) for pair in ink['targets'] for box in pair for i in box}
    ref = group['visionzip']
    base = set(ref['dominant'])
    anchors = set(ref['anchors'])
    assert len(base)==205 and len(anchors)==51 and not base & anchors
    assert ref['kept']==sorted(base|anchors)
    drop = set(group['random']['drop'])
    assert len(drop)==2 and drop <= base - protected
    pool = sorted(set(ink['pool']) - base - anchors)
    control = random.Random(SEED+page['page']*1000+dy*10+t).sample(pool,2)
    assert not protected.intersection(control)
    retained = dict(visionzip=base)
    for arm,part in [('random',None),('digits',1),('label',0)]:
        r = group[arm]
        box = boxes[part] if part is not None else {}
        chosen = [i for i in sorted(box,key=lambda i:(-box[i],i)) if i not in anchors|base][:2]
        assert r['direct']==len(chosen) and r['add']==chosen+control[len(chosen):]
        assert set(r['drop'])==drop
        new = (base-drop)|set(r['add'])
        assert r['kept']==sorted(new|anchors) and len(new)==205
        retained[arm]=new
    return {arm:[sum(v for i,v in box.items() if i in ids)/sum(box.values()) for box in boxes]
            for arm,ids in retained.items()}


def replay(out, pages):
    raw = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    idx = {(r['page'],r['dy'],r['target'],r['arm']):r for r in raw}
    if len(idx)!=len(raw) or len(raw)!=len(pages)*2*len(SHIFTS)*len(ARMS):
        raise ValueError(f'Incomplete or duplicate data, {len(idx)} unique out of {len(raw)}')
    rows = []
    for p in pages:
        i = p['page']
        for t,slot in enumerate(p['slots']):
            gold = p['numbers'][slot]
            for dy in SHIFTS:
                group = {a:idx[i,dy,t,a] for a in ARMS}
                assert group['visionzip']['kept']==idx[i,dy,0,'visionzip']['kept']
                cov = check_choices(p,dy,t,group)
                for arm,r in group.items():
                    side,budget = SIZES.get(arm,(1024,256))
                    assert r['side']==side and r['n_vis']==budget and r['ds_lengths']==[budget]*3
                    assert r['question']==p['questions'][t]
                    l,d = cov.get(arm,(None,None))
                    rows.append(dict(page=i,font=p['font'],target=t,label=p['names'][slot],gold=gold,dy=dy,
                                     arm=arm,answer=r['prediction'],hit=int(correct(r['prediction'],[gold])),
                                     truncated=int(r['truncated']),label_ink=l,number_ink=d,direct=r.get('direct')))
    return rows


def summarize(pages, rows):
    rng = np.random.default_rng(SEED)
    fonts = np.array([p['font'] for p in pages])
    draws = np.hstack([rng.choice(g,(10000,len(g))) for g in
                       [np.flatnonzero(fonts==f) for f in sorted(set(fonts))]])

    def interval(x):
        page = np.asarray(x).reshape(len(pages),-1).mean(1)
        lo,hi = np.percentile(page[draws].mean(1),[2.5,97.5])
        return [float(page.mean()),float(lo),float(hi)]

    def matrix(arm,key='hit'):
        return np.asarray([r[key] for r in rows if r['arm']==arm]).reshape(len(pages),2,3)

    def change(a,b):
        return dict(gain=int((a>b).sum()),loss=int((a<b).sum()),delta=interval(a-b))

    result = dict(arms={},differences={},coverage_direction={})
    hits = {a:matrix(a) for a in ARMS}
    adjacent = {a:abs(np.diff(x,axis=2)) for a,x in hits.items()}
    for a,x in hits.items():
        h = adjacent[a]
        g = abs(x[:,:,0]-x[:,:,2])
        data = dict(hits=int(x.sum()),accuracy=interval(x),by_dy=x.sum((0,1)).tolist(),
                    by_font={str(f):int(x[fonts==f].sum()) for f in sorted(set(fonts))},
                    all3=int(x.all(2).sum()),none=int((~x.any(2)).sum()),
                    adjacent=h.sum((0,1)).tolist(),whole=int(g.sum()),H=interval(h),G=interval(g),
                    H_minus_G=interval(h.mean(2)-g),truncated=int(matrix(a,'truncated').sum()))
        if a not in SIZES:
            for k in ('number_ink','label_ink'):
                data[k]=float(matrix(a,k).mean())
            if a!='visionzip':
                data['direct_0_1_2']=np.bincount(matrix(a,'direct').ravel(),minlength=3).tolist()
                data['vs_base']=change(x,hits['visionzip'])
                data['vs_random']=change(x,hits['random'])
        result['arms'][a]=data
    for ref in ('full','rres','question118'):
        result['differences']['H_minus_'+ref] = interval(adjacent['visionzip']-adjacent[ref])
    for ref in ('visionzip','random','label','rres'):
        result['differences']['digits_minus_'+ref] = change(hits['digits'],hits[ref])
    for k in ('number_ink','label_ink'):
        sign = np.sign(np.diff(matrix('visionzip',k),axis=2))
        diff = np.diff(hits['visionzip'],axis=2)
        z = (sign*diff)[diff!=0]
        result['coverage_direction'][k] = dict(higher=int((z>0).sum()),lower=int((z<0).sum()),
                                               same=int((z==0).sum()),score=interval(sign*diff))
    return result


def main(out):
    pages = verify(out)
    assert json.loads((out/'runtime.json').read_text())['freeze_sha256']==digest(out/'freeze.json')
    rows = replay(out,pages)
    result = summarize(pages,rows)
    with (out/'answers.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result['sha256'] = {p.name:digest(p) for p in [out/'freeze.json',out/'predictions.jsonl',
                                                 out/'runtime.json',out/'answers.csv',Path(__file__)]}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    for arm,d in result['arms'].items():
        print(arm,d)
    print(result['differences'],result['coverage_direction'])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
