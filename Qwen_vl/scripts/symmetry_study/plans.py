"""CPU-only interventions on raster sets, independent of answer labels."""
import random

GRID=set(range(1024))
FACTOR=('rawF','rawT','FF','FT','TF','TT','shamF','shamT')
PLAIN=('full','rres','question118')


def replace(a,drop,pool):
    new=a-drop
    available=pool-a
    for j in sorted(drop):
        k=min(available,key=lambda k:(abs(k//32-j//32)+abs(k%32-j%32),k))
        new.add(k)
        available.remove(k)
    assert len(new)==51 and len(a-new)==len(drop)
    return new


def factorial(page,dy,original,current):
    transported=[{(j+dy)%1024 for j in seq} for seq in original]
    assert dy in (0,32,64)
    raw={'T':transported,'F':list(map(set,current))}
    pool=GRID-raw['F'][0]-raw['T'][0]
    plans={}
    for i,(s,(d,a)) in enumerate(raw.items()):
        plans['raw'+s]=(d,a)
        bad=a-pool
        clean=replace(a,bad,pool)
        assert clean<=pool
        for tag in raw:
            plans[tag+s]=(raw[tag][0],clean)
        rng=random.Random(2026121704+page*1000+dy*10+i)
        sham=replace(a,set(rng.sample(sorted(a),len(bad))),GRID-d)
        plans['sham'+s]=(d,sham)
    assert set(plans)==set(FACTOR)
    assert all(len(d)==205 and len(a)==51 and len(d|a)==256 and d|a<=GRID for d,a in plans.values())
    if not dy:
        assert all(pair==plans['rawF'] for pair in plans.values())
    return {tag:[sorted(d),sorted(a)] for tag,(d,a) in plans.items()}


def preflight(path):
    import json
    import hashlib
    def sha(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    f=path/'predictions.jsonl'
    assert sha(f)=='7673beaf8a6b117e41673c3480225458d347956021c3b5806808a7cd7590400e'
    rows=[json.loads(l) for l in f.read_text().splitlines()]
    idx={(r['page'],r['dy']):(r['dominant'],r['anchors']) for r in rows
         if r['target']==0 and r['arm']=='fresh'}
    counts=[]
    for i in range(32):
        for y in (0,32,64):
            p=factorial(i,y,idx[i,0],idx[i,y])
            if y:
                counts.append([len(set(p[a][j])-set(p[b][j])) for a,b,j in
                    [('rawF','FF',1),('rawT','TT',1),('FF','TT',0),('FF','TT',1)]])
    return dict(n=len(counts),source=sha(f),repairF_repairT_changedD_changedA=[
      [min(c),sum(c)/len(c),max(c)] for c in zip(*counts)])


if __name__=='__main__':
    from pathlib import Path
    print(preflight(Path('Qwen_vl/outputs/symmetry_period/run_20261216')))
