"""Shared panel, snapshots, bootstrap and relay output for the synthetic audits."""
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'Qwen_vl/outputs'
OLD=OUT/'symmetry_period/run_20261216'
sys.path.insert(0,str(HERE.parent/'symmetry_period'))
from panel_period import digest, make_page, FONT, weights
sys.path.insert(0,str(HERE.parent/'binding_oracle'))
from analyze import correct


def load(path):
    return json.loads(path.read_text())


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.rename(path)


def freeze(out,seed,n,offsets,protocol,edit=None,extra=None):
    (out/'images').mkdir(parents=True)
    seen=set()
    for directory in [OLD,OUT/'symmetry_shift/run_20261216_v2',OUT/'symmetry_swap/run_20261215',
                      *sorted(out.parent.glob('*/'))]:
        if directory==out or not (directory/'panel.json').exists():
            continue
        for p in load(directory/'panel.json'):
            seen.update(r['sha256'] for r in p['images'].values())
    rng=random.Random(seed)
    pages=[]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base=Path(tmp)
        (base/'images').mkdir()
        for i in range(n):
            p=make_page(i,rng,base)
            orig=Image.open(base/p['images']['X']['file']).convert('RGB')
            if edit:
                edit(p,orig)
            assert orig.tobytes()[:16*3072]==b'\xff'*16*3072
            p['images']={}
            for pair in p['boxes']:
                for j,(x,y,r,b) in enumerate(pair):
                    pair[j]=(x,y-16,r,b-16)
            for dy in offsets:
                im=Image.new('RGB',orig.size,'white')
                im.paste(orig,(0,dy-16))
                path=out/'images'/f'{i:02d}_{dy:02d}.png'
                im.save(path)
                h=digest(path)
                assert h not in seen
                seen.add(h)
                p['images'][dy]=dict(file=str(path.relative_to(out)),sha256=h,ink=weights(im,p,dy)['targets'])
            pages.append(p)
    save(out/'panel.json',pages)
    old=load(OLD/'freeze.json')
    files=[ROOT/k for k,h in old['snapshot'].items() if k.endswith('.py')]
    assert all(digest(path)==old['snapshot'][str(path.relative_to(ROOT))] for path in files)
    files.extend([*HERE.glob('*.py'),ROOT/'AGENTS.md',ROOT/'docs/RESEARCH_CURRENT.md',
                  ROOT/'docs/SYMMETRY_ROADMAP.md',ROOT/'docs/SYMMETRY_GOAL.md',ROOT/'docs'/protocol,
                  HERE.parent/'research_relay/relay.py'])
    hashes={}
    for path in files:
        rel=path.relative_to(ROOT)
        copy=out/'snapshot'/rel
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,copy)
        hashes[str(rel)]=digest(copy)
    save(out/'freeze.json',dict(seed=seed,n=n,offsets=offsets,extra=extra,snapshot=hashes,
         panel_sha256=digest(out/'panel.json'),font_sha256=digest(FONT),
         head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    print('frozen',len(verify(out)),digest(out/'freeze.json'))


def verify(out):
    seal=load(out/'freeze.json')
    assert digest(out/'panel.json')==seal['panel_sha256'] and digest(FONT)==seal['font_sha256']
    for name,h in seal['snapshot'].items():
        assert digest(out/'snapshot'/name)==h
        if name.endswith('.py'):
            assert digest(ROOT/name)==h
    pages=load(out/'panel.json')
    assert [p['page'] for p in pages]==list(range(seal['n']))
    for p in pages:
        for dy in seal['offsets']:
            rec=p['images'][str(dy)]
            path=out/rec['file']
            assert digest(path)==rec['sha256']
            im=Image.open(path).convert('RGB')
            if not dy:
                origin=im.tobytes()
            assert origin[len(origin)-dy*3072:]==b'\xff'*dy*3072
            assert im.tobytes()==b'\xff'*dy*3072+origin[:(1024-dy)*3072]
            assert json.loads(json.dumps(weights(im,p,dy)['targets']))==rec['ink']
    return pages


def intervals(pages,seed):
    fonts=np.array([p['font'] for p in pages])
    rng=np.random.default_rng(seed)
    draws=np.hstack([rng.choice(g,(10000,len(g))) for g in
                     (np.flatnonzero(fonts==f) for f in sorted(set(fonts)))])
    def ci(x,mask=None):
        x=np.asarray(x,float).reshape(len(pages),-1)
        m=np.ones_like(x) if mask is None else np.asarray(mask).reshape(x.shape)
        den=m.sum(1)
        if not den.sum():
            return None
        num=(x*m).sum(1)
        d=den[draws].sum(1)
        v=num[draws].sum(1)[d>0]/d[d>0]
        return [float(num.sum()/den.sum()),*np.percentile(v,[2.5,97.5]).tolist()]
    return ci


def ledger(out,n):
    assert load(out/'runtime.json')['freeze_sha256']==digest(out/'freeze.json')
    rows=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    idx={(r['page'],r['target'],r['dy'],r['arm']):r for r in rows}
    assert len(rows)==len(idx)==n
    for r in rows:
        k={'full':1024,'question118':289}.get(r['arm'],256)
        assert r['n_vis']==k and r['ds_lengths']==[k]*3
        assert r['side']=={'rres':512,'question118':544}.get(r['arm'],1024)
        assert r['truncated']==(len(r['tokens'])==24)
    return idx


def finish(out,rows,contrasts,detail):
    with (out/'answers.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    arms={}
    for a in dict.fromkeys(r['arm'] for r in rows):
        group=[r for r in rows if r['arm']==a]
        arms[a]=dict(n=len(group),hits=sum(r['hit'] for r in group),
                     truncated=sum(r['truncated'] for r in group))
    sha={k:digest(out/k) for k in ['freeze.json','predictions.jsonl','answers.csv','runtime.json']}
    save(out/'summary.json',dict(arms=arms,contrasts=contrasts,detail=detail,sha256=sha))
