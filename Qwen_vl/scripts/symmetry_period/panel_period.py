"""Independent, lossless shift panel for a two-cycle replication."""
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent/'symmetry_shift'))
from design import FONT, digest, make_page, weights

SEED = 2026121603
DY = tuple(range(0,65,8))
ARMS = ('full','rres','question118','fresh','fixed','down','up','phase')
OLD = ROOT/'Qwen_vl/outputs/symmetry_shift/run_20261216_v2'


def source(dy,arm):
    """Index origin and whole grid translation in rows."""
    if arm=='fixed':
        return 0,0
    if arm=='phase':
        return dy%32,dy//32
    if arm in ('down','up'):
        return 0,(dy+(15 if arm=='down' else 16))//32
    assert arm=='fresh'
    return dy,0


def verify(out):
    seal=json.loads((out/'freeze.json').read_text())
    for name,h in seal['snapshot'].items():
        assert digest(out/'snapshot'/name)==h
        if name.endswith('.py'):
            assert digest(ROOT/name)==h
    assert digest(out/'panel.json')==seal['panel_sha256']
    pages=json.loads((out/'panel.json').read_text())
    assert [p['page'] for p in pages]==list(range(32))
    seen=set()
    for p in pages:
        for dy in DY:
            rec=p['images'][str(dy)]
            path=out/rec['file']
            assert digest(path)==rec['sha256'] and rec['sha256'] not in seen
            seen.add(rec['sha256'])
            im=Image.open(path).convert('RGB')
            assert im.size==(1024,1024)
            if dy==0:
                origin=im.tobytes()
                assert origin[-64*1024*3:]==b'\xff'*(64*1024*3)
            assert im.tobytes()==b'\xff'*(dy*1024*3)+origin[:(1024-dy)*1024*3]
            assert json.loads(json.dumps(weights(im,p,dy)['targets']))==rec['ink']
    return pages


def make(out):
    (out/'images').mkdir(parents=True)
    old=json.loads((OLD/'freeze.json').read_text())
    assert digest(OLD/'panel.json')==old['panel_sha256']
    seen=set()
    for directory in (OLD,ROOT/'Qwen_vl/outputs/symmetry_swap/run_20261215'):
        for p in json.loads((directory/'panel.json').read_text()):
            seen.update(d['sha256'] for d in p['images'].values())
    rng=random.Random(SEED)
    pages=[]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base=Path(tmp)
        (base/'images').mkdir()
        for i in range(32):
            p=make_page(i,rng,base)
            original=Image.open(base/p['images']['X']['file']).convert('RGB')
            assert original.tobytes()[:16*1024*3]==b'\xff'*(16*1024*3)
            p['images']={}
            for pair in p['boxes']:
                for j,(x,y,r,b) in enumerate(pair):
                    pair[j]=(x,y-16,r,b-16)
            for dy in DY:
                im=Image.new('RGB',original.size,'white')
                im.paste(original,(0,dy-16))
                path=out/'images'/f'{i:02d}_{dy:02d}.png'
                im.save(path)
                sha=digest(path)
                assert sha not in seen
                p['images'][dy]=dict(file=str(path.relative_to(out)),sha256=sha,ink=weights(im,p,dy)['targets'])
            pages.append(p)
    (out/'panel.json').write_text(json.dumps(pages,indent=2))
    paths=[ROOT/name for name in old['snapshot'] if name.endswith('.py')]
    assert all(digest(p)==old['snapshot'][str(p.relative_to(ROOT))] for p in paths)
    paths.extend([*HERE.glob('*.py'),ROOT/'AGENTS.md',ROOT/'docs/RESEARCH_CURRENT.md',
                  ROOT/'docs/SYMMETRY_ROADMAP.md',ROOT/'docs/symmetry_period_protocol_20261216.md'])
    hashes={}
    for p in paths:
        rel=p.relative_to(ROOT)
        copy=out/'snapshot'/rel
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,copy)
        hashes[str(rel)]=digest(copy)
    seal=dict(seed=SEED,old_freeze=digest(OLD/'freeze.json'),panel_sha256=digest(out/'panel.json'),
              head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              snapshot=hashes,font_sha256=digest(FONT))
    (out/'freeze.json').write_text(json.dumps(seal,indent=2))
    print('verified',len(verify(out)),digest(out/'freeze.json'))


if __name__=='__main__':
    make(Path(sys.argv[1]).resolve())
