"""Freeze new inputs, foreground masks and source snapshots before inference."""
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'symmetry_swap'))
from panel import FONT, digest, make_page

SEED = 20261216
SHIFTS = (0, 16, 32)
ARMS = ('full', 'rres', 'question118', 'visionzip', 'digits', 'label', 'random')
OLD = ROOT / 'Qwen_vl/outputs/symmetry_swap/run_20261215'


def counts(im, box, shift):
    x, y, right, bottom = box
    y += shift
    dy, dx = np.where(np.asarray(im.crop((x,y,right,bottom+shift)).convert('L')) < 128)
    cells, amounts = np.unique(((dy+y)//32)*32 + (dx+x)//32, return_counts=True)
    assert len(cells) and 0 <= min(cells) <= max(cells) < 1024
    return dict(zip(cells.tolist(), amounts.tolist()))


def weights(im, page, shift):
    cells = [[counts(im, box, shift) for box in pair] for pair in page['boxes']]
    targets = [cells[k] for k in page['slots']]
    protected = {i for pair in targets for region in pair for i in region}
    pool = {i for pair in cells for region in pair for i in region} - protected
    return dict(targets=targets, pool=sorted(pool))


def verify(out):
    seal = json.loads((out/'freeze.json').read_text())
    assert digest(out/'panel.json') == seal['panel_sha256']
    for name, sha in seal['snapshot'].items():
        assert digest(out/'snapshot'/name) == sha
        if name.endswith('.py'):
            assert digest(ROOT/name) == sha
    pages = json.loads((out/'panel.json').read_text())
    assert [p['page'] for p in pages] == list(range(32))
    found = set()
    for p in pages:
        assert len(set(p['numbers'])) == len(set(p['names'])) == 40
        for t,k in enumerate(p['slots']):
            assert p['questions'][t] == f"What is the number for {p['names'][k]}?"
        for dy in SHIFTS:
            item = p['images'][str(dy)]
            path = out/item['file']
            assert digest(path) == item['sha256'] and item['sha256'] not in found
            found.add(item['sha256'])
            im = Image.open(path).convert('RGB')
            assert im.size == (1024,1024)
            if dy == 0:
                source = im.tobytes()
            restored = Image.new('RGB', im.size, 'white')
            restored.paste(im, (0,-dy))
            assert restored.tobytes() == source
            assert im.crop((0,0,1024,dy)).tobytes() == b'\xff'*(1024*dy*3)
            assert json.loads(json.dumps(weights(im,p,dy))) == item['ink']
    return pages


def generate(out):
    (out/'images').mkdir(parents=True)
    rng = random.Random(SEED)
    previous = json.loads((OLD/'freeze.json').read_text())
    assert digest(OLD/'panel.json') == previous['panel_sha256']
    seen = {f['sha256'] for p in json.loads((OLD/'panel.json').read_text()) for f in p['images'].values()}
    pages = []
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        base = Path(tmp)
        (base/'images').mkdir()
        for i in range(32):
            p = make_page(i,rng,base)
            src = Image.open(base/p['images']['X']['file']).convert('RGB')
            p['images'] = {}
            for dy in SHIFTS:
                im = Image.new('RGB',src.size,'white')
                im.paste(src,(0,dy))
                path = out/'images'/f'{i:02d}_{dy}.png'
                im.save(path)
                sha = digest(path)
                assert sha not in seen
                p['images'][dy] = dict(file=str(path.relative_to(out)),sha256=sha,ink=weights(im,p,dy))
            pages.append(p)
    (out/'panel.json').write_text(json.dumps(pages,indent=2))
    paths = [ROOT/name for name in previous['snapshot'] if name.endswith('.py')]
    for p in paths:
        assert digest(p) == previous['snapshot'][str(p.relative_to(ROOT))]
    paths += [*HERE.glob('*.py'),ROOT/'AGENTS.md',ROOT/'docs/RESEARCH_CURRENT.md',
              ROOT/'docs/SYMMETRY_ROADMAP.md',ROOT/'docs/symmetry_shift_protocol_20261216.md',
              ROOT/'Qwen_vl/VLMEvalKit/vlmeval/vlm/qwen3_vl/model.py']
    hashes = {}
    for p in paths:
        rel = p.relative_to(ROOT)
        copy = out/'snapshot'/rel
        copy.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,copy)
        hashes[str(rel)] = digest(copy)
    seal = dict(seed=SEED,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                panel_sha256=digest(out/'panel.json'),font_sha256=digest(FONT),snapshot=hashes,
                old_freeze_sha256=digest(OLD/'freeze.json'))
    (out/'freeze.json').write_text(json.dumps(seal,indent=2))
    print('verified',len(verify(out)),'parents',digest(out/'freeze.json'))


if __name__ == '__main__':
    generate(Path(sys.argv[1]).resolve())
