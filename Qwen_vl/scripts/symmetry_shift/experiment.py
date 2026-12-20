"""Paired shifts and controlled promotions. Only the selector is intervened on."""
import json
import os
import random
from contextlib import contextmanager
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from design import SEED, SHIFTS, digest, verify
from infer import (NativeEngine, common, encode_vz, message, predict, question_hints,
                   resolution, select_binding, smart_resize, torch)
from binding_selectors import _aggregate, _assign


@contextmanager
def deterministic_selection():
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(prev)


def compare(base, replay):
    return [float((x-y).abs().max()) for x,y in zip(
        [base[0],base[1],*base[2]], [replay[0],replay[1],*replay[2]])]


def rebuild(V, DS, key, dominant, anchors):
    mask = torch.ones(len(V),device=V.device,dtype=torch.bool)
    mask[dominant] = False
    contextual = torch.where(mask)[0]
    keep = torch.cat((dominant,anchors)).sort().values
    assert len(dominant) == 205 and len(anchors) == 51 and keep.unique().numel() == 256
    members, assignment = _assign(key,contextual,anchors)
    assert members.numel() == 768 and torch.cat((keep,members)).unique().numel() == 1024
    merged = [_aggregate(x,keep,anchors,members,assignment) for x in [V,*DS]]
    return keep,merged[0],merged[1:],{}


def swaps(page, dy, target, base, attn, key, V, DS):
    diag = base[3]
    anchors = diag['tensors']['anchor_idx']
    protected = {int(i) for pair in page['images'][str(dy)]['ink']['targets'] for box in pair for i in box}
    ink = page['images'][str(dy)]['ink']
    scores = attn.tolist()
    dominant = set(diag['dominant_idx'])
    kept = set(base[0].tolist())
    drop = sorted(dominant-protected,key=lambda i:(scores[i],i))[:2]
    rng = random.Random(SEED + page['page']*1000 + dy*10 + target)
    control = rng.sample(sorted(set(ink['pool'])-kept),2)
    for arm,part in [('digits',1),('label',0),('random',None)]:
        counts = {} if part is None else {int(i):n for i,n in ink['targets'][target][part].items()}
        direct = sorted(set(counts)-kept,key=lambda i:(-counts[i],i))[:2]
        add = direct + control[len(direct):]
        new = sorted((dominant-set(drop)) | set(add))
        selection = rebuild(V,DS,key,torch.tensor(new,device=V.device),anchors)
        assert set(selection[0].tolist()) == (kept-set(drop)) | set(add)
        yield arm,selection,dict(drop=drop,add=add,direct=len(direct))


def evaluate(eng,page,dy,path,stream):
    high,w = smart_resize(1024,1024,factor=32,min_pixels=303*1024,max_pixels=303*1024)
    assert high == w == 544
    for side in (1024,512,high):
        with resolution(eng,side):
            order = (0,1) if page['page']//8%2==0 else (1,0)
            for j,t in enumerate(order):
                question = page['questions'][t]
                assert question_hints(question)['text_readout']
                prep = eng.prepare(message(path,question),'DocVQA_VAL')
                n = (side//32)**2
                assert prep['n_vis']==n and prep['gthw'].tolist()==[[1,side//16,side//16]]
                if j==0:
                    pixels = prep['pv']
                    if side==1024:
                        V,DS,attn,key = encode_vz(eng,prep)
                        if page['page']==0 and dy==0:
                            a = select_binding(V,DS,attn,key,256,None,None,'baseline_fixed')
                            b = select_binding(V,DS,attn,key,256,None,None,'baseline_fixed')
                            print('default repeat max differences', compare(a,b))
                        with deterministic_selection():
                            base = select_binding(V,DS,attn,key,256,None,None,'baseline_fixed')
                            d = base[3]
                            assert d['all_tokens_accounted_once'] and (d['dominant_num'],d['contextual_num'])==(205,51)
                            orig = rebuild(V,DS,key,d['tensors']['dominant_idx'],d['tensors']['anchor_idx'])
                            delta = compare(base,orig)
                            assert delta == [0.0]*5, delta
                            if page['page']==0 and dy==0:
                                print('deterministic rebuild max differences',delta)
                    else:
                        V,DS = eng.encode(prep)
                else:
                    assert torch.equal(pixels,prep['pv'])
                arms = [({1024:'full',512:'rres',544:'question118'}[side],None,{})]
                if side==1024:
                    arms.append(('visionzip',base,dict(dominant=d['dominant_idx'],anchors=d['anchor_idx'])))
                    with deterministic_selection():
                        arms.extend(swaps(page,dy,t,base,attn,key,V,DS))
                for arm,selection,extra in arms:
                    answer,info = predict(eng,prep,V,DS,selection,max_tokens=24)
                    k = 256 if selection else n
                    assert info['n_vis']==k and info['ds_lengths']==[k]*3
                    if selection:
                        extra['kept'] = selection[0].tolist()
                    row = dict(page=page['page'],dy=dy,target=t,arm=arm,side=side,
                               question=question,prediction=answer,**extra,**info)
                    stream.write(json.dumps(row)+'\n')
                    stream.flush()


@torch.no_grad()
def main(out):
    pages = verify(out)
    torch.manual_seed(SEED)
    eng = NativeEngine(common.load_model(common.BASELINE_MODEL,max_new_tokens=24))
    meta = dict(deterministic_selection=True, gpu=torch.cuda.get_device_name(),dtype=str(eng.model.dtype),
                attn=eng.text.config._attn_implementation,vision_attn=eng.inner.visual.config._attn_implementation,
                revision=eng.model.config._commit_hash,freeze_sha256=digest(out/'freeze.json'),
                versions={k:version(k) for k in ('torch','transformers','qwen-vl-utils','Pillow','numpy')})
    print(meta,flush=True)
    assert meta['attn']==meta['vision_attn']=='sdpa' and eng.model.dtype==torch.bfloat16
    assert meta['revision']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    start = time.monotonic()
    with (out/'predictions.jsonl').open('x') as stream:
        (out/'runtime.json').write_text(json.dumps(meta,indent=2))
        for p in pages:
            for dy in SHIFTS:
                evaluate(eng,p,dy,out/p['images'][str(dy)]['file'],stream)
            print(f"page {p['page']+1}/{len(pages)}, {time.monotonic()-start:.1f}s",flush=True)
    print('completed',digest(out/'predictions.jsonl'))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
