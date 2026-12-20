"""Reuse the third study's decoder. Group by identical prompt and visual length."""
import time
import json
from importlib.metadata import version

from study import digest,save,verify
from inference import decode
from experiment import (NativeEngine, common, compare, deterministic_selection, encode_vz,
                        message, predict, question_hints, rebuild, resolution, select_binding,
                        smart_resize, torch)


def encode(eng,prep):
    V,DS,attn,key=encode_vz(eng,prep)
    with deterministic_selection():
        base=select_binding(V,DS,attn,key,256,None,None,'baseline_fixed')
        d,a=[base[3]['tensors'][k] for k in ('dominant_idx','anchor_idx')]
        assert compare(base,rebuild(V,DS,key,d,a))==[0.0]*5
    return V,DS,attn,key,(d.tolist(),a.tolist())


def sparse(V,DS,key,pair):
    with deterministic_selection():
        return rebuild(V,DS,key,*(torch.tensor(seq,device=V.device) for seq in pair))


def prepare(eng,path,questions,side):
    assert smart_resize(1024,1024,factor=32,min_pixels=303*1024,max_pixels=303*1024)==(544,544)
    with resolution(eng,side):
        preps=[eng.prepare(message(path,q),'DocVQA_VAL') for q in questions]
    for q,p in zip(questions,preps):
        assert question_hints(q)['text_readout'] and p['n_vis']==(side//32)**2
        assert p['gthw'].tolist()==[[1,side//16,side//16]] and torch.equal(p['pv'],preps[0]['pv'])
    return preps


def emit(eng,stream,p,t,prep,side,items,check=False):
    results=decode(eng,prep,[item[2] for item in items])
    if check:
        sel=items[0][2]
        answer,info=predict(eng,prep,sel[1],sel[2],None if sel[0] is None else sel,max_tokens=24)
        assert info['expected_decode_start']==results[0]['decode_start']
        print('singleton',items[0][0],t,answer==results[0]['prediction'])
    for (a,y,_,meta),r in zip(items,results):
        stream.write(json.dumps(dict(page=p['page'],target=t,question=p['questions'][t],side=side,
                                     arm=a,dy=y,**meta,**r))+'\n')
    stream.flush()


@torch.no_grad()
def run(out,seed,evaluate):
    pages=verify(out)
    torch.manual_seed(seed)
    eng=NativeEngine(common.load_model(common.BASELINE_MODEL,max_new_tokens=24))
    meta=dict(gpu=torch.cuda.get_device_name(),dtype=str(eng.model.dtype),
              attn=eng.text.config._attn_implementation,vision_attn=eng.inner.visual.config._attn_implementation,
              revision=eng.model.config._commit_hash,freeze_sha256=digest(out/'freeze.json'),
              versions={k:version(k) for k in ('torch','transformers','qwen-vl-utils','Pillow','numpy')})
    print(meta)
    assert meta['attn']==meta['vision_attn']=='sdpa' and eng.model.dtype==torch.bfloat16
    assert meta['revision']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    start=time.monotonic()
    with (out/'predictions.jsonl').open('x') as stream:
        save(out/'runtime.json',meta)
        for p in pages:
            evaluate(eng,out,p,stream)
            print('page',p['page']+1,round(time.monotonic()-start,2),flush=True)
    print('completed',digest(out/'predictions.jsonl'))
