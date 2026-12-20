"""Batch only identical prompts at nine positions, using native text model and caches."""
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

from panel_period import ARMS, DY, SEED, digest, source, verify
from experiment import (NativeEngine, common, compare, deterministic_selection, encode_vz,
                        message, predict, question_hints, rebuild, resolution, select_binding,
                        smart_resize, torch)


def decode(eng,prep,features):
    # As in NativeEngine.prefill, retain original visual positions, text and three streams.
    ids=prep['ids']
    emb=eng.inner.get_input_embeddings()(ids)[0]
    fullpos=eng.positions_full(prep)[0]
    start=int(fullpos.max())+1
    seqs=torch.stack([eng.keep_sequence(prep,f[0]) for f in features])
    positions=fullpos[:,0,:][:,seqs]
    mask=(seqs>=prep['img_start']) & (seqs<prep['img_end'])
    batch,length=seqs.shape
    k=features[0][1].shape[0]
    assert mask.sum(1).tolist()==[k]*batch and positions.shape==(3,batch,length)
    assert positions.amax((0,2)).tolist()==[start-1]*batch
    visual=torch.cat([f[1] for f in features])
    deep=[torch.cat([f[2][j] for f in features]) for j in range(3)]
    assert all(x.shape==visual.shape for x in deep)
    embeds=emb[seqs].clone()
    embeds[mask]=visual
    device=ids.device
    out=eng.text(inputs_embeds=embeds,attention_mask=ids.new_ones(batch,length),
                 position_ids=positions,visual_pos_masks=mask,deepstack_visual_embeds=deep,use_cache=True)
    results=[[] for _ in features]
    done=set()
    for step in range(24):
        tokens=eng.model.lm_head(out.last_hidden_state[:,-1:]).argmax(-1)
        for i,tok in enumerate(tokens[:,0].tolist()):
            if tok in eng.eos_ids:
                done.add(i)
            if i not in done:
                results[i].append(tok)
        if len(done)==batch or step==23:
            break
        cp=torch.tensor([length+step],device=device)
        pos=torch.full((3,batch,1),start+step,dtype=torch.long,device=device)
        out=eng.text(input_ids=tokens,attention_mask=ids.new_ones(batch,length+step+1),
                     position_ids=pos,cache_position=cp,past_key_values=out.past_key_values,use_cache=True)
    return [dict(prediction=eng.tok.decode(ts,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                 tokens=ts,truncated=len(ts)==24,n_vis=k,decode_start=start,ds_lengths=[len(x)//batch for x in deep])
            for ts in results]


def select(V,DS,attn,key,dy,indices):
    base=select_binding(V,DS,attn,key,256,None,None,'baseline_fixed')
    tensors=base[3]['tensors']
    indices[dy]=(tensors['dominant_idx'],tensors['anchor_idx'])
    variants={}
    for arm in ARMS[3:]:
        origin,shift=source(dy,arm)
        if (origin,shift) not in variants:
            d,a=indices[origin]
            dominant=(d+32*shift)%1024
            anchors=((a+32*shift)%1024).sort().values
            sel=rebuild(V,DS,key,dominant,anchors)
            if origin==dy:
                assert compare(sel,base)==[0.0]*5
            meta=dict(dominant=dominant.tolist(),anchors=anchors.tolist(),origin=origin,shift=shift)
            variants[origin,shift]=(sel,meta)
    return {a:variants[source(dy,a)] for a in ARMS[3:]}


def evaluate(eng,out,p,stream):
    high,w=smart_resize(1024,1024,factor=32,min_pixels=303*1024,max_pixels=303*1024)
    assert high==w==544 and all(question_hints(q)['text_readout'] for q in p['questions'])
    indices={}
    for side,plain in ((1024,'full'),(512,'rres'),(high,'question118')):
        inputs={plain:[]}
        extra={}
        if side==1024:
            inputs.update({arm:[] for arm in ARMS[3:]})
        with resolution(eng,side):
            for dy in DY:
                path=out/p['images'][str(dy)]['file']
                prep=eng.prepare(message(path,p['questions'][0]),'DocVQA_VAL')
                assert prep['n_vis']==(side//32)**2 and prep['gthw'].tolist()==[[1,side//16,side//16]]
                if not dy:
                    preps=[prep,eng.prepare(message(path,p['questions'][1]),'DocVQA_VAL')]
                    assert torch.equal(preps[0]['pv'],preps[1]['pv'])
                assert torch.equal(prep['ids'],preps[0]['ids'])
                if side==1024:
                    V,DS,attn,key=encode_vz(eng,prep)
                    with deterministic_selection():
                        selections=select(V,DS,attn,key,dy,indices)
                    for arm,(sel,meta) in selections.items():
                        inputs[arm].append(sel)
                        extra[dy,arm]=meta
                else:
                    V,DS=eng.encode(prep)
                inputs[plain].append((None,V,DS,None))
            for t,question in enumerate(p['questions']):
                aliases={}
                for arm,features in inputs.items():
                    records=decode(eng,preps[t],features)
                    if p['page']==0:
                        _,v0,ds0,_=inputs[plain][0]
                        scalar,info=predict(eng,preps[t],v0,ds0,None if arm==plain else features[0],max_tokens=24)
                        assert records[0]['decode_start']==info['expected_decode_start']
                        assert info['ds_lengths']==records[0]['ds_lengths']
                        print('singleton',arm,t,'match',scalar==records[0]['prediction'],repr(scalar),flush=True)
                    for dy,r in zip(DY,records):
                        if arm!=plain:
                            signature=(dy,source(dy,arm))
                            assert aliases.setdefault(signature,r['tokens'])==r['tokens']
                        row=dict(page=p['page'],dy=dy,target=t,arm=arm,side=side,question=question,
                                 **r,**extra.get((dy,arm),{}))
                        stream.write(json.dumps(row)+'\n')
                stream.flush()


@torch.no_grad()
def main(out):
    pages=verify(out)
    torch.manual_seed(SEED)
    eng=NativeEngine(common.load_model(common.BASELINE_MODEL,max_new_tokens=24))
    meta=dict(gpu=torch.cuda.get_device_name(),dtype=str(eng.model.dtype),batch=len(DY),
              attn=eng.text.config._attn_implementation,vision_attn=eng.inner.visual.config._attn_implementation,
              revision=eng.model.config._commit_hash,freeze_sha256=digest(out/'freeze.json'),
              versions={k:version(k) for k in ('torch','transformers','qwen-vl-utils','Pillow','numpy')})
    print(meta,flush=True)
    assert meta['attn']==meta['vision_attn']=='sdpa' and eng.model.dtype==torch.bfloat16
    assert meta['revision']=='0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
    start=time.monotonic()
    with (out/'predictions.jsonl').open('x') as stream:
        (out/'runtime.json').write_text(json.dumps(meta,indent=2))
        for p in pages:
            evaluate(eng,out,p,stream)
            print(f"page {p['page']+1}/{len(pages)}, {time.monotonic()-start:.1f}s",flush=True)
    print('completed',digest(out/'predictions.jsonl'))


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
