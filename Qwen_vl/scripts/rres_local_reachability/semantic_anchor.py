"""Two-stage historical multi-box semantic-anchor feasibility probe."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil, hypot
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from qwen_vl_utils.vision_process import to_rgb

from scripts.rres_auto_roi.locator import Locator, _MEAN, _STD, _candidate_scores, _components, question_hints
from scripts.rres_keep_where.runner import BASELINE, BOXES
from scripts.rres_local_reachability.diagnostic import ACTION_RUN, completed_db
from scripts.rres_local_reachability.strong_default import read_fit_dev
from scripts.rres_ocr_lexical_probe.diagnostic import load_recognizer, RECOGNIZER_SHA
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT

OUT = ROOT/'Qwen_vl/outputs/rres_local_reachability/semantic_anchor_cpu_20261127'
MANIFEST = ACTION_RUN/'data/manifest.json'
PROTOCOL = ROOT/'docs/rres_semantic_anchor_probe_20261127.md'
STOP = set('what where when which whose whom does have name names number numbers word words letters letter write written read says say sign text image picture photo photograph object brand logo company color colour person man woman people wearing shirt hat bottle car label product street building shown located near above below under over beside next right left inside outside front behind between visible small large many much there this that these those with from into over they them their some type kind like are was were can you your about tell could would should first last bottom line printed display displayed on the and for see seen'.split())
WORD = re.compile(r'[a-z0-9]{4,}')

def digest(path): return sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

def recognize(im, box, preview, detector, recognizer):
    x0,y0,x1,y1=box; h=y1-y0
    scaled=(x0-.16*h,y0-.23*h,x1+.16*h,y1+.23*h)
    coords=[max(0,min(target,round(value*target/old))) for value,target,old in zip(scaled,im.size*2,preview*2)]
    crop=np.asarray(im.crop(coords),dtype=np.uint8)
    h,w=crop.shape[:2]
    if h==0 or w==0: return {'reason':'empty_crop'}
    tw=ceil(48*w/h)
    if tw<16 or tw>160: return {'reason':'crop_width','width':tw}
    twpad=ceil(tw/32)*32
    tensor=np.zeros((1,3,48,twpad),dtype=np.float32)
    resized=detector.cv2.resize(crop[...,::-1],(tw,48))
    tensor[0,:,:,:tw]=resized.transpose(2,0,1)/127.5-1
    scores=recognizer.run(None,{recognizer.get_inputs()[0].name:tensor})[0][0]
    chars=['']+recognizer.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
    assert scores.shape[-1]==len(chars) and np.isfinite(scores).all()
    codes=scores.argmax(-1)
    take=(codes!=0)&np.r_[True,codes[1:]!=codes[:-1]]
    if not take.any(): return {'reason':'empty_ctc'}
    conf=scores.max(-1)[take]
    word=''.join(chars[x] for x in codes[take]).strip()
    valid=(1<=len(word)<=20 and conf.mean()>=.90 and conf.min()>=.70
           and re.fullmatch(r'[a-zA-Z0-9 \-.,:/&]+',word) is not None)
    return {'reason':'ok' if valid else 'low_confidence_or_charset','text':word,
            'confidence_mean':float(conf.mean()),'confidence_min':float(conf.min())}

def decide(item,detector,recognizer):
    start=perf_counter(); question=item['question'].lower(); terms=set(WORD.findall(question))-STOP
    row={'id':item['id'],'parent':item['parent'],'question':item['question'],
         'question_terms':sorted(terms),'selected_arm':BASELINE}
    if not terms: return row|{'reason':'no_content_token','frontend_ms':1000*(perf_counter()-start)}
    with Image.open(item['image_path']) as im0:
        image=to_rgb(im0)
    scale=min(1,192/max(image.size)); preview=tuple(max(32,round(s*scale/32)*32) for s in image.size)
    small=np.asarray(image.resize(preview,Image.Resampling.BOX),dtype=np.float32)/255.
    tensor=np.ascontiguousarray(((small[...,::-1]-_MEAN)/_STD).transpose(2,0,1)[None])
    prob=detector.session.run(None,{detector.input_name:tensor})[0][0,0]
    spans=_candidate_scores(_components(prob,detector.cv2),preview,question_hints(question))[:8]
    records=[]
    for span in spans:
        out=recognize(image,span['pixel_box'],preview,detector,recognizer)
        out['pixel_box']=span['pixel_box']
        out['matched_terms']=sorted(terms&set(WORD.findall(out.get('text','').lower()))) if out['reason']=='ok' else []
        records.append(out)
    hits=[i for i,r in enumerate(records) if r['matched_terms']]
    row.update(preview_wh=list(preview),detected_count=len(spans),recognized=records,matching_indices=hits)
    if len(hits)!=1: return row|{'reason':'no_unique_matching_box','frontend_ms':1000*(perf_counter()-start)}
    if len(records)<2: return row|{'reason':'no_neighbor','frontend_ms':1000*(perf_counter()-start)}
    def center(i):
        x0,y0,x1,y1=records[i]['pixel_box']; return ((x0+x1)/(2*preview[0]),(y0+y1)/(2*preview[1]))
    ax,ay=center(hits[0]); other=[i for i in range(len(records)) if i!=hits[0]]
    neighbor=min(other,key=lambda i:(hypot(center(i)[0]-ax,center(i)[1]-ay),i))
    x0,y0,x1,y1=records[neighbor]['pixel_box']; x0/=preview[0];x1/=preview[0];y0/=preview[1];y1/=preview[1]
    cx,cy=(x0+x1)/2,(y0+y1)/2
    def value(box):
        a,b,c,d=box; cover=max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))/((x1-x0)*(y1-y0))
        return cover,-hypot(cx-(a+c)/2,cy-(b+d)/2)
    ranking=sorted(BOXES,key=lambda arm:value(BOXES[arm]),reverse=True)
    coverage=value(BOXES[ranking[0]])[0]
    row.update(neighbor_index=neighbor,ranking=ranking,top_coverage=coverage)
    if coverage<.5: return row|{'reason':'insufficient_neighbor_coverage','frontend_ms':1000*(perf_counter()-start)}
    return row|{'reason':'selected','selected_arm':ranking[0],'frontend_ms':1000*(perf_counter()-start)}

def decide_all():
    items=[i for i in json.loads(MANIFEST.read_text())['items'] if i['role']=='dev']
    items.sort(key=lambda i:sha256(('semantic-anchor-20261127:'+i['id']).encode()).hexdigest())
    items=items[:64]; assert len({i['parent'] for i in items})==64
    assert not OUT.exists(); OUT.mkdir(parents=True)
    detector=Locator(); recognizer=load_recognizer()
    rows=[decide(item,detector,recognizer) for item in items]
    dump(OUT/'decisions.json',rows)
    dump(OUT/'decision_lock.json',{'n':len(rows),'decisions_sha256':digest(OUT/'decisions.json'),
         'script_sha256':digest(__file__),'protocol_sha256':digest(PROTOCOL),
         'manifest_sha256':digest(MANIFEST),'ocr_model_sha256':RECOGNIZER_SHA})
    print(json.dumps({'n':len(rows),'reasons':dict(Counter(r['reason'] for r in rows)),
                      'decisions_sha256':digest(OUT/'decisions.json')},ensure_ascii=False))

def score():
    lock=json.loads((OUT/'decision_lock.json').read_text())
    assert lock['decisions_sha256']==digest(OUT/'decisions.json') and lock['script_sha256']==digest(__file__)
    assert lock['protocol_sha256']==digest(PROTOCOL) and lock['manifest_sha256']==digest(MANIFEST)
    rows=json.loads((OUT/'decisions.json').read_text()); assert len(rows)==64
    scores=[]; deltas=[]
    with completed_db(ACTION_RUN,'inference_complete') as (db,_):
        targets=read_fit_dev(db,ACTION_RUN/'data/fit_dev_targets_private.json',ACTION_RUN/'fit_dev_scores.json')
        for r in rows:
            data=targets['dev_qa',r['id']]; baseline=data[BASELINE]['score']; arm=r['selected_arm']
            delta=0 if arm==BASELINE else data[arm]['score']-baseline
            scores.append(baseline); deltas.append(delta)
    deltas=np.asarray(deltas); scores=np.asarray(scores)
    time=np.asarray([r['frontend_ms'] for r in rows])
    result={'n':64,'decisions_sha256':lock['decisions_sha256'],'reason_counts':dict(Counter(r['reason'] for r in rows)),
            'strict_unique_anchor':sum(len(r.get('matching_indices',[]))==1 for r in rows),
            'candidate_switched':sum(r['selected_arm']!=BASELINE for r in rows),
            'gain':int((deltas>1e-9).sum()),'loss':int((deltas< -1e-9).sum()),
            'actual_quality':paired(scores+deltas,scores),
            'cpu_frontend_ms':{'mean':float(time.mean()),'p50':float(np.median(time)),
                               'p95':float(np.quantile(time,.95))},
            'no_gpu':True,'confirm_answers_read':False}
    dump(OUT/'summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    if sys.argv[1:] == ['decide']: decide_all()
    elif sys.argv[1:] == ['score']: score()
    else: raise SystemExit('Use decide or score')
