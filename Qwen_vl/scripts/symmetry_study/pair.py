"""Same versus different values, balancing digit identity and total frequency."""
import re
import sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from study import FONT,correct,digest,finish,freeze,intervals,ledger,verify
from plans import PLAIN

SEED=2026121705
TAGS=('XXYY','YYXX','XYXY','YXYX','XYYX','YXXY')
ARMS=PLAIN+('vz',)


def edit(out,p,orig):
    i=p['page']
    cells=p['slots']+[(s+20)%40 for s in p['slots']]
    x=p['numbers'][cells[0]]
    j=i%5
    for step in range(1,10):
        y=x[:j]+str((int(x[j])+step)%10)+x[j+1:]
        if y[0]!='0' and y not in p['numbers']:
            break
    assert y[0]!='0' and y not in p['numbers']
    p.update(values=[x,y],digit=j,variants={},cells=cells)
    font=ImageFont.truetype(str(FONT),p['font'])
    for tag in TAGS:
        im=orig.copy()
        draw=ImageDraw.Draw(im)
        for s,v in zip(cells,tag):
            l,t,r,b=p['boxes'][s][1]
            im.paste('white',(l,t,r,b))
            draw.text((l+4,t+20),x if v=='X' else y,font=font,anchor='lm',fill='#171717')
        final=Image.new('RGB',orig.size,'white')
        final.paste(im,(0,-16))
        file=f'images/{i:02d}_{tag}.png'
        final.save(out/file)
        p['variants'][tag]=dict(file=file,sha256=digest(out/file))
        if tag==TAGS[0]:
            first=im
    orig.paste(first)


def check(out,p):
    assert len(set(p['cells']))==4
    assert [j for j,(a,b) in enumerate(zip(*p['values'])) if a!=b]==[p['digit']]
    assert p['images']['0']['sha256']==p['variants'][TAGS[0]]['sha256']
    assert len({r['sha256'] for r in p['variants'].values()})==6
    tiles={}
    for tag in TAGS:
        rec=p['variants'][tag]
        assert digest(out/rec['file'])==rec['sha256']
        im=Image.open(out/rec['file']).convert('RGB')
        for s,c in zip(p['cells'],tag):
            box=tuple(p['boxes'][s][1])
            tile=im.crop(box).tobytes()
            assert tiles.setdefault(c,tile)==tile
            im.paste('white',box)
        if tag==TAGS[0]:
            blank=im.tobytes()
        assert im.tobytes()==blank
    assert tiles['X']!=tiles['Y']


def evaluate(eng,out,p,stream):
    from engine import prepare,encode,emit,sparse,torch
    check(out,p)
    for side,plain in zip((1024,512,544),PLAIN):
        batch=[]
        vz=[]
        for tag in TAGS:
            q=prepare(eng,out/p['variants'][tag]['file'],p['questions'],side)
            if not batch:
                prompts=q
            assert all(torch.equal(a['ids'],b['ids']) for a,b in zip(q,prompts))
            if side==1024:
                V,DS,_,key,pair=encode(eng,q[0])
                vz.append(('vz',0,sparse(V,DS,key,pair),dict(dominant=pair[0],anchors=pair[1],tag=tag)))
            else:
                V,DS=eng.encode(q[0])
            batch.append((plain,0,(None,V,DS,None),dict(tag=tag)))
        for t,prep in enumerate(prompts):
            for items in (batch,vz):
                if items:
                    # Remap only the ledger key, retain the real prompt and batch.
                    from io import StringIO
                    import json
                    buffer=StringIO()
                    emit(eng,buffer,p,t,prep,side,items,p['page']==0)
                    for j,line in enumerate(buffer.getvalue().splitlines()):
                        row=json.loads(line)
                        assert row['tag']==TAGS[j]
                        row.update(parent=p['page'],page=6*p['page']+j)
                        stream.write(json.dumps(row)+'\n')
                    stream.flush()


def score(out):
    pages=verify(out)
    idx=ledger(out,len(pages)*48)
    rows=[]
    for p in pages:
        check(out,p)
        for j,tag in enumerate(TAGS):
            i=p['page']*6+j
            for t in range(2):
                for a in ARMS:
                    r=idx[i,t,0,a]
                    assert (r['tag'],r['parent'],r['question'])==(tag,p['page'],p['questions'][t])
                    if a=='vz':
                        assert len(set(r['dominant']+r['anchors']))==256
                        assert all(r[k]==idx[i,0,0,a][k] for k in ('dominant','anchors'))
                    gold,foil=p['values'][::1 if tag[t]=='X' else -1]
                    pred=r['prediction']
                    digits=pred.strip()
                    if not re.fullmatch('[0-9]{5}',digits):
                        digits='-----'
                    bits=[int(u==v) for u,v in zip(gold,digits)]
                    focal=bits.pop(p['digit'])
                    rows.append(dict(page=i,parent=p['page'],target=t,arm=a,dy=0,tag=tag,gold=gold,
                        answer=pred,hit=int(correct(pred,[gold])),foil=int(correct(pred,[foil])),
                        focal=focal,rest=sum(bits)/4,truncated=int(r['truncated'])))
    ci=intervals(pages,SEED)
    detail={}
    gaps={}
    contrasts={}
    for a in ARMS:
        def field(k):
            return np.array([r[k] for r in rows if r['arm']==a]).reshape(len(pages),6,2)
        def diff(v):
            return v[:,:2].mean(1)-v[:,2:].mean(1)
        h=field('hit')
        f=field('focal')
        o=field('rest')
        pred=field('answer')
        gaps[a]=diff(h)
        detail[a]=dict(same=int(h[:,:2].sum()),different=int(h[:,2:].sum()),by_layout=h.sum((0,2)).tolist(),
            gap=ci(diff(h)),digit_gap=ci(diff(f)),other_gap=ci(diff(o)),specific=ci(diff(f-o)),
            other_value=int(field('foil')[:,2:].sum()),same_output=int((pred[:,2:,0]==pred[:,2:,1]).sum()),
            both_same=int(h[:,:2].prod(2).sum()),both_diff=int(h[:,2:].prod(2).sum()),
            swapped_both=int((h[:,2::2]*h[:,3::2]).sum()),
            across_gap=ci(h[:,:2].mean(1)-h[:,2:4].mean(1)),diagonal_gap=ci(h[:,:2].mean(1)-h[:,4:].mean(1)))
    for a in PLAIN:
        contrasts['gap_vz_minus_'+a]=ci(gaps['vz']-gaps[a])
    contrasts.update(vz_gap=detail['vz']['gap'],vz_digit_specific=detail['vz']['specific'])
    finish(out,rows,contrasts,detail)


if __name__=='__main__':
    mode,path=sys.argv[1:]
    out=Path(path).resolve()
    if mode=='freeze':
        freeze(out,SEED,32,[0],'symmetry_pair_protocol_20261217.md',lambda p,im:edit(out,p,im))
        for p in verify(out):
            check(out,p)
    elif mode=='infer':
        from engine import run
        run(out,SEED,evaluate)
    else:
        assert mode=='score'
        score(out)
