"""Post-hoc, raw-ledger audit of direct support, caps and paired effects."""
import json
import sys
from pathlib import Path

import numpy as np
from study import correct,intervals,load,save,verify,ledger

out=Path(sys.argv[1]).resolve()
pages=verify(out)
s=load(out/'summary.json')
idx=ledger(out,len(pages)*66)
ci=intervals(pages,2026121704)
result={}
for name,changes in [('anchors',[('FF','FT'),('TF','TT')]),('dominant',[('FF','TF'),('FT','TT')])]:
    examples=[]
    for p in pages:
        for t,slot in enumerate(p['slots']):
            gold=p['numbers'][slot]
            for y in (32,64):
                label,num=[set(map(int,v)) for v in p['images'][str(y)]['ink'][t]]
                for a,b in changes:
                    z,u,v=[idx[p['page'],t,k,arm] for k,arm in [(0,'rawF'),(y,a),(y,b)]]
                    assert not z['truncated']
                    base,x,w=[int(correct(r['prediction'],[gold])) for r in (z,u,v)]
                    delta=abs(x-base)-abs(w-base)
                    lo,hi=delta,delta
                    if u['truncated']:
                        lo-=abs(x-base)
                        hi+=1-abs(x-base)
                    if v['truncated']:
                        lo-=1-abs(w-base)
                        hi+=abs(w-base)
                    changed=set(u[name])^set(v[name])
                    examples.append([delta,lo,hi,int(x!=w),int(not changed&(label|num)),x-w])
    data=np.asarray(examples).reshape(32,-1,6)
    delta,lo,hi,ch,stable,accuracy=data.transpose(2,0,1)
    assert np.isclose(delta.mean(),s['contrasts'][name+'_flip'][0])
    assert np.isclose(accuracy.mean(),s['contrasts'][name+'_accuracy'][0])
    result[name]=dict(cap_outer=[ci(lo)[1],ci(hi)[2]],discordance=ci(ch),
        stable_ink=int(stable.sum()),stable_ink_discordant=int((ch*stable).sum()),
        total=int(ch.size),discordant=int(ch.sum()),stable_rate=ci(ch,stable),
        changed_rate=ci(ch,1-stable))
    if name=='anchors':
        anchor_delta=delta
result['dominant_minus_anchor']=ci(delta-anchor_delta)
save(out/'posthoc.json',result)
print(json.dumps(result))
