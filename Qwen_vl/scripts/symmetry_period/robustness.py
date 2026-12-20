"""Supplement: conservative length-cap bounds and exact whole-cell overlap."""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from analyze_period import draws_for, metrics
from panel_period import DY, digest


def main(out):
    report=json.loads((out/'summary.json').read_text())
    assert digest(out/'answers.csv')==report['sha256']['answers.csv']
    assert digest(out/'predictions.jsonl')==report['sha256']['predictions.jsonl']
    with (out/'answers.csv').open() as f:
        idx={(int(r['page']),int(r['target']),r['arm'],int(r['dy'])):r for r in csv.DictReader(f)}
    pages=json.loads((out/'panel.json').read_text())
    draws=draws_for(pages)
    bounds={}
    for a in ('fresh','fixed','down','phase'):
        values=[]
        for i in range(len(pages)):
            for t in range(2):
                records=[idx[i,t,a,d] for d in DY]
                options=[(0,1) if int(r['truncated']) else (int(r['hit']),) for r in records]
                x=np.array(list(itertools.product(*options)),dtype=float)
                effects,lags=metrics(x[:,None,:])
                z=np.column_stack([effects['D1'],effects['D2'],effects['T'],x[:,[4,8]].mean(1),
                                   abs(x[:,[4,8]]-x[:,:1]).mean(1),x[:,4:].mean(1),lags[32]])
                values.append([z.min(0),z.max(0)])
        bounds[a]=np.array(values).reshape(len(pages),2,2,7).mean(1)

    def limits(z):
        boot=z[draws].mean(1)
        return dict(range=z.mean(0).tolist(),outer=[float(np.percentile(boot[:,0],2.5)),
                                                     float(np.percentile(boot[:,1],97.5))])

    result={label:limits(bounds['fresh'][:,:,k]) for k,label in enumerate(('D1','D2','T'))}
    # List stable failures separately from stable successes.
    result['transitions']={}
    for a in ('fresh','fixed','down','phase'):
        groups={}
        for name,pairs in [('from_zero',[(0,32),(0,64)]),
                           ('one_cell',[(d,d+32) for d in DY[:5]])]:
            tally={k:0 for k in ('00','01','10','11')}
            for i in range(len(pages)):
                for t in range(2):
                    for first,last in pairs:
                        tally[idx[i,t,a,first]['hit']+idx[i,t,a,last]['hit']]+=1
            groups[name]=tally
        result['transitions'][a]=groups
    patterns=[''.join(idx[i,t,'fresh',d]['hit'] for d in DY) for i in range(len(pages)) for t in range(2)]
    result['repeated_nonconstant']=sum(x[:5]==x[4:] and len(set(x))>1 for x in patterns)
    for a,b in [('down','fixed'),('fresh','down'),('fresh','phase')]:
        first=5 if b=='phase' else 3
        for k,label in enumerate(('accuracy','flip')):
            result[a+'_'+b+'_'+label]=limits(bounds[a][:,:,first+k]-bounds[b][:,::-1,first+k])
    # Single-step translated overlap, including the 32->64 pair with its own source.
    raw=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    selections={(r['page'],r['dy']):r for r in raw if r['arm']=='fresh' and r['target']==0}
    for key in ('dominant','anchors'):
        overlaps=[]
        for i in range(len(pages)):
            for d in DY[:5]:
                moved={(j+32)%1024 for j in selections[i,d][key]}
                overlaps.append(len(moved.intersection(selections[i,d+32][key]))/len(moved))
        result['aligned_'+key]=float(np.mean(overlaps))
    # Feasibility of mixing dominant tokens and anchors. Only exact translations.
    by_image={(r['page'],r['dy'],r['arm']):r for r in raw if r['target']==0}
    for a,b in [('fresh','down'),('down','fresh')]:
        counts=[len(set(by_image[i,d,a]['dominant']) & set(by_image[i,d,b]['anchors']))
                for i in range(len(pages)) for d in (32,64)]
        result[a+'_dominant_'+b+'_anchor_conflicts']=dict(images=len(counts),
            affected=sum(v>0 for v in counts),maximum=max(counts),mean=float(np.mean(counts)))
    (out/'supplement.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':
    main(Path(sys.argv[1]))
