"""Post hoc bounds if every answer that reached the length cap were unknown."""
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

from design import ARMS, SEED, SHIFTS, digest


def main(out):
    report = json.loads((out/'summary.json').read_text())
    assert digest(out/'answers.csv') == report['sha256']['answers.csv']
    with (out/'answers.csv').open() as f:
        rows = list(csv.DictReader(f))
    idx = {(int(r['page']),int(r['target']),r['arm'],int(r['dy'])):r for r in rows}
    bounds = {}
    for arm in ARMS:
        by_item = []
        for i in range(32):
            for t in range(2):
                r = [idx[i,t,arm,d] for d in SHIFTS]
                opts = [(0,1) if int(v['truncated']) else (int(v['hit']),) for v in r]
                outcomes = []
                for a,b,c in itertools.product(*opts):
                    h = (abs(a-b)+abs(b-c))/2
                    outcomes.append([(a+b+c)/3,h,h-abs(a-c)])
                by_item.append([np.min(outcomes,axis=0),np.max(outcomes,axis=0)])
        bounds[arm] = np.array(by_item).reshape(32,2,2,3).mean(1)
    fonts = np.array([int(idx[i,0,'full',0]['font']) for i in range(32)])
    rng = np.random.default_rng(SEED)
    draws = np.hstack([rng.choice(g,(10000,len(g))) for g in
                       [np.flatnonzero(fonts==f) for f in sorted(set(fonts))]])

    def extrema(x):
        means = x[draws].mean(1)
        return dict(range=x.mean(0).tolist(),outer_percentiles=[
            float(np.percentile(means[:,0],2.5)),float(np.percentile(means[:,1],97.5))])

    checks = {'H_minus_G':extrema(bounds['visionzip'][:,:,2])}
    for a in ['rres','full']:
        checks['H_minus_'+a]=extrema(bounds['visionzip'][:,:,1]-bounds[a][:,::-1,1])
    for a in ['random','visionzip','label']:
        checks['digits_minus_'+a]=extrema(bounds['digits'][:,:,0]-bounds[a][:,::-1,0])
    checks['truncated'] = sum(int(r['truncated']) for r in rows)
    checks['affected_pages'] = sorted(set(int(r['page']) for r in rows if int(r['truncated'])))
    # Exploratory only: compare questions with the same number of true promotions.
    subsets = {}
    for dose in (1,2):
        matches = [(i,t,d) for i in range(32) for t in range(2) for d in SHIFTS
                   if all(int(idx[i,t,a,d]['direct'])==dose for a in ('label','digits'))]
        counts = {a:sum(int(idx[i,t,a,d]['hit']) for i,t,d in matches) for a in ARMS}
        subsets[dose] = dict(n=len(matches),parents=len({i for i,t,d in matches}),hits=counts)
    checks['matched_promotions']=subsets
    (out/'sensitivity.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
