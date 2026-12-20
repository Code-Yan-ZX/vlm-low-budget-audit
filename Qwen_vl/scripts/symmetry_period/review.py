"""Assemble the offline review with data from all nine positions, without external scripts."""
import csv
import json
import sys
from pathlib import Path

from panel_period import ARMS, DY, HERE, digest


def main(out):
    summary=json.loads((out/'summary.json').read_text())
    for key in ('predictions.jsonl','freeze.json','answers.csv'):
        assert digest(out/key)==summary['sha256'][key]
    with (out/'answers.csv').open() as f:
        rows={(int(x['page']),int(x['target']),x['arm'],int(x['dy'])):x for x in csv.DictReader(f)}
    raw=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    lookup={(x['page'],x['arm'],x['dy']):x for x in raw if x['target']==0}
    data=[]
    for p in json.loads((out/'panel.json').read_text()):
        i=p['page']
        for t,slot in enumerate(p['slots']):
            answers={}
            for a in ARMS:
                answers[a]=[]
                for d in DY:
                    v=rows[i,t,a,d]
                    x=54+476*p['column']
                    y=p['boxes'][slot][0][1]+d-12
                    cells=[j for j in lookup[i,a,d].get('dominant',[]) if
                           x-32<(j%32)*32<x+440 and y-32<(j//32)*32<y+64]
                    answers[a].append([v['answer'],int(v['hit']),v['number_coverage'],cells])
            data.append(dict(page=i,name=p['names'][slot],gold=p['numbers'][slot],size=p['font'],
                             y=p['boxes'][slot][0][1]-12,x=54+476*p['column'],answers=answers,
                             paths=[p['images'][str(d)]['file'] for d in DY]))
    payload=json.dumps(dict(data=data,arms=summary['arms']),separators=(',',':')).replace('<',r'\u003c')
    html=(HERE/'review.html').read_text().replace('/*PAYLOAD*/',payload)
    (out/'review.html').write_text(html)


if __name__=='__main__':
    main(Path(sys.argv[1]))
