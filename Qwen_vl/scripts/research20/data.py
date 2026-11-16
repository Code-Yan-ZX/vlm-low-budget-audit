"""Reuse exposed exploration inputs; never promote them to independent tests."""
from __future__ import annotations
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.idea_sweep.runtime import score_item as vqa_score
from scripts.student_broad.runtime import prompt_text
from scripts.student_broad import metrics as broad_metrics

QWEN=Path(__file__).resolve().parents[2]


def order(rows, tag):
    return sorted(rows,key=lambda r:hashlib.sha256((tag+':'+r['item_id']).encode()).hexdigest())


def unique(rows, n, excluded=None):
    parents=set(excluded or []); hashes=set(); result=[]
    for row in rows:
        if row['parent_id'] in parents or row['image_sha256'] in hashes: continue
        parents.add(row['parent_id']); hashes.add(row['image_sha256']); result.append(row)
        if len(result)==n: return result
    raise ValueError(f'Only {len(result)} distinct parents available for requested {n}')


def build(run):
    run=Path(run);path=run/'manifest.json'
    if path.exists():return json.loads(path.read_text())
    context_path=QWEN/'outputs/context_substitution/run_20261116/manifest.json'
    broad_path=QWEN/'outputs/student_broad/run_20261113_v2/manifest.json'
    paired_path=QWEN/'outputs/paired_pruning/run_20261111/data/manifest.json'
    context=json.loads(context_path.read_text());broad=json.loads(broad_path.read_text())
    datasets={}; reserved=[]
    for dataset,splits in sorted(context['datasets'].items()):
        ranked=order(splits['screen'],'research20-screen-v1')
        datasets[dataset]={'dev':splits['dev'], 'screen':unique(ranked,16), 'expanded':ranked}
        reserved.extend({k:row[k] for k in ('dataset','item_id','parent_id','image_sha256','pixel_sha256')}
                        for row in splits['confirm'])
    reserved_parents={r['parent_id'] for r in reserved}
    used={r['parent_id'] for s in datasets.values() for r in s['expanded']+s['dev']}
    for dataset in ('AI2D_TEST','ChartQA_TEST','POPE'):
        rows=[dict(r,inference_question=prompt_text(r)) for r in broad['datasets'][dataset]['items']
              if r.get('has_image',True)]
        rows=order(rows,'research20-side-v1')
        if dataset=='POPE':
            yes=unique([r for r in rows if r['answers']==['Yes']],8,used|reserved_parents)
            no=unique([r for r in rows if r['answers']==['No']],8,
                      used|reserved_parents|{r['parent_id'] for r in yes})
            selected=yes+no
        else:selected=unique(rows,16,used|reserved_parents)
        used.update(r['parent_id'] for r in selected)
        dev=unique(rows,1,used|reserved_parents);used.update(r['parent_id'] for r in dev)
        datasets[dataset]={'dev':dev,'screen':selected,'expanded':selected}
    # Real human questions on exposed DocVQA parents. No oracle success filter.
    paired=json.loads(paired_path.read_text())
    available=[dict(r,dataset='DocVQA_TRAIN',item_id='r20_exposed_'+r['page_id'],
                    original_questions=r['questions'],question=r['questions'][0]['question'],
                    answers=r['questions'][0]['answers'],historical_role='paired_test_observed')
               for r in paired['splits']['test']]
    docs=unique(order(available,'research20-workloads-v2'),12,reserved_parents)
    if not docs:raise ValueError('No exposed multiquestion pages')
    multi=[];bundles=[]
    for doc in docs:
        questions=sorted(doc['original_questions'],key=lambda r:r['item_id'])[:4]
        group=[]
        for q in questions:
            item={**doc, 'item_id':'r20_multi_'+q['item_id'], 'question':q['question'],
                  'answers':q['answers'],'workload_group':doc['parent_id']}
            item.pop('original_questions',None);group.append(item)
        multi.append(group)
        text='Answer every numbered question using this image. Write one short answer per line, prefixed by its number.\n'
        text+='\n'.join(f'{i+1}. {q["question"]}' for i,q in enumerate(questions))
        bundle={**doc,'item_id':'r20_bundle_'+doc['item_id'],'question':text,
                'bundle_answers':[q['answers'] for q in questions],
                'bundle_questions':[q['question'] for q in questions]}
        bundle.pop('original_questions',None);bundles.append(bundle)
    all_screen=[r for s in datasets.values() for r in s['screen']]
    if len({r['parent_id'] for r in all_screen})!=len(all_screen):
        raise ValueError('Screen parent duplication')
    if {r['parent_id'] for r in all_screen}&reserved_parents:
        raise ValueError('Reserved confirmation parent used')
    for row in all_screen+[r for s in datasets.values() for r in s['dev']]:
        if sha256(row['image_path'])!=row['image_sha256']:raise ValueError('Source image mismatch')
    value=dict(schema=1,datasets=datasets,multiquestion=multi,bundles=bundles,
        sources={str(context_path):sha256(context_path),str(broad_path):sha256(broad_path),str(paired_path):sha256(paired_path)},
        confirmation_identity_only=reserved,
        exposure_policy='Every inference image is already explored. Reserved confirmation identities excluded; no confirmation generation/scoring or answer-driven filtering.',
        selection_policy='SHA256 item-id ordering, one parent per screen row; POPE predeclared 8 Yes + 8 No; no prediction filtering.',
        counts=dict(screen=len(all_screen),dev=sum(len(s['dev']) for s in datasets.values()),
                    bundles=len(bundles),multiquestion_calls=sum(map(len,multi)),
                    confirmation_unused=len(reserved)))
    atomic_json(path,value,frozen=True)
    atomic_json(run/'data_usage.json',dict(sources=value['sources'],counts=value['counts'],
        all_exploratory=True,confirmation_model_calls=0,confirmation_metric_calls=0,
        declared_before_candidate_predictions=True),frozen=True)
    return value


def score(item,text):
    if 'bundle_answers' in item:
        extracted={}
        for line in text.splitlines():
            match=re.match(r'^\s*(\d+)[.)\]:-]\s*(.*?)\s*$',line)
            if match:extracted[int(match[1])]=match[2]
        parts=[vqa_score(dict(item,answers=answers),extracted.get(i+1,''))
               for i,answers in enumerate(item['bundle_answers'])]
        return sum(parts)/len(parts),dict(parts=parts,parsed_slots=len(extracted),all_correct=all(s>=.8 for s in parts))
    if item['dataset'] in ('AI2D_TEST','ChartQA_TEST','POPE'):
        value=broad_metrics.score_item(item['dataset'],text,item['answers'],metadata=item)
        parsed=broad_metrics.parse_prediction(item['dataset'],text,item)
        return value,dict(parsed=parsed,metric=broad_metrics.metric_name(item['dataset']))
    return vqa_score(item,text),dict(metric='VQA consensus' if item['dataset']=='TextVQA_TRAIN' else 'ANLS')
