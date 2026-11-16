"""CPU-only E03 report; complete quality and complete cost are separate gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from .report_r21 import cluster_ci, stratified_macro_ci

MAIN=('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')
SIDE=('AI2D_TEST','ChartQA_TEST','POPE')
STAGES=('preprocess','vision','query_embedding','selector','prefill','decode')


def read(path,default=None): return json.loads(path.read_text()) if path.exists() else default
def digest(raw): return hashlib.sha256(raw.encode()).hexdigest()


def load_rows(path):
    if not path.exists(): return []
    db=sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True)
    keys=('item_id','parent_id','dataset','image_sha256','public_prompt_sha256','score','text','token_ids',
          'status','contaminated','fixed_generation_length','elapsed_ms','stages_ms',
          'wall_seconds_including_audit','fresh_request','quality_context_cache_used','newly_executed_model_calls',
          'same_frozen_receiving_positions_gate','source_payload_sha256','source_run','source_phase','source_arm',
          'source_freeze_sha256','cost_imported','peak_allocated_bytes','peak_reserved_bytes','truncated')
    try:
        result=[]
        for phase,item,arm,cap,block,raw in db.execute('SELECT phase,item,arm,cap,block,payload FROM calls ORDER BY phase,item,arm,cap,block'):
            payload=json.loads(raw)
            row={k:payload[k] for k in keys if k in payload}
            row.update(phase=phase,item=item,arm=arm,cap=cap,block=block,payload_sha256=digest(raw))
            result.append(row)
        return result
    finally: db.close()


def wanted(config,phase):
    if phase=='screen':
        return {(phase,i['item_id'],'e03_'+v,128,0) for i in config['screen'] for v in config['variants']}
    if phase=='pilot':
        return {(phase,i['item_id'],'e03_'+v,16,0) for i in config['pilot']
                for v in (*config['variants'],'original_candidate','frozen_execution')}
    if phase=='timing':
        return {(phase,i['item_id'],'e03_'+v,cap,b) for i in config['timing'] for cap in (16,128)
                for b in range(config['timing_blocks']) for v in config['timing_arms']}
    if phase=='reference':
        return {(phase,i['item_id'],v,128,0) for i in config['screen'] for v in config['reference_arms']}
    raise ValueError(phase)


def key(row): return tuple(row[k] for k in ('phase','item','arm','cap','block'))


def coverage(config,rows,phase):
    desired=wanted(config,phase); actual={key(r) for r in rows if r['phase']==phase}
    return dict(complete=desired==actual,expected=len(desired),actual=len(actual),
                missing=[list(k) for k in sorted(desired-actual)],unexpected=[list(k) for k in sorted(actual-desired)])


def valid(row,quality=True):
    return (row.get('status')=='complete' and not row.get('contaminated') and
            (not quality or (row.get('score') is not None and np.isfinite(row['score']) and not row.get('fixed_generation_length'))))


def valid_timing(row):
    if not valid(row,False) or not row.get('fresh_request') or row.get('quality_context_cache_used'):
        return False
    if row['cap']==16:
        if row.get('fixed_generation_length') is not True or len(row.get('token_ids',[]))!=16:
            return False
    elif row['cap']==128:
        if row.get('fixed_generation_length') is not False or not valid(row,True):
            return False
    else:
        return False
    elapsed=row.get('elapsed_ms')
    if elapsed is None or not np.isfinite(elapsed) or elapsed<0:
        return False
    stages=row.get('stages_ms',{})
    return all(s in stages and np.isfinite(stages[s]) and stages[s]>=0 for s in STAGES)


def stats(rows,value='score'):
    return dict(main=stratified_macro_ci(rows,value,domains=MAIN),
        side={d:cluster_ci([r for r in rows if r['dataset']==d],value) for d in SIDE},
        domain={d:cluster_ci([r for r in rows if r['dataset']==d],value) for d in MAIN+SIDE})


def identity_checks(rows,config,run):
    """Verify imports against current read-only raw source, and new parent metadata."""
    failures=[]; original=Path(config['original_run'])
    frozen=read(run/'freeze_e03.json',{}); old=read(original/'freeze_screen.json',{})
    if not old or frozen.get('model_identity')!=old.get('model_identity'):
        failures.append(dict(reason='model identity differs or original freeze absent'))
    if frozen.get('original_source_dependency_hashes')!=old.get('files'):
        failures.append(dict(reason='original dependency identity differs'))
    # The runner verifies current files before loading; the reporter checks the
    # separately frozen exact dependencies again without importing model code.
    for path,expected_sha in frozen.get('files',{}).items():
        p=Path(path)
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected_sha:
            failures.append(dict(reason='frozen dependency changed',path=path))
    items={i['item_id']:i for i in config['screen']}
    refs={(r['item'],r['arm']):r for r in rows if r['phase']=='reference'}
    db=sqlite3.connect(f'file:{(original/"results.sqlite").resolve()}?mode=ro',uri=True)
    try:
        for ref in refs.values():
            raw=db.execute("SELECT payload FROM calls WHERE phase='screen' AND item=? AND arm=? AND cap=128 AND block=0",
                           (ref['item'],ref['arm'])).fetchone()
            if raw is None or digest(raw[0])!=ref.get('source_payload_sha256'):
                failures.append(dict(item=ref['item'],arm=ref['arm'],reason='reference source payload differs'))
            if ref.get('cost_imported') is not False:
                failures.append(dict(item=ref['item'],arm=ref['arm'],reason='reference cost boundary missing'))
    finally: db.close()
    for row in rows:
        if row['phase'] not in ('screen','reference'): continue
        item=items.get(row['item'])
        if item is None: failures.append(dict(key=key(row),reason='unexpected item')); continue
        for field in ('item_id','parent_id','dataset','image_sha256'):
            if row.get(field)!=item[field]: failures.append(dict(key=key(row),reason=field+' differs'))
        if row['phase']=='screen':
            ref=refs.get((row['item'],'i03_candidate'))
            if ref is None or row.get('public_prompt_sha256')!=ref.get('public_prompt_sha256'):
                failures.append(dict(key=key(row),reason='new/reference prompt differs'))
            if not row.get('same_frozen_receiving_positions_gate'):
                failures.append(dict(key=key(row),reason='receiving-position gate missing'))
    return failures


def build(run):
    config=read(run/'manifest.json'); rows=load_rows(run/'results.sqlite')
    populations={p:coverage(config,rows,p) for p in ('pilot','screen','reference','timing')}
    identity=identity_checks(rows,config,run)
    quality_invalid=[list(key(r)) for r in rows if r['phase'] in ('pilot','screen','reference') and not valid(r)]
    timing_invalid=[list(key(r)) for r in rows if r['phase']=='timing' and not valid_timing(r)]
    gates=all(read(run/f'{gate}_gate.json',{}).get('passed') for gate in ('cpu','pilot'))
    quality_complete=all(populations[p]['complete'] for p in ('pilot','screen','reference')) and not identity and not quality_invalid and gates
    timing_complete=populations['timing']['complete'] and not timing_invalid and not identity and gates
    table=[]; contrasts=[]; changes=[]
    refs={(r['item'],r['arm']):r for r in rows if r['phase']=='reference' and valid(r)}
    new={(r['item'],r['arm']):r for r in rows if r['phase']=='screen' and valid(r)}
    # All planned variants must be present for an item's paired analysis.
    complete_items=[i['item_id'] for i in config['screen']
                    if all((i['item_id'],'e03_'+v) in new for v in config['variants'])]
    for arm in ['e03_'+v for v in config['variants']]+config['reference_arms']:
        selected=[(new if arm.startswith('e03_') else refs).get((i,arm)) for i in complete_items]
        selected=[r for r in selected if r]
        table.append(dict(arm=arm,**stats(selected)))
    for variant in config['variants']:
        for control in config['reference_arms']:
            pairs=[]
            for item in complete_items:
                candidate=new[item,'e03_'+variant]; ref=refs.get((item,control))
                if ref is None: continue
                delta=candidate['score']-ref['score']
                rec=dict(item_id=item,parent_id=candidate['parent_id'],dataset=candidate['dataset'],
                    variant=variant,control=control,score=candidate['score'],control_score=ref['score'],delta=delta,
                    text=candidate['text'],control_text=ref['text'],candidate_payload_sha256=candidate['payload_sha256'],
                    control_source_payload_sha256=ref['source_payload_sha256'],
                    outcome='repair' if delta>0 else 'break' if delta<0 else 'tie')
                pairs.append(rec); changes.append(rec)
            main=[r for r in pairs if r['dataset'] in MAIN]
            contrasts.append(dict(variant=variant,control=control,**stats(pairs,'delta'),
                primary_control=control=='i03_candidate',main_repairs=sum(r['delta']>0 for r in main),
                main_breaks=sum(r['delta']<0 for r in main),main_ties=sum(r['delta']==0 for r in main)))
    costs=[]
    for arm in ('e03_'+v for v in config['timing_arms']):
        for cap in (16,128):
            selected=[r for r in rows if r['phase']=='timing' and r['arm']==arm and r['cap']==cap and valid_timing(r)]
            if not selected: continue
            costs.append(dict(arm=arm,cap=cap,n=len(selected),workload='fixed16' if cap==16 else 'natural128',
                elapsed_mean_ms=float(np.mean([r['elapsed_ms'] for r in selected])),
                stages_mean_ms={s:float(np.mean([r.get('stages_ms',{}).get(s,0) for r in selected])) for s in STAGES},
                mean_output_tokens=float(np.mean([len(r['token_ids']) for r in selected])),
                score_mean=None if cap==16 else float(np.mean([r['score'] for r in selected])),
                peak_allocated_max=max(r.get('peak_allocated_bytes',0) for r in selected),
                note='Three fixed dev inputs, three blocks; diagnostic prototype cost, not SOTA or independent quality validation'))
    resources=dict(activity=[read(p) for p in sorted(run.glob('activity_*.json'))],
        shared_preparations=[json.loads(line) for line in (run/'shared_preparations.jsonl').read_text().splitlines()] if (run/'shared_preparations.jsonl').exists() else [],
        failures=[str(p) for p in sorted((run/'failures').glob('*.json'))],
        contaminated_attempts=[str(p) for p in sorted((run/'contaminated_attempts').glob('*.json'))],
        resource_wait_events=[json.loads(line) for line in (run/'resource_wait.jsonl').read_text().splitlines()] if (run/'resource_wait.jsonl').exists() else [],
        preflight=read(run/'cpu_gate.json',{}),
        newly_executed_stored_calls=sum(r.get('newly_executed_model_calls',0) for r in rows),
        historical_reference_rows=sum(r['phase']=='reference' for r in rows),
        warning='Process wall includes model loading, later waits, audit and shared preparation; initial pre-load exclusivity wait and source/reference preflight are outside this clock. CPU gate duration and wait events are disclosed separately; do not add overlapping request and process clocks.')
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),run=str(run.resolve()),coverage=populations,
        confirmation_used=False,training_samples=0,training_updates=0,
        original_run=config['original_run'],independent_new_direction=False,
        quality_complete=quality_complete,timing_complete=timing_complete,identity_failures=identity,
        quality_invalid_rows=quality_invalid,timing_invalid_rows=timing_invalid,
        status='COMPLETE_EXPLORATORY' if quality_complete and timing_complete else 'INCOMPLETE_NO_COMPLETE_METHOD_CONCLUSION',
        quality_table=table,contrasts=contrasts,costs=costs,resources=resources,
        limitations=['Same 96 exposed parents; no confirmation used. No novelty or method success implied.',
            'Main three-domain macro with domain-stratified paired parent bootstrap. Side domains separate.',
            'Both new arms and all references reported; unadjusted exploratory intervals, no best-arm selection.',
            'Subgroup pair amplitude differs from PC rank-one. A positive result does not identify grouping rather than shrinkage.',
            'Native cast mean errors and all selector audit copies remain part of the measured implementation.'])
    return result,rows,changes


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run',required=True); parser.add_argument('--output',required=True)
    args=parser.parse_args(); run=Path(args.run); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    result,rows,changes=build(run)
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    for filename,content in [('raw_predictions.jsonl',rows),('paired_changes.jsonl',changes)]:
        with (out/filename).open('w') as f:
            for row in content: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    lines=['# E03 subgroup diagnostic report', '',result['status'], '',
           'Only exposed data; main Doc/Text/Info macro, side domains separate. All scores below are percentages.', '',
           '|arm|main quality|95% exploratory CI|', '|---|---:|---|']
    for r in result['quality_table']:
        m=r['main']; mean=None if m['mean'] is None else round(100*m['mean'],3)
        ci=None if m['ci95'] is None else [round(100*x,3) for x in m['ci95']]
        lines.append(f"|{r['arm']}|{mean}|{ci}|")
    lines+=['','Both new variants versus original PC candidate:','','|variant|delta pp|CI|main repairs/breaks|','|---|---:|---|---|']
    for r in result['contrasts']:
        if not r['primary_control']: continue
        m=r['main']; mean=None if m['mean'] is None else round(100*m['mean'],3)
        ci=None if m['ci95'] is None else [round(100*x,3) for x in m['ci95']]
        lines.append(f"|{r['variant']}|{mean}|{ci}|{r['main_repairs']}/{r['main_breaks']}|")
    lines+=['','Detailed per-domain scores, every reference contrast, raw repair/break, timing stages and resources are in report.json/paired_changes.jsonl.', '',*result['limitations']]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(status=result['status'],output=str(out),coverage=result['coverage'])))


if __name__=='__main__': main()
