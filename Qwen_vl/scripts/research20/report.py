"""Read-only, partial-progress-safe analysis of the Research20 result ledger.

All uncertainty is exploratory, parent-clustered and domain-stratified. Missing
predictions never become zeros. Pilot, screen, long bundles and shared-prefix
workloads remain separate. Every report has an immutable timestamped snapshot.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

import numpy as np

from scripts.paired_pruning.artifacts import atomic_json, sha256
from .catalog import ARMS, IDEAS, workload_names

MAIN = ('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN')
SIDE = ('AI2D_TEST','ChartQA_TEST','POPE')
QUALITY_PHASES = ('pilot','screen','bundle','multiquestion')
EPS = 1e-10


def finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def read_calls(path):
    """Use a consistent SQLite snapshot without modifying journal settings."""
    path=Path(path)
    if not path.exists():return []
    db=sqlite3.connect(f'file:{path.resolve()}?mode=ro',uri=True,timeout=30)
    try:
        db.execute('BEGIN')
        rows=[]
        for phase,item,arm,cap,block,payload in db.execute('SELECT phase,item,arm,cap,block,payload FROM calls'):
            value=json.loads(payload)
            nested=value.get('output',value.get('raw',{}))
            if isinstance(nested,dict):value={**nested,**value}
            rows.append(dict(value,phase=phase,item=item,arm=arm,cap=cap,block=block))
        return rows
    finally:db.close()


def roster(manifest,phase):
    if phase=='screen':rows=[r for d in manifest['datasets'].values() for r in d['screen']]
    elif phase=='pilot':rows=[r for d in manifest['datasets'].values() for r in d['dev']]
    elif phase=='bundle':rows=manifest['bundles']
    elif phase=='multiquestion':rows=[r for group in manifest['multiquestion'] for r in group]
    else:return {}
    return {r['item_id']:r for r in rows}


def quality_records(calls,expected):
    accepted=defaultdict(dict);problems=[];duplicates=defaultdict(list)
    for row in calls:
        phase=row['phase']
        if phase not in QUALITY_PHASES:continue
        item=row.get('item_id',row['item']);key=(phase,row['arm'],item)
        if row.get('status')!='complete' or not finite(row.get('score')):
            problems.append(dict(key=key,reason='not_complete_or_missing_finite_score'));continue
        source=expected[phase].get(item)
        if source is None:
            problems.append(dict(key=key,reason='item_not_in_frozen_phase_roster'));continue
        if any(row.get(k,source[k])!=source[k] for k in ('dataset','parent_id')):
            problems.append(dict(key=key,reason='identity_mismatch'));continue
        duplicates[key].append(dict(row,item_id=item,dataset=source['dataset'],parent_id=source['parent_id']))
    for (phase,arm,item),rows in duplicates.items():
        signatures={(r['score'],tuple(r.get('token_ids',[])),r.get('text','')) for r in rows}
        if len(signatures)>1:
            problems.append(dict(key=(phase,arm,item),reason='ambiguous_multiple_QA_outputs',count=len(rows)))
            continue
        accepted[phase,arm][item]=sorted(rows,key=lambda r:(r['block'],r['cap']))[0]
    return accepted,problems


def parent_values(records,domains,field='score'):
    groups=defaultdict(lambda:defaultdict(list))
    for row in records.values():
        if row['dataset'] in domains:groups[row['dataset']][row['parent_id']].append(row[field])
    return {domain:{parent:float(np.mean(values)) for parent,values in parents.items()}
            for domain,parents in groups.items()}


def estimate(groups,domains,bootstrap=2000,tag=''):
    observed=[d for d in domains if groups.get(d)]
    if not observed:return dict(mean=None,ci95=None,parents=0,observed_domains=[],all_domains_present=False)
    arrays=[np.array(list(groups[d].values()),dtype=float) for d in observed]
    mean=float(np.mean([a.mean() for a in arrays]))
    ci=None
    if bootstrap and all(len(a)>=2 for a in arrays):
        seed=int(hashlib.sha256(tag.encode()).hexdigest()[:16],16)
        rng=np.random.default_rng(seed)
        samples=sum(a[rng.integers(len(a),size=(bootstrap,len(a)))].mean(1) for a in arrays)/len(arrays)
        ci=[float(v) for v in np.quantile(samples,[.025,.975])]
    return dict(mean=mean,ci95=ci,parents=sum(map(len,arrays)),
        observed_domains=observed,all_domains_present=len(observed)==len(domains),
        domain_means={d:float(np.mean(list(groups[d].values()))) for d in observed},
        uncertainty='exploratory paired/stratified parent bootstrap; fixed reported seeds; unadjusted for multiple comparisons')


def summarize(records,expected,bootstrap=2000,tag=''):
    domains=sorted({r['dataset'] for r in expected.values()})
    groups={'all':domains,'main':[d for d in MAIN if d in domains],
            'side':[d for d in SIDE if d in domains]}
    quality={name:estimate(parent_values(records,ds),ds,bootstrap,f'{tag}:{name}')
             for name,ds in groups.items() if ds}
    return dict(completed=len(records),expected=len(expected),complete=len(records)==len(expected),
        missing_item_ids=sorted(set(expected)-set(records)),quality=quality,
        datasets={d:dict(completed=sum(r['dataset']==d for r in records.values()),
                        expected=sum(r['dataset']==d for r in expected.values()),
                        **estimate(parent_values(records,[d]),[d],bootstrap,f'{tag}:{d}')) for d in domains})


def seed_mean(records_by_name,names):
    """Mean of all prespecified seed outcomes, never a vote/ensemble or best seed."""
    inputs=[records_by_name.get(n,{}) for n in names]
    common=set.intersection(*(set(r) for r in inputs)) if inputs else set()
    result={}
    for item in sorted(common):
        rows=[r[item] for r in inputs]
        if len({(r['dataset'],r['parent_id']) for r in rows})!=1:
            raise ValueError('Seed records disagree on parent identity')
        result[item]=dict(rows[0],score=float(np.mean([r['score'] for r in rows])),
            text=None,token_ids=None,seed_outputs=[dict(arm=n,score=r['score'],text=r.get('text'),
            token_ids=r.get('token_ids'),parsed=r.get('score_details',{}).get('parsed'))
            for n,r in zip(names,rows)],aggregate='prespecified_seed_mean_not_ensemble')
    return result


def paired(main,control,expected,bootstrap=2000,tag='',details=None):
    pairs={}
    for item in sorted(set(main)&set(control)&set(expected)):
        a,b=main[item],control[item]
        if (a['dataset'],a['parent_id'])!=(b['dataset'],b['parent_id']):
            raise ValueError('Paired samples have inconsistent parent identity')
        pairs[item]=dict(item_id=item,dataset=a['dataset'],parent_id=a['parent_id'],
            score=a['score']-b['score'],main_score=a['score'],control_score=b['score'])
        if details is not None:
            details.append(dict(contrast=tag,**pairs[item],
                main_prediction=a.get('seed_outputs',a.get('text')),control_prediction=b.get('seed_outputs',b.get('text')),
                main_token_ids=a.get('token_ids'),control_token_ids=b.get('token_ids'),
                outcome='improved' if a['score']>b['score']+EPS else 'degraded' if a['score']<b['score']-EPS else 'tied'))
    result=summarize(pairs,expected,bootstrap,tag)
    rows=list(pairs.values())
    result.update(improved_samples=sum(r['score']>EPS for r in rows),
        degraded_samples=sum(r['score'] < -EPS for r in rows),tied_samples=sum(abs(r['score'])<=EPS for r in rows),
        fully_repaired_samples=sum(r['main_score']>=1-EPS and r['control_score']<1-EPS for r in rows),
        fully_broken_samples=sum(r['control_score']>=1-EPS and r['main_score']<1-EPS for r in rows),
        interpretation='Positive/negative score changes; full repair/break separately use the maximum metric score 1, not an invented correctness threshold.')
    return result


def timing_summary(calls):
    accepted=[];excluded=[]
    for row in calls:
        if row['phase']!='timing':continue
        reasons=[]
        if row.get('status')!='complete':reasons.append('not_complete')
        if not finite(row.get('elapsed_ms')) or row.get('elapsed_ms',0)<=0:reasons.append('invalid_elapsed')
        if row.get('contaminated') or row.get('other_compute_before') or row.get('other_compute_after'):reasons.append('competing_compute')
        if not row.get('fresh_request') or row.get('quality_context_cache_used'):reasons.append('not_fresh')
        if not row.get('fixed_generation_length') and row['cap']!=128:reasons.append('unsupported_natural_generation_cap')
        if reasons:excluded.append(dict(arm=row['arm'],item=row['item'],cap=row['cap'],block=row['block'],reasons=reasons))
        else:accepted.append(row)
    grouped=defaultdict(list)
    for row in accepted:grouped[row['arm'],row['cap'],row['dataset'],bool(row.get('fixed_generation_length'))].append(row)
    summaries=[]
    for (arm,cap,dataset,fixed),rows in sorted(grouped.items()):
        times=[r['elapsed_ms'] for r in rows]
        stages=sorted({k for r in rows for k in r.get('stages_ms',{})})
        summaries.append(dict(arm=arm,cap=cap,dataset=dataset,calls=len(rows),
            generation_mode='fixed' if fixed else 'natural_EOS',
            mean_generated_tokens=float(np.mean([len(r.get('token_ids',[])) for r in rows])),
            truncated_calls=sum(bool(r.get('truncated')) for r in rows),
            distinct_parents=len({r['parent_id'] for r in rows}),median_ms=float(np.median(times)),
            mean_ms=float(np.mean(times)),p10_ms=float(np.quantile(times,.1)),p90_ms=float(np.quantile(times,.9)),
            stages_median_ms={k:float(np.median([r['stages_ms'][k] for r in rows if finite(r.get('stages_ms',{}).get(k))]))
                              for k in stages if any(finite(r.get('stages_ms',{}).get(k)) for r in rows)},
            peak_allocated_bytes=max((r.get('peak_allocated_bytes',0) for r in rows)),
            scope='isolated fresh requests; fixed cap=1 approximates first-token latency, fixed cap=16 measures matched-length generation, natural cap=128 measures actual output cost; model load excluded'))
    return dict(valid_calls=len(accepted),excluded_calls=excluded,by_arm_cap_dataset=summaries,
                total_measured_seconds=sum(r['elapsed_ms'] for r in accepted)/1000)


def latency_for(timing,arm,domains,cap=16):
    rows=[r for r in timing['by_arm_cap_dataset'] if r['arm']==arm and r['cap']==cap and r['dataset'] in domains]
    if {r['dataset'] for r in rows}!=set(domains):return None
    return float(np.mean([r['median_ms'] for r in rows]))


def primary_names(i):
    if i==8:return ['i08_seed11','i08_seed23','i08_seed37']
    if i==13:return ['i13_method','i13_seed23','i13_seed37']
    return [IDEAS[i]['main']]


def comparison_inputs(i,name,by_name,main):
    """Match stochastic controls by seed; aggregate only all three seeds."""
    main_names=primary_names(i);control_names=[name]
    if i==13 and name in ('i13_count','i13_no_weight'):
        control_names=[name,name+'23',name+'37']
    elif i==8 and name=='i08_shuffled':
        control_names=[name,name+'23',name+'37']
    elif i in (8,13) and name.endswith(('23','37')):
        seed=int(name[-2:]);main_names=[f'i{i:02d}_seed{seed}']
        main=by_name[main_names[0]]
    control=seed_mean(by_name,control_names) if len(control_names)>1 else by_name[name]
    return main,control,main_names,control_names


def pope_summary(records,expected):
    """Report official binary F1 separately from mean per-row accuracy."""
    rows=[(row,expected[item]) for item,row in records.items()
          if item in expected and row['dataset']=='POPE' and expected[item].get('answers')]
    if not rows:return None
    if any(row.get('seed_outputs') for row,_ in rows):
        names=[r['arm'] for r in rows[0][0]['seed_outputs']]
        per_seed={}
        for name in names:
            sub={row['item_id']:dict(row,seed_outputs=None,score=next(s['score'] for s in row['seed_outputs'] if s['arm']==name),
                 score_details={'parsed':next(s['parsed'] for s in row['seed_outputs'] if s['arm']==name)}) for row,_ in rows}
            per_seed[name]=pope_summary(sub,expected)
        return dict(per_seed=per_seed,mean_f1=float(np.mean([r['f1'] for r in per_seed.values()])),
                    scope='Mean of three individual F1 values, not an ensemble prediction')
    tp=fp=fn=unknown=0;weights=[]
    for row,source in rows:
        parsed=row.get('score_details',{}).get('parsed');yes=parsed=='Yes';gold=source['answers'][0]=='Yes'
        # The pinned official POPE evaluator explodes comma-separated categories.
        weight=len(source['category'].split(',')) if isinstance(source.get('category'),str) else 1
        weights.append(weight)
        tp+=int(yes and gold)*weight;fp+=int(yes and not gold)*weight;fn+=int(not yes and gold)*weight
        unknown+=int(parsed not in ('Yes','No'))*weight
    precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    return dict(samples=len(rows),category_expanded_rows=sum(weights),tp=tp,fp=fp,fn=fn,unknown=unknown,
        precision=precision,recall=recall,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        row_accuracy=float(np.mean([r['score'] for r,_ in rows])),
        category_expanded_accuracy=float(np.average([r['score'] for r,_ in rows],weights=weights)),
        scope='Official category-exploded binary Yes-positive F1, Unknown is non-Yes for F1 but always wrong for row accuracy. Small exploratory panel, not full POPE benchmark.')


def mechanism_audit(records):
    counters=defaultdict(list)
    for row in records.values():
        values={**row.get('metadata',{}),**row.get('audit',{})}
        for key in ('retired','retired_at','certified_head_steps','total_head_steps','full_scans',
                    'shared_prefix_hit','resident_bank_bytes','correction_norm','original_hidden_norm'):
            value=values.get(key)
            if isinstance(value,bool) or finite(value):counters[key].append(float(value))
    return {k:dict(observed=len(v),sum=float(sum(v)),mean=float(np.mean(v))) for k,v in counters.items()}


def workload_costs(quality,manifest):
    """Cold first question and amortized multiquestion costs are explicit."""
    results={};groups=manifest['multiquestion']
    for name in workload_names('multiquestion'):
        records=quality.get(('multiquestion',name),{});page=[]
        for group in groups:
            ids=[r['item_id'] for r in group]
            if not all(i in records and finite(records[i].get('elapsed_ms')) for i in ids):continue
            rows=[records[i] for i in ids]
            page.append(dict(parent_id=group[0]['parent_id'],questions=len(rows),
                first_ms=rows[0]['elapsed_ms'],later_mean_ms=float(np.mean([r['elapsed_ms'] for r in rows[1:]])) if len(rows)>1 else None,
                total_ms=sum(r['elapsed_ms'] for r in rows),amortized_ms=float(np.mean([r['elapsed_ms'] for r in rows])),
                contaminated=any(r.get('contaminated') for r in rows),
                fresh_requests=all(r.get('fresh_request') and not r.get('quality_context_cache_used') for r in rows)))
        valid=[r for r in page if r['fresh_requests'] and not r['contaminated']]
        results[name]=dict(complete_pages=len(page),expected_pages=len(groups),valid_cost_pages=len(valid),pages=page,
            visual_cache_enabled=bool(ARMS[name].get('visual_cache')),
            mean_first_ms=float(np.mean([r['first_ms'] for r in valid])) if valid else None,
            mean_amortized_ms=float(np.mean([r['amortized_ms'] for r in valid])) if valid else None,
            scope='natural output lengths; includes first question and actual cache warm-up; not the fixed-token latency panel')
    return results


def resource_summary(run,calls):
    parallel_groups={};parallel_warnings=[]
    for path in sorted((run/'parallel_workloads').glob('*.json')):
        value=json.loads(path.read_text());identity=value.get('pair_id',str(path.resolve()))
        if identity in parallel_groups:
            parallel_warnings.append(dict(path=str(path),pair_id=identity,reason='duplicate pair resource artifact; counted once'))
            continue
        parallel_groups[identity]=dict(value,path=str(path),source='parallel_resource_artifact')
    for row in calls:
        identity=row.get('parallel_pair_id')
        if identity and identity not in parallel_groups and finite(row.get('parallel_pair_wall_ms')):
            parallel_groups[identity]=dict(pair_id=identity,shared_wall_ms=row['parallel_pair_wall_ms'],
                source='ledger_fallback_group_wall_counted_once',
                peak_allocated_bytes=row.get('parallel_pair_peak_allocated_bytes'))
    serial=[r for r in calls if not r.get('parallel_pair_id')]
    pair_wall=sum(r['shared_wall_ms']/1000 for r in parallel_groups.values() if finite(r.get('shared_wall_ms')))
    serial_wall=sum(r['wall_seconds_including_audit'] for r in serial if finite(r.get('wall_seconds_including_audit')))
    replays=[dict(path=str(p),**json.loads(p.read_text())) for p in sorted((run/'cache_replays').glob('*.json'))]
    replay_wall=sum(r['seconds'] for r in replays if finite(r.get('seconds')))
    result=dict(ledger_calls=len(calls),phase_counts=dict(Counter(r['phase'] for r in calls)),
        historical_imported_QA=sum(bool(r.get('historical_import')) for r in calls),
        newly_executed_model_calls=sum(r.get('newly_executed_model_calls',0 if r.get('historical_import') else 1) for r in calls),
        recorded_request_wall_seconds=serial_wall+pair_wall,
        recorded_model_elapsed_seconds=sum(r['elapsed_ms']/1000 for r in serial if finite(r.get('elapsed_ms')))+pair_wall,
        parallel_group_count=len(parallel_groups),parallel_group_wall_seconds=pair_wall,
        parallel_groups=list(parallel_groups.values()),parallel_resource_warnings=parallel_warnings,
        cache_replays=replays,cache_replay_attempts=len(replays),cache_replay_seconds=replay_wall,
        recorded_request_plus_replay_wall_seconds=serial_wall+pair_wall+replay_wall,
        total_gpu_seconds=None,
        accounting_limits='Ledger timings are not GPU-hours. Overlapping worker elapsed times are excluded from sums; each pair shared wall is counted once. Resume cache replay is extra work. Shared preparation, model load, failures, waits and benchmarks remain separate.')
    training=run/'transport/training_report.json'
    result['training']=json.loads(training.read_text()) if training.exists() else dict(complete=False,status='not_completed')
    progress=run/'transport/state_collection_progress.json'
    if progress.exists():result['training_progress']=json.loads(progress.read_text())
    result['model_loads']=[dict(path=str(p),seconds=json.loads(p.read_text()).get('seconds')) for p in sorted(run.glob('load_*.json'))]
    result['failures']=[dict(path=str(p),**json.loads(p.read_text())) for p in sorted((run/'failures').glob('*.json'))]
    result['contaminated_timing_attempts']=len(list((run/'contaminated_timings').glob('*.json')))
    benchmarks=[]
    for p in sorted(run.glob('attempts/**/benchmark.json')):
        value=json.loads(p.read_text());benchmarks.append(dict(path=str(p),**value))
    result['benchmarks']=benchmarks
    status=run/'status.json'
    result['runner_status']=json.loads(status.read_text()) if status.exists() else None
    return result


def build_report(run,bootstrap=2000):
    run=Path(run);manifest=json.loads((run/'manifest.json').read_text());calls=read_calls(run/'results.sqlite')
    expected={p:roster(manifest,p) for p in QUALITY_PHASES}
    quality,problems=quality_records(calls,expected);timing=timing_summary(calls);details=[]
    arm_results={}
    for phase in QUALITY_PHASES:
        arm_results[phase]={name:summarize(quality.get((phase,name),{}),expected[phase],bootstrap,f'{phase}:{name}')
                           for name,a in ARMS.items() if not (phase in ('screen','pilot') and a.get('workload_only'))}
        for name,value in arm_results[phase].items():
            value['pope_f1']=pope_summary(quality.get((phase,name),{}),expected[phase])
    ideas=[]
    for i,idea in sorted(IDEAS.items()):
        names=primary_names(i);phases={}
        primary_phase='multiquestion' if i==19 else 'bundle' if i in (17,18) else 'screen'
        required_by_phase={'screen':idea['arms']}
        planned_bundle=[n for n in workload_names('bundle') if ARMS[n]['idea']==i]
        if planned_bundle:required_by_phase['bundle']=planned_bundle
        if i==19:required_by_phase['multiquestion']=workload_names('multiquestion')
        for phase in ('screen','bundle','multiquestion'):
            by_name={n:quality.get((phase,n),{}) for n in ARMS}
            main=seed_mean(by_name,names) if len(names)>1 else by_name[names[0]]
            if phase not in required_by_phase and not main and not any(by_name[n] for n in idea['arms']):continue
            summary=summarize(main,expected[phase],bootstrap,f'{phase}:idea{i}:primary')
            comparisons={}
            controls=list(dict.fromkeys([idea['control'],idea['reference'],'rres','full']+idea['arms'][1:]))
            if i==19 and phase=='multiquestion':controls=list(dict.fromkeys(controls+workload_names('multiquestion')))
            for name in controls:
                if name in names or name not in by_name:continue
                matched_main,control,main_names,control_names=comparison_inputs(i,name,by_name,main)
                comparisons[name]=paired(matched_main,control,expected[phase],bootstrap,
                    f'{phase}:idea{i}:{"+".join(main_names)}-vs-{"+".join(control_names)}',details)
                comparisons[name].update(main_arms=main_names,control_arms=control_names)
            required=required_by_phase.get(phase,[n for n in idea['arms'] if by_name[n]])
            phases[phase]=dict(primary=summary,comparisons=comparisons,
                arm_completion={n:dict(completed=len(by_name[n]),expected=len(expected[phase])) for n in required},
                all_required_arms_complete=all(len(by_name[n])==len(expected[phase]) for n in required),
                mechanism_audit=mechanism_audit(main),pope_f1=pope_summary(main,expected[phase]))
            if i==19 and phase=='multiquestion':
                phases[phase]['matched_visual_cache_comparisons']={name:paired(by_name['i19_method_vcache'],by_name[name],
                    expected[phase],bootstrap,'multiquestion:i19_method_vcache-vs-'+name,details)
                    for name in workload_names('multiquestion') if ARMS[name].get('visual_cache') and name!='i19_method_vcache'}
            if i in (11,12,13,14,17,18):
                length_groups={}
                full_records=by_name['full']
                for label,predicate in (('full_output_le_1',lambda n:n<=1),
                                        ('full_output_ge_2',lambda n:n>=2)):
                    classified={item:expected[phase][item] for item,row in full_records.items()
                                if isinstance(row.get('token_ids'),list) and predicate(len(row['token_ids']))}
                    subset={item:row for item,row in main.items() if item in classified}
                    control_main,control,_,_=comparison_inputs(i,idea['control'],by_name,main)
                    control_main={item:row for item,row in control_main.items() if item in classified}
                    length_groups[label]=dict(primary=summarize(subset,classified,bootstrap,f'{phase}:i{i}:{label}'),
                        versus_full=paired(subset,full_records,classified,bootstrap,f'{phase}:i{i}:{label}:full'),
                        versus_control=paired(control_main,control,classified,bootstrap,f'{phase}:i{i}:{label}:control'))
                phases[phase]['output_length_strata']=dict(reference='full native generated answer length, excluding EOS; independent of candidate outcome',
                    unclassified_expected_items=len(expected[phase])-len(full_records),strata=length_groups,
                    interpretation='These methods prefill densely and do not compress the first output token computation. Agreement on <=1-token answers alone cannot establish decode-KV quality preservation; EOS termination can still differ. Natural bundle output is reported separately.')
            if i in (15,17):
                reference=by_name[idea['control']]
                matched=sorted(set(main)&set(reference))
                mismatches=[item for item in matched if main[item].get('token_ids')!=reference[item].get('token_ids')]
                phases[phase]['identity_contract']=dict(matched_samples=len(matched),
                    mismatched_item_ids=mismatches,passed=not mismatches if matched else None,
                    scope='actual recorded generation including its EOS stopping; fixed-length native gates are separate')
            if i==16 and phase=='screen':
                comp=by_name['i16_method'];raster=by_name['i16_raster']
                full=by_name['i16_full'];full_raster=by_name['i16_full_raster']
                interaction={}
                for item in set(comp)&set(raster)&set(full)&set(full_raster):
                    interaction[item]=dict(comp[item],score=(comp[item]['score']-raster[item]['score'])-(full[item]['score']-full_raster[item]['score']))
                phases[phase]['compression_order_interaction']=summarize(interaction,expected[phase],bootstrap,'i16:interaction')
        evidence=phases.get(primary_phase)
        complete=all(phases[p]['all_required_arms_complete'] for p in required_by_phase)
        latency=latency_for(timing,idea['main'],MAIN)
        natural_latency=latency_for(timing,idea['main'],MAIN,128)
        rres_latency=latency_for(timing,'rres',MAIN)
        full_latency=latency_for(timing,'full',MAIN)
        if not complete:decision='finish_missing_first_round_calls'
        elif evidence.get('identity_contract',{}).get('mismatched_item_ids'):decision='identity_contract_failure_requires_numerical_or_implementation_diagnosis'
        elif idea.get('diagnostic_only'):decision='causal_diagnosis_only_not_a_deployable_success'
        elif i==18 and not evidence['mechanism_audit'].get('retired',{}).get('sum',0):decision='mechanism_not_triggered_modify_workload_or_trigger'
        elif i==17 and not evidence['mechanism_audit'].get('certified_head_steps',{}).get('sum',0):decision='certificate_no_hits_no_efficiency_evidence'
        elif latency is None:decision='complete_isolated_cost_measurement_before_resource_decision'
        else:
            contrast=evidence['comparisons'].get(idea['control'],{}).get('quality',{})
            est=contrast.get('main',contrast.get('all',{}));mean=est.get('mean');ci=est.get('ci95')
            decision=('extend_discriminating_experiment_exploratory_signal' if ci and ci[0]>0 else
                      'positive_point_estimate_uncertain_require_discrimination' if mean is not None and mean>0 else
                      'no_positive_control_effect_in_this_setting_modify_or_deprioritize')
        ideas.append(dict(**idea,primary_arms=names,primary_phase=primary_phase,
            primary_seed_aggregation='mean of all three fixed seeds, not best seed or ensemble' if len(names)>1 else 'single predefined method',
            phase_results=phases,first_round_quality_complete=complete,provisional_resource_decision=decision,
            required_first_round_phases=required_by_phase,
            formal_latency_16_main_macro_ms=latency,
            formal_latency_natural_main_macro_ms=natural_latency,
            formal_latency_vs_rres=latency/rres_latency if latency is not None and rres_latency else None,
            formal_latency_vs_full=latency/full_latency if latency is not None and full_latency else None,
            latency_seed_scope='seed11 representative deployment only' if i in (8,13) else 'predeclared primary arm',
            novelty_established=False))
        if i==19:
            ideas[-1]['workload_limitations']=['Fresh-vision and V/DS-cache-enabled arms are separate matched sets; the cached set validates the new question preprocessed pixels before reusing V/DS.',
                f"All {len(workload_names('multiquestion'))} registered multiquestion arms are required, including R-res/student and prefix/visual-cache controls; report incomplete controls explicitly.",
                'First question and cache warm-up are included, and all questions on the same page are one statistical cluster.']
    # An explicit measured-cost neighbor, not token-count matching.
    cost_neighbors=[]
    for idea in ideas:
        cost=idea['formal_latency_16_main_macro_ms']
        main=idea['phase_results']['screen']['primary']
        if cost is None or not main['complete']:continue
        eligible=[]
        for baseline in ('rres','dense768','dense896','full'):
            bcost=latency_for(timing,baseline,MAIN)
            if bcost and arm_results['screen'][baseline]['complete']:
                eligible.append((abs(math.log(cost/bcost)),baseline,bcost))
        if eligible:
            _,name,bcost=min(eligible)
            cost_neighbors.append(dict(idea=idea['id'],baseline=name,cost_ratio=cost/bcost,
                approximately_cost_matched=abs(cost/bcost-1)<=.1,
                method_main_score=main['quality']['main']['mean'],
                baseline_main_score=arm_results['screen'][name]['quality']['main']['mean'],
                note='Nearest observed resolution baseline; within 10% is descriptive, not a tuned or proven equal-cost frontier. Latency uses the fixed dev panel.'))
    reserved=manifest.get('confirmation_identity_only',[])
    reserved_ids={r['item_id'] for r in reserved};reserved_parents={r['parent_id'] for r in reserved}
    boundary_violations=[dict(phase=r['phase'],item=r['item'],arm=r['arm']) for r in calls
        if r['phase'].startswith('confirm') or r['item'] in reserved_ids or r.get('parent_id') in reserved_parents]
    result=dict(schema=1,generated_utc=datetime.now(timezone.utc).isoformat(),
        run_dir=str(run.resolve()),manifest_sha256=sha256(run/'manifest.json'),report_source_sha256=sha256(__file__),
        ledger_rows=len(calls),bootstrap_replicates=bootstrap,
        all_exploratory=not boundary_violations,confirmation_predictions=len(boundary_violations),
        reserved_data_boundary_violations=boundary_violations,
        statistical_scope='Within-domain paired parent bootstrap, equal-domain macro, fixed prespecified seed average. Main OCR panel and broader side panel remain separate. No multiplicity-adjusted confirmation claim.',
        counts=dict(ideas=20,quality_complete_ideas=sum(i['first_round_quality_complete'] for i in ideas),
                    arm_count=len(ARMS),screen_arm_count=sum(not a.get('workload_only') for a in ARMS.values()),
                    phase_rows=dict(Counter(r['phase'] for r in calls))),
        ideas=ideas,arms=arm_results,timing=timing,quality_problems=problems,
        same_real_cost_neighbors=cost_neighbors,multiquestion_costs=workload_costs(quality,manifest),
        resources=resource_summary(run,calls),
        limitations=['Pilot success and queue exhaustion are not screen completion.',
                    'Missing scores are null, never imputed as zero. Partial-domain averages are explicitly flagged.',
                    'Exploratory CIs do not address best-of-20 selection or recover confirmation independence.',
                    'Synthetic carrier tests and hidden-state MSE do not establish downstream method success.',
                    'No new method is judged novel from its experimental result alone.'])
    return result,details


def _fmt(value,digits=2,mult=1):
    return '—' if value is None else f'{value*mult:.{digits}f}'


def _contrast(value):
    if not value:return '—'
    q=value.get('quality',{});est=q.get('main',q.get('all',{}));mean=est.get('mean');ci=est.get('ci95')
    if mean is None:return '—'
    return _fmt(mean,mult=100)+(f' [{ci[0]*100:.2f}, {ci[1]*100:.2f}]' if ci else ' [CI unavailable]')


def markdown(report):
    lines=['# Research20 实际进度与探索结果', '',
        f"生成时间 {report['generated_utc']}。已落盘 {report['ledger_rows']} 条结果记录，其中历史QA复用 {report['resources']['historical_imported_QA']} 条、新执行模型调用 {report['resources']['newly_executed_model_calls']} 次；20个候选中 {report['counts']['quality_complete_ideas']} 个完成其规定首轮质量面板及对照。排队、pilot、状态MSE与接口门禁均不计完成。",'',
        '全部为已暴露探索数据。差值单位为百分点，区间为按父图、域内配对bootstrap的探索95%区间，未作20方向多重比较确认。主OCR域与广域侧面板分开。空缺表示未完成/无法估计，绝不是零。','',
        '| ID | 机制 | 主要面板 | 主方法完成 | 主面板质量% | Δ机制对照 [95% CI] | ΔR-res [95% CI] | 16token耗时/R-res | 首轮状态 |',
        '|---:|---|---|---:|---:|---|---|---:|---|']
    for idea in report['ideas']:
        phase=idea['primary_phase'];p=idea['phase_results'].get(phase)
        if p:
            primary=p['primary'];q=primary['quality'];est=q.get('main',q.get('all',{}));count=f"{primary['completed']}/{primary['expected']}"
            quality=_fmt(est.get('mean'),mult=100)
            if not est.get('all_domains_present'):quality+=' (部分域)'
            ctrl=_contrast(p['comparisons'].get(idea['control']));rres=_contrast(p['comparisons'].get('rres'))
        else:count='0/—';quality=ctrl=rres='—'
        lines.append(f"| {idea['id']:02d} | {idea['title']} | {phase} | {count} | {quality} | {ctrl} | {rres} | {_fmt(idea['formal_latency_vs_rres'])} | {'质量与对照完成' if idea['first_round_quality_complete'] else '未完成'} |")
    lines+=['','08/13主结果及预设随机对照为三个固定seed的均值，不是最好seed，也不是三模型投票；13的sampling-weight对照匹配相同seed和draw。全部seed与变体在JSON中逐项报告。17/18主要面板是自然多问长输出bundle，19为同页多问，但所有方向必须完成全部screen及计划中的附加workload才计首轮完成。普通screen及按full输出长度<=1/≥2的分层均保留。POPE逐题accuracy用于侧面板配对，官方二元F1另报，二者不混称。','',
        '每个候选的修复/破坏、逐域效果、未完成item、机制触发、临时资源决策见 report.json；逐样本预测配对见 sample_pairs.jsonl。完整原始预测、token和配置保存在results.sqlite。','',
        f"正式有效计时 {report['timing']['valid_calls']} 次；污染/非fresh等排除 {len(report['timing']['excluded_calls'])} 次。固定1/16token与自然EOS(cap128)成本分列。已记录调用wall总时长 {_fmt(report['resources']['recorded_request_wall_seconds']/3600)} 小时，并发pair只计一次；断点缓存重放额外 {_fmt(report['resources']['cache_replay_seconds'])} 秒。这不是GPU小时，也不包括未计入ledger的所有共享准备、失败、等待和加载。",'',
        '训练、状态提取、失败记录、吞吐基准和模型加载成本均在JSON资源部分披露。当前没有独立确认结果，也没有任何候选由本报告自动升级为原创方法或可靠精度—成本优势。','']
    training=report['resources']['training']
    if training.get('complete'):
        vals='/'.join(f"{r['metrics']['val']['candidate']['mse_over_no_correction']:.3f}" for r in training['seeds'])
        lines+= [f"08训练已完成：FIT {training['train_parents']} / VAL {training['val_parents']} 父图，{len(training['seeds'])} 个预设seed；状态采集 {training['teacher_collection_seconds']:.2f} 秒、ridge拟合 {training['total_new_ridge_seconds']:.3f} 秒。阳性载体门禁 {'通过' if training['all_positive_pass'] else '失败'}。VAL状态MSE/不修正为 {vals}；这只是代理诊断，不能代替真实QA判断。",'']
    return '\n'.join(lines)


def write_report(run,bootstrap=2000):
    run=Path(run);report,details=build_report(run,bootstrap)
    snapshot=run/'reports'/f'{time.time_ns()}';snapshot.mkdir(parents=True,exist_ok=False)
    report['snapshot_dir']=str(snapshot.resolve())
    atomic_json(snapshot/'report.json',report,frozen=True)
    text=markdown(report);(snapshot/'report.md').write_text(text)
    with (snapshot/'sample_pairs.jsonl').open('w') as stream:
        for row in details:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    atomic_json(run/'report_latest.json',dict(snapshot_dir=str(snapshot.resolve()),generated_utc=report['generated_utc']))
    # These are convenience views; every previous view remains in reports/.
    atomic_json(run/'report.json',report)
    temp=run/'report.md.tmp';temp.write_text(text);temp.replace(run/'report.md')
    return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    parser.add_argument('--bootstrap',type=int,default=2000);args=parser.parse_args()
    report=write_report(args.run_dir,args.bootstrap)
    print(json.dumps(dict(snapshot=report['snapshot_dir'],counts=report['counts']),ensure_ascii=False))


if __name__=='__main__':main()
