"""CPU-only, completeness-aware exploratory report for the separate R21 run."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


VARIANTS = ('iid', 'common', 'random_shift', 'geometry')
SEEDS = (11, 23, 37)
MAIN = ('DocVQA_TRAIN', 'InfoVQA_TRAIN', 'TextVQA_TRAIN')
SIDE = ('AI2D_TEST', 'ChartQA_TEST', 'POPE')
E13_SEED_ARMS = ('i13_method', 'i13_seed23', 'i13_seed37')
REFERENCE_ARMS = ('full', 'rres', 'eadp', 'divprune', 'cdpruner', 'visionzip',
                  'uniform', 'bag11', 'bag23', 'bag37', 'attention_kv',
                  'i13_method', 'i13_seed23', 'i13_seed37')
STAGES = ('preprocess', 'vision', 'query_embedding', 'prefill', 'selector', 'decode',
          'projection_setup', 'projection_lookup')


def arm(variant, seed=11):
    return variant if variant in ('full', 'rres') else f'r21_{variant}_s{seed}'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).exists() else default


def expected(config):
    result = {}
    for phase, key, cap in (('screen', 'screen', config['cap']),
                            ('bundle', 'bundles', config['bundle_cap'])):
        result[phase] = {(phase, x['item_id'], arm(v, s), cap, 0)
                         for x in config[key] for v in VARIANTS for s in SEEDS}
    result['pilot'] = {('pilot', config['timing'][0]['item_id'], arm(v), 16, 0)
                      for v in (*VARIANTS, 'iid_fast', 'full', 'rres')}
    result['timing'] = {('timing', x['item_id'], arm(v), cap, b)
                        for x in config['timing'] for cap in (1, 16, 128)
                        for b in range(config['timing_blocks'])
                        for v in (*VARIANTS, 'iid_fast', 'full', 'rres')}
    result['timing'] |= {('timing', x['item_id'], arm(v), config['bundle_cap'], b)
                         for x in config['bundles'] for b in range(config['timing_blocks'])
                         for v in (*VARIANTS, 'iid_fast', 'full', 'rres')}
    return result


def compact(row, raw):
    payload = json.loads(raw)
    keys = ('dataset', 'item_id', 'parent_id', 'image_sha256', 'score', 'status', 'text',
            'token_ids', 'truncated', 'elapsed_ms', 'stages_ms', 'public_prompt_sha256',
            'contaminated', 'fixed_generation_length', 'newly_executed_model_calls',
            'wall_seconds_including_audit', 'peak_allocated_bytes', 'peak_reserved_bytes',
            'training_samples', 'training_updates', 'actual_visual_count',
            'quality_context_cache_used', 'fresh_request', 'completed_utc', 'cost_scope',
            'projection_resident_bytes', 'projection_setup_applied', 'elapsed_excludes')
    value = {k: payload[k] for k in keys if k in payload}
    value.update(zip(('phase', 'item', 'arm', 'cap', 'block'), row))
    value['payload_sha256'] = hashlib.sha256(raw.encode()).hexdigest()
    value['projection'] = payload.get('audit', {}).get('projection', {})
    value['first_token_from_dense_prefill'] = payload.get('audit', {}).get('first_token_from_dense_prefill')
    return value


def load_rows(path, items=None, reference=False):
    if not Path(path).exists():
        return []
    db = sqlite3.connect(f'file:{Path(path).resolve()}?mode=ro', uri=True)
    try:
        sql = 'SELECT phase,item,arm,cap,block,payload FROM calls'
        params = []
        if reference:
            sql += " WHERE phase IN ('screen','bundle') AND arm IN ("+','.join('?'*len(REFERENCE_ARMS))+')'
            params.extend(REFERENCE_ARMS)
            if items:
                sql += ' AND item IN ('+','.join('?'*len(items))+')'
                params.extend(sorted(items))
        return [compact(r[:5], r[5]) for r in db.execute(sql, params)]
    finally:
        db.close()


def cluster_ci(records, value='delta', bootstrap=5000):
    """First average repeated questions/seeds within parent, then resample parents."""
    by_parent = defaultdict(list)
    for row in records:
        by_parent[row['parent_id']].append(float(row[value]))
    x = np.array([np.mean(v) for v in by_parent.values()], dtype=float)
    if not len(x):
        return dict(mean=None, ci95=None, parents=0, observations=0)
    if len(x) == 1:
        ci = None  # one parent has no data-level uncertainty estimate
    else:
        indices = np.random.default_rng(20261116).integers(len(x), size=(bootstrap, len(x)))
        ci = np.quantile(x[indices].mean(1), [.025, .975]).tolist()
    return dict(mean=float(x.mean()), ci95=ci, parents=len(x), observations=len(records),
                bootstrap=bootstrap, unit='parent/document; all seeds averaged within parent')


def valid_quality(row):
    value = row.get('score')
    return (row.get('status') == 'complete' and not row.get('contaminated') and
            value is not None and np.isfinite(value) and not row.get('fixed_generation_length'))


def stratified_macro_ci(records, value='delta', bootstrap=5000, domains=MAIN):
    """Equal domain weights, with paired parents resampled inside each domain.

    A missing declared domain makes the primary estimand unavailable. Repeated
    questions and seed averages never count as additional independent parents.
    """
    by_domain = {d:defaultdict(list) for d in domains}
    for row in records:
        if row['dataset'] in by_domain:
            by_domain[row['dataset']][row['parent_id']].append(float(row[value]))
    arrays = {d:np.array([np.mean(v) for _,v in sorted(parents.items())], dtype=float)
              for d,parents in by_domain.items()}
    missing = [d for d,x in arrays.items() if not len(x)]
    result = dict(mean=None, ci95=None, parents=sum(map(len,arrays.values())),
        observations=sum(r['dataset'] in domains for r in records), bootstrap=bootstrap,
        domain_parent_counts={d:len(x) for d,x in arrays.items()},
        domain_means={d:float(x.mean()) if len(x) else None for d,x in arrays.items()},
        missing_domains=missing, estimand_available=not missing,
        unit='paired parent/document within domain; seeds averaged within parent',
        estimand='equal-weight macro over declared domains',
        method='domain-stratified paired parent percentile bootstrap')
    if missing:
        return result
    result['mean'] = float(np.mean([x.mean() for x in arrays.values()]))
    # One parent in any stratum cannot estimate that stratum's data uncertainty.
    if all(len(x)>1 for x in arrays.values()):
        rng = np.random.default_rng(20261116)
        boot = np.zeros(bootstrap)
        for x in arrays.values():
            boot += x[rng.integers(len(x),size=(bootstrap,len(x)))].mean(1)/len(domains)
        result['ci95'] = np.quantile(boot,[.025,.975]).tolist()
    return result


def quality_stat(records, phase, value='delta'):
    """Primary fields refer only to main screen domains or Doc-only bundles."""
    if phase == 'screen':
        result = stratified_macro_ci(records,value)
        result['analysis_population'] = 'main12: Doc/Text/Info, equal three-domain macro'
        result['side_domains'] = {d:cluster_ci([r for r in records if r['dataset']==d],value)
                                  for d in SIDE}
        result['supplement_all18_parent_pooled'] = dict(
            **cluster_ci(records,value), primary=False,
            interpretation='Supplement only: all available main and side parents pooled; different estimand')
        return result
    result = cluster_ci([r for r in records if r['dataset']=='DocVQA_TRAIN'],value)
    result['analysis_population'] = 'DocVQA long bundles only'
    return result


def quality_summary(rows, phase, config, references, model_identity_matches):
    own = [r for r in rows if r['phase'] == phase and valid_quality(r)]
    indexed = {(r['item'], r['arm']):r for r in own}
    key = 'screen' if phase == 'screen' else 'bundles'
    item_metadata = {i['item_id']:i for i in config[key]}
    table, changes, reference_rejections = [], [], []
    complete_items = [i for i in item_metadata if all((i, arm(v, s)) in indexed
                      for v in VARIANTS for s in SEEDS)]
    for variant in VARIANTS:
        for seed in (*SEEDS, 'mean_all_3'):
            records = []
            for item in complete_items:
                selected = [indexed[item, arm(variant, s)] for s in SEEDS] if seed == 'mean_all_3' else [indexed[item, arm(variant, seed)]]
                base = selected[0]
                records.append(dict(parent_id=base['parent_id'], dataset=base['dataset'],
                    score=float(np.mean([x['score'] for x in selected]))))
            per_domain = {d:cluster_ci([r for r in records if r['dataset'] == d], 'score')
                          for d in sorted({r['dataset'] for r in records})}
            table.append(dict(variant=variant, seed=seed, **quality_stat(records,phase,'score'),
                              domain_scores=per_domain))
    contrasts = []
    for control in ('iid', 'random_shift', 'common'):
        for seed in (*SEEDS, 'mean_all_3'):
            records = []
            for item in complete_items:
                seeds = SEEDS if seed == 'mean_all_3' else (seed,)
                newer = [indexed[item, arm('geometry', s)] for s in seeds]
                older = [indexed[item, arm(control, s)] for s in seeds]
                new_score = float(np.mean([r['score'] for r in newer]))
                old_score = float(np.mean([r['score'] for r in older]))
                rec = dict(phase=phase, item_id=item, parent_id=newer[0]['parent_id'],
                    dataset=newer[0]['dataset'], seed=seed, control=control,
                    geometry_score=new_score, control_score=old_score, delta=new_score-old_score,
                    outcome=('improved' if new_score>old_score else 'degraded' if new_score<old_score else 'score_tie'),
                    geometry_predictions=[r['text'] for r in newer], control_predictions=[r['text'] for r in older])
                records.append(rec); changes.append(rec)
            primary_records = [r for r in records if r['dataset'] in (MAIN if phase=='screen' else ('DocVQA_TRAIN',))]
            contrasts.append(dict(control=control, seed=seed, primary=control=='iid' and seed=='mean_all_3',
                **quality_stat(records,phase), improved=sum(r['delta']>0 for r in primary_records),
                degraded=sum(r['delta']<0 for r in primary_records), ties=sum(r['delta']==0 for r in primary_records),
                domain_effects={d:cluster_ci([r for r in records if r['dataset']==d])
                    for d in sorted({r['dataset'] for r in records})}))
    reference_table = []
    matched_references = {}
    cap = config['cap'] if phase == 'screen' else config['bundle_cap']
    for reference_arm in REFERENCE_ARMS:
        applicable = phase == 'screen' or reference_arm in (
            'full','rres','uniform','attention_kv','i13_method','i13_seed23','i13_seed37')
        records = []
        for ref in references:
            if ref['phase'] != phase or ref['arm'] != reference_arm or ref['cap'] != cap or ref['block'] != 0:
                continue
            item = ref['item']
            if item not in complete_items:
                continue
            new = indexed[item, arm('geometry', 11)]
            reasons = []
            if not model_identity_matches: reasons.append('model_identity_not_proven_equal')
            if not valid_quality(ref): reasons.append('invalid_reference_quality')
            for field in ('parent_id', 'dataset', 'image_sha256', 'public_prompt_sha256'):
                if not ref.get(field) or ref.get(field) != new.get(field): reasons.append(field+'_mismatch')
            if reasons:
                reference_rejections.append(dict(phase=phase, item=item, arm=reference_arm, reasons=reasons));continue
            new_score = float(np.mean([indexed[item, arm('geometry', s)]['score'] for s in SEEDS]))
            rec = dict(phase=phase, item_id=item, parent_id=new['parent_id'], dataset=new['dataset'],
                control='original_'+reference_arm, seed='mean_all_3', reference_score=ref['score'],
                geometry_score=new_score, delta=new_score-ref['score'],
                reference_payload_sha256=ref['payload_sha256'],
                geometry_predictions=[indexed[item, arm('geometry', s)]['text'] for s in SEEDS],
                control_predictions=[ref['text']])
            records.append(rec); changes.append(rec)
        matched_references[reference_arm] = {r['item_id']:r for r in records}
        reference_table.append(dict(arm=reference_arm, applicable=applicable,
            expected=len(item_metadata) if applicable else 0, matched=len(records),
            reference_quality=quality_stat(records,phase,'reference_score'), geometry_minus_reference=quality_stat(records,phase),
            historical_timing_reused=False))
    # E13 is a stochastic historical reference. Require all three matched seeds
    # for each input, and expose every individual seed above instead of picking one.
    seed_complete = set.intersection(*(set(matched_references[a]) for a in E13_SEED_ARMS))
    records = []
    for item in sorted(seed_complete):
        seeds = [matched_references[a][item] for a in E13_SEED_ARMS]
        rec = dict(seeds[0])
        rec.update(control='original_i13_mean_all_3', reference_seed_ids=list(SEEDS),
            reference_score=float(np.mean([r['reference_score'] for r in seeds])),
            reference_payload_sha256=[r['reference_payload_sha256'] for r in seeds],
            control_predictions=[r['control_predictions'][0] for r in seeds])
        rec['delta'] = rec['geometry_score']-rec['reference_score']
        records.append(rec);changes.append(rec)
    reference_table.append(dict(arm='i13_mean_all_3', applicable=True,
        expected=len(item_metadata),matched=len(records), reference_seed_ids=list(SEEDS),
        reference_quality=quality_stat(records,phase,'reference_score'),
        geometry_minus_reference=quality_stat(records,phase),historical_timing_reused=False,
        missing_seed_matched_items={a:sorted(set(complete_items)-set(matched_references[a])) for a in E13_SEED_ARMS}))
    return dict(expected_items=len(item_metadata), fully_paired_items=len(complete_items),
                rows=table, contrasts=contrasts, references=reference_table,
                reference_rejections=reference_rejections,
                raw_quality_rows=len(own), complete=len(complete_items)==len(item_metadata)), changes


def validate_payloads(rows, config):
    """Reject mismatched input metadata/seed arms before any summary is trusted."""
    items = {i['item_id']:i for key in ('screen','bundles','timing') for i in config[key]}
    prompts = defaultdict(set)
    issues = []
    for item in config['bundles']:
        if item.get('dataset')!='DocVQA_TRAIN':
            issues.append(dict(item=item['item_id'],reason='non_Doc_input_in_bundle_manifest'))
    for row in rows:
        item = items.get(row['item'])
        if item is None:
            issues.append(dict(key=[row[k] for k in ('phase','item','arm','cap','block')], reason='unknown_input'))
            continue
        for field in ('parent_id','dataset','image_sha256'):
            if row.get(field) != item.get(field):
                issues.append(dict(item=row['item'],arm=row['arm'],reason=field+'_mismatch'))
        if not row.get('public_prompt_sha256'):
            issues.append(dict(item=row['item'],arm=row['arm'],reason='missing_prompt_identity'))
        else:
            prompts[row['item']].add(row['public_prompt_sha256'])
        if row['phase'] in ('screen','bundle') and row.get('fixed_generation_length'):
            issues.append(dict(item=row['item'],arm=row['arm'],reason='fixed_decode_used_for_quality'))
        if row['phase']=='timing':
            should_fixed = row['cap'] in (1,16)
            if row.get('fixed_generation_length') is not should_fixed:
                issues.append(dict(item=row['item'],arm=row['arm'],reason='timing_fixed_natural_mode_mismatch'))
    for item, hashes in prompts.items():
        if len(hashes)!=1:issues.append(dict(item=item,reason='different_prompts_across_arms_or_phases'))
    return issues


def timing_summary(rows, config):
    bundle_ids = {x['item_id'] for x in config['bundles']}
    groups = defaultdict(list)
    rejected = []
    for r in rows:
        if r['phase'] != 'timing':continue
        if (r.get('status') != 'complete' or r.get('contaminated') or
                not r.get('fresh_request') or r.get('quality_context_cache_used') or r.get('elapsed_ms') is None):
            rejected.append({k:r.get(k) for k in ('item','arm','cap','block','status','contaminated')});continue
        work = 'bundle_natural_256' if r['item'] in bundle_ids else f'main_{"fixed" if r.get("fixed_generation_length") else "natural"}_{r["cap"]}'
        groups[work, r['arm']].append(r)
    table = []
    for (work, name), group in sorted(groups.items()):
        vals = np.array([r['elapsed_ms'] for r in group])
        stages = {stage:dict(mean_ms=float(np.mean([r.get('stages_ms',{}).get(stage,0.) for r in group])),
                              reported_rows=sum(stage in r.get('stages_ms',{}) for r in group)) for stage in STAGES}
        residual = [r['elapsed_ms']-sum(r.get('stages_ms',{}).values()) for r in group]
        scored = [r['score'] for r in group if r.get('score') is not None]
        table.append(dict(workload=work, arm=name, n=len(group), expected=9,
            mean_ms=float(vals.mean()), median_ms=float(np.median(vals)), min_ms=float(vals.min()), max_ms=float(vals.max()),
            stages=stages, unattributed_request_ms_mean=float(np.mean(residual)),
            parent_latency_CI=cluster_ci([dict(parent_id=r['parent_id'],delta=r['elapsed_ms']) for r in group]),
            generated_tokens_mean=float(np.mean([len(r.get('token_ids',[])) for r in group])),
            natural_quality_mean=(float(np.mean(scored)) if scored else None),
            peak_allocated_bytes_max=max(r.get('peak_allocated_bytes',0) for r in group),
            projection_resident_bytes_max=max(r.get('projection_resident_bytes',0) for r in group)))
    costs = []
    for work in sorted({k[0] for k in groups}):
        geom = {(r['item'],r['block']):r for r in groups.get((work,arm('geometry')),[])}
        for control in ('iid','iid_fast','random_shift','common','full','rres'):
            ref = {(r['item'],r['block']):r for r in groups.get((work,arm(control)),[])}
            pairs = []
            for key in geom.keys() & ref.keys():
                g, b = geom[key], ref[key]
                pairs.append(dict(parent_id=g['parent_id'], delta=g['elapsed_ms']-b['elapsed_ms'],
                                  ratio=g['elapsed_ms']/b['elapsed_ms']))
            costs.append(dict(workload=work, control=control, paired_requests=len(pairs),
                              latency_delta_ms=cluster_ci(pairs), latency_ratio=cluster_ci(pairs,'ratio')))
    return dict(rows=table, paired_costs=costs, rejected=rejected,
                expected_calls=252, accepted_calls=sum(map(len,groups.values())),
                complete=sum(map(len,groups.values()))==252 and not rejected,
                interpretation='Natural caps compare end-to-end tasks with actual output lengths; fixed1/16 isolate work. No old timings reused.')


def resources(run, rows):
    activities = [read_json(p) for p in sorted(run.glob('activity_*.json'))]
    projection = [read_json(p) for p in sorted(run.glob('projection_setup_*.json'))]
    failures = [dict(path=str(p), **read_json(p)) for p in sorted((run/'failures').glob('*.json'))]
    contaminated = [dict(path=str(p), **{k:v for k,v in read_json(p).items() if k in
        ('phase','arm','cap','block','elapsed_ms','wall_seconds_including_audit','other_compute_before','other_compute_after')})
        for p in sorted((run/'contaminated_attempts').glob('*.json'))]
    phase_counts = {phase:sum(r['phase']==phase for r in rows) for phase in sorted({r['phase'] for r in rows})}
    return dict(stored_calls_by_phase=phase_counts,
        newly_executed_model_calls_stored=sum(r.get('newly_executed_model_calls',0) for r in rows),
        completed_QA_calls=sum(r['phase'] in ('screen','bundle') for r in rows),
        model_load_seconds_sum=sum(a.get('model_load_seconds') or 0 for a in activities),
        process_wall_seconds_sum=sum(a.get('process_wall_seconds') or 0 for a in activities),
        projection_setup_ms_sum=sum(p.get('elapsed_ms',0) for p in projection),
        projection_resident_bytes=max([p.get('resident_bytes',0) for p in projection] or [0]),
        failure_count=len(failures), failures=failures,
        contaminated_discarded_attempt_count=len(contaminated), contaminated_attempts=contaminated,
        resource_wait_observations=(len((run/'resource_wait.jsonl').read_text().splitlines()) if (run/'resource_wait.jsonl').exists() else 0),
        activities=activities, projection_setup_records=projection,
        training_samples=0, training_updates=0,
        limitations=['Process wall includes waits/audit and is not GPU kernel time.',
          'Failed attempts may contain partial GPU work; stored complete-call counts exclude that unknown work.',
          'Projection setup is a model-load cost; warm tables show lookup and retain observed resident memory.',
          'Full/R-res measured in the same process may retain unused R21 projections; required full-model memory is lower by this optional cache.',
          'Post-generation audit/serialization/scoring excluded from generation-ready latency but included in call/process wall.'])


def write_report(run, original, out, fixed_queries=None):
    run, original, out = Path(run), Path(original), Path(out)
    if out.exists():raise FileExistsError('Use a fresh report directory; never overwrite old reports')
    out.mkdir(parents=True)
    config = read_json(run/'manifest.json')
    if config is None:raise ValueError('R21 manifest has not been frozen')
    rows = load_rows(run/'results.sqlite')
    payload_issues = validate_payloads(rows,config)
    predicted = expected(config)
    coverage = {}
    for phase, keys in predicted.items():
        actual = {tuple(r[k] for k in ('phase','item','arm','cap','block')) for r in rows if r['phase']==phase}
        invalid = [list(tuple(r[k] for k in ('phase','item','arm','cap','block'))) for r in rows if r['phase']==phase and
                   (r.get('status')!='complete' or r.get('contaminated'))]
        coverage[phase] = dict(expected=len(keys), actual=len(actual), missing=[list(k) for k in sorted(keys-actual)],
                               unexpected=[list(k) for k in sorted(actual-keys)], invalid=invalid,
                               complete=keys==actual and not invalid)
    frozen, old_frozen = read_json(run/'freeze_r21.json',{}), read_json(original/'freeze_screen.json',{})
    model_matches = (bool(frozen.get('model_identity')) and frozen.get('model_identity')==old_frozen.get('model_identity')
                     and frozen.get('original_source_dependency_hashes')==old_frozen.get('files'))
    refs = load_rows(original/'results.sqlite', {i['item_id'] for i in config['screen']+config['bundles']}, True)
    quality, changes = {}, []
    for phase in ('screen','bundle'):
        quality[phase], raw = quality_summary(rows,phase,config,refs,model_matches);changes.extend(raw)
    timing = timing_summary(rows,config)
    gate = read_json(run/'pilot_gate.json',{})
    required_refs_complete = all(all(r['matched']==r['expected'] for r in q['references']
                                     if r['arm'] in ('full','rres')) for q in quality.values())
    complete = (all(x['complete'] for x in coverage.values()) and all(q['complete'] for q in quality.values())
                and timing['complete'] and gate.get('passed') is True and model_matches
                and required_refs_complete and not payload_issues)
    result = dict(schema=2, created_utc=datetime.now(timezone.utc).isoformat(),
        status='complete_exploratory_screen_not_confirmation' if complete else 'INCOMPLETE_no_complete_conclusion',
        all_planned_calls_complete=complete, confirmation_used=False,
        quality_primary=('Screen: geometry minus IID, all3 seeds averaged within parent, '
            'Doc/Text/Info only (4 parents each), equal three-domain macro; '
            'domain-stratified paired parent bootstrap. Side domains separately; '
            'all18 pooled explicitly supplemental. Long Doc bundles form a separate Doc-only analysis.'),
        multiple_comparisons='All controls/tasks/seeds reported; exploratory CIs unadjusted, no best-seed selection.',
        coverage=coverage, quality=quality, timing=timing, resources=resources(run,rows),
        payload_identity_issues=payload_issues,required_full_rres_reference_coverage=required_refs_complete,
        model_and_original_dependency_identity_match=model_matches,pilot_gate=gate,
        reference_source=str(original.resolve()),r21_source=str(run.resolve()),
        manifest_sha256=sha(run/'manifest.json'),reporter_sha256=sha(__file__),
        fixed_query_diagnostics_link=str(Path(fixed_queries).resolve()) if fixed_queries else None,
        fixed_query_interpretation='Separate fixed-QKV operator transfer evidence, never mixed with QA score.',
        warning='No novelty or competitive accuracy-cost claim follows from a positive exploratory mean.')
    (out/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    with (out/'paired_changes.jsonl').open('w') as f:
        for row in changes:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    with (out/'raw_predictions.jsonl').open('w') as f:
        for row in rows:
            if row['phase'] in ('screen','bundle'):f.write(json.dumps(row,ensure_ascii=False)+'\n')
    def number(value):return '—' if value is None else f'{value:.4f}'
    def interval(value):return '—' if value is None else f'[{value[0]:.4f}, {value[1]:.4f}]'
    lines=['# R21 exploratory report', '', '**'+result['status']+'**', '',
      'All three seeds are retained. Primary screen quality uses only Doc/Text/Info (four parents each), with equal domain weights and a paired parent bootstrap stratified by domain. AI2D, ChartQA and POPE are separate side-domain analyses. Long Doc bundles are a separate Doc-only workload; confirmation data were not used.', '',
      '| Phase | Completed / expected | Complete |','|---|---:|---|']
    for phase,c in coverage.items():lines.append(f'| {phase} | {c["actual"]}/{c["expected"]} | {c["complete"]} |')
    for phase,q in quality.items():
        population = 'main12, equal Doc/Text/Info macro' if phase=='screen' else 'Doc-only long bundles'
        lines += ['', f'## {phase}: {population}', '',
                  f'Fully paired inputs: {q["fully_paired_items"]}/{q["expected_items"]}. Only complete 12-arm input blocks enter these summaries.', '',
                  '| Variant | Seed | Score | Parent-bootstrap 95% CI | Parents |', '|---|---|---:|---|---:|']
        for r in q['rows']:lines.append(f'| {r["variant"]} | {r["seed"]} | {number(r["mean"])} | {interval(r["ci95"])} | {r["parents"]} |')
        lines += ['', '| Geometry minus | Seed | Score difference | 95% CI | Improved / degraded / tie inputs |', '|---|---|---:|---|---|']
        for r in q['contrasts']:lines.append(f'| {r["control"]} | {r["seed"]} | {number(r["mean"])} | {interval(r["ci95"])} | {r["improved"]}/{r["degraded"]}/{r["ties"]} |')
        lines += ['', '| Original quality reference | Matched | Score | Geometry − reference |', '|---|---:|---:|---:|']
        for r in q['references']:lines.append(f'| {r["arm"]} | {r["matched"]}/{r["expected"]} | {number(r["reference_quality"]["mean"])} | {number(r["geometry_minus_reference"]["mean"])} |')
        if phase=='screen':
            lines += ['', 'Reference matched counts above cover all18 input identities; their displayed scores and contrasts use the same main12 macro as candidate results. E13 mean_all_3 requires matched seeds11/23/37 on each input.', '',
                '### Side domains, each analyzed separately', '',
                'All-three-seed means are shown below. Every individual seed and its interval remains in report.json; side domains never enter the main macro or its bootstrap.', '',
                '| Side domain | Variant (all3 seeds) | Score | Parent 95% CI | Parents |', '|---|---|---:|---|---:|']
            for domain in SIDE:
                for r in q['rows']:
                    if r['seed']!='mean_all_3':continue
                    s=r['side_domains'][domain]
                    lines.append(f'| {domain} | {r["variant"]} | {number(s["mean"])} | {interval(s["ci95"])} | {s["parents"]} |')
            lines += ['', '| Side domain | Geometry minus (all3 seeds) | Difference | Parent 95% CI |', '|---|---|---:|---|']
            for domain in SIDE:
                for r in q['contrasts']:
                    if r['seed']!='mean_all_3':continue
                    s=r['side_domains'][domain]
                    lines.append(f'| {domain} | {r["control"]} | {number(s["mean"])} | {interval(s["ci95"])} |')
            lines += ['', '| Side domain | Original reference | Reference score | Geometry − reference |', '|---|---|---:|---:|']
            for domain in SIDE:
                for r in q['references']:
                    s=r['reference_quality']['side_domains'][domain]
                    d=r['geometry_minus_reference']['side_domains'][domain]
                    lines.append(f'| {domain} | {r["arm"]} | {number(s["mean"])} | {number(d["mean"])} |')
            lines += ['', '### Supplemental all18 pooled analysis (different estimand; never primary)', '',
                '| Geometry minus | All3-seed parent mean | Parent 95% CI | Parents |', '|---|---:|---|---:|']
            for r in q['contrasts']:
                if r['seed']!='mean_all_3':continue
                s=r['supplement_all18_parent_pooled']
                lines.append(f'| {r["control"]} | {number(s["mean"])} | {interval(s["ci95"])} | {s["parents"]} |')
    lines += ['', '## Fresh measured timing', '',
      'Each complete row has nine requests: three inputs × three blocks. Natural caps retain actual generation lengths; fixed caps1/16 control output work. These are R21-run timings; historical timings are not imported.', '',
      '| Workload | Arm | n | Mean ms | Preprocess | Vision | Prefill | Selector | Decode | Output tokens | Natural score |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in timing['rows']:
        s=r['stages'];lines.append(f'| {r["workload"]} | {r["arm"]} | {r["n"]} | {r["mean_ms"]:.2f} | '+
          ' | '.join(f'{s[k]["mean_ms"]:.2f}' for k in ('preprocess','vision','prefill','selector','decode'))+
          f' | {r["generated_tokens_mean"]:.1f} | {number(r["natural_quality_mean"])} |')
    resource=result['resources']
    lines += ['', 'Query embedding, projection lookup/setup, stage coverage, paired latency ratios, memory and unattributed request overhead are included in report.json. `iid_fast` is the deployment-cost reference; planner-matched IID is the mechanism control.', '',
      '## Resources and limits', '',
      f'Stored new calls: {resource["newly_executed_model_calls_stored"]}; new screen/bundle QA calls: {resource["completed_QA_calls"]}; failures: {resource["failure_count"]}; discarded contaminated attempts: {resource["contaminated_discarded_attempt_count"]}.', '',
      f'Model loading: {resource["model_load_seconds_sum"]:.2f}s; projection setup: {resource["projection_setup_ms_sum"]:.2f}ms; summed process wall: {resource["process_wall_seconds_sum"]:.2f}s. These clocks have different scopes and must not be added as GPU time. Training: zero samples/updates.', '',
      'Per-domain effects, all per-seed results and reference mismatches are in report.json; raw predictions and paired score improvements/degradations are in adjacent JSONL files. Repeated seeds do not increase the independent-parent count. Small pilot and unadjusted exploratory intervals cannot establish novelty or final accuracy–cost advantages.', '',
      f'Fixed-query diagnostics: {result["fixed_query_diagnostics_link"] or "not supplied"}; kept separate from QA.', '',
      ('Required queues are incomplete; this report refuses a complete conclusion.' if not complete else 'All listed queues are complete; interpretation remains exploratory, not confirmation.')]
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return dict(path=str(out/'report.md'),status=result['status'],coverage=coverage)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--original-run',required=True)
    p.add_argument('--output',required=True);p.add_argument('--fixed-queries')
    a=p.parse_args()
    print(json.dumps(write_report(a.run,a.original_run,a.output,a.fixed_queries),ensure_ascii=False))
