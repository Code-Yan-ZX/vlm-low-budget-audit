"""Resumable six-capture CPU diagnostic; never runs model generation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
import traceback

import torch

from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.research20 import representations as reps
from scripts.research20_followups import causal_support_operator as operator


def summarize(results):
    panels=[]
    for path in results:
        result=json.loads(Path(path).read_text())
        for layout in ('spatial','contiguous_end'):
            for phase in ('visual','prompt_text'):
                rows=[r for r in result['rows'] if r['layout']==layout and r['query_phase']==phase]
                if not rows:continue
                norm=sum(r['dense_output_squared_norm'] for r in rows)
                error={m:sum(r['mode_errors'][m]['post_Wo_squared_norm'] for r in rows) for m in operator.MODES}
                base=error['physical_count_whole']
                panels.append(dict(parent_id=rows[0]['parent_id'],layer=rows[0]['layer'],layout=layout,
                    query_phase=phase,queries=len(rows),dense_output_squared_norm_sum=norm,
                    post_Wo_squared_norm_sum=error,
                    normalized_squared_error={m:e/norm if norm else None for m,e in error.items()},
                    relative_error_change_vs_physical_count_whole={m:e/base-1 if base else None for m,e in error.items()},
                    dense_FP64_minus_native_BF16_squared_norm_sum=sum(r['dense_FP64_minus_native_BF16_squared_norm'] for r in rows),
                    source_queries_retained_by_layout=sum(r['query_is_layout_receiver'] for r in rows),
                    suffix_count_max_alias_error=max((r['count_variant_max_alias_error'] or 0) for r in rows)))
    return dict(state='complete_fixed_QKV_summary',captures=len(results),panels=panels,
        interpretation='Independent parents=3, layers within parent repeated; query counts are not independent images. No QA, deployment cost, confidence interval, or novelty claim. Native arithmetic discrepancy is not subtracted.')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--collector',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--cpu-gate',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    began=time.perf_counter();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    collector=args.collector.resolve();status=json.loads((collector/'status.json').read_text())
    if status['state']!='complete_native_identity' or status['completed']!=3 or status['captures']!=6:
        raise ValueError('All three identity-verified trajectories required')
    paths=[]
    for row in status['rows']:
        if not row['identity']['passed']:raise ValueError('Failed collector identity')
        for path,digest in {**row['artifact_sha256'],**row['weight_artifact_sha256']}.items():
            if sha256(path)!=digest:raise ValueError('Collector artifact changed: '+path)
        paths.extend(row['layer_files'])
    if len(paths)!=6 or len(set(paths))!=6:raise ValueError('Six unique captures required')
    source_paths=[Path(__file__).resolve(),Path(operator.__file__).resolve(),Path(reps.__file__).resolve(),
                  args.spec.resolve(),args.cpu_gate.resolve()]
    sources={str(p):sha256(p) for p in source_paths}
    gate=json.loads(args.cpu_gate.read_text())
    if not gate.get('passed') or any(gate['source_sha256'].get(str(Path(p).resolve()))!=sha256(p)
                                   for p in (operator.__file__,reps.__file__)):
        raise ValueError('Operator CPU gate does not match current source')
    frozen=dict(sources=sources,collector_status_sha256=sha256(collector/'status.json'),
        captures={p:sha256(p) for p in paths},budget=256,visual_queries=64,chunk=16,threads=2,
        cumulative_evaluation_budget_seconds=300,answers_used=False,confirmation_used=False,
        scope='Fixed native state; 3 existing screen parents, layers0/7, all five modes and two layouts')
    atomic_json(out/'freeze.json',frozen,frozen=True)
    for path,digest in sources.items():
        target=out/'sources'/digest/Path(path).name;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():shutil.copy2(path,target)
        if sha256(target)!=digest:raise ValueError('Source snapshot identity')
    prior=0.
    for activity in (out/'activities').glob('*'):
        resource=activity/'resource.json'
        if not resource.exists():raise RuntimeError('Interrupted activity has unknown cost; audit before resuming')
        prior+=json.loads(resource.read_text())['evaluation_wall_seconds']
    activity=out/'activities'/str(time.time_ns());activity.mkdir(parents=True,exist_ok=False)
    atomic_json(activity/'start.json',dict(state='running',prior_evaluation_seconds=prior))
    elapsed=0.;results=[];completed=False;active=None;new=0;attempted=0;active_capture=None
    try:
        for capture in paths:
            row=torch.load(capture,map_location='cpu',weights_only=False)
            target=out/f"{row['item_id']}_L{row['layer']}.json";del row
            if target.exists():
                old=json.loads(target.read_text())
                if old['capture_sha256']!=frozen['captures'][capture] or old['operator_source_sha256']!={str(Path(p).resolve()):sources[str(Path(p).resolve())] for p in (operator.__file__,reps.__file__)}:
                    raise ValueError('Prior result source or capture changed')
            else:
                if prior+elapsed>=300:break
                active_capture=capture;attempted+=1;active=time.perf_counter()
                atomic_json(activity/'current_capture.json',dict(capture=capture,target=str(target),attempted=attempted))
                operator.evaluate_capture(capture,target,visual_queries=64,budget=256,chunk=16)
                elapsed+=time.perf_counter()-active;active=None;active_capture=None;new+=1
            results.append(str(target))
            atomic_json(out/'status.json',dict(state='running',completed=len(results),planned=6,
                results=results,cumulative_evaluation_wall_seconds=prior+elapsed))
        for path,digest in sources.items():
            if sha256(path)!=digest:raise ValueError('Source changed during evaluation')
        if len(results)==6 and prior+elapsed<=300:
            atomic_json(out/'summary.json',summarize(results));completed=True
        atomic_json(out/'status.json',dict(state='complete_fixed_QKV_diagnostic' if completed else 'budget_exhausted_partial_requires_review',
            completed=len(results),planned=6,results=results,cumulative_evaluation_wall_seconds=prior+elapsed))
    except Exception:
        failure=dict(state='failed_requires_review',completed=len(results),active_capture=active_capture,traceback=traceback.format_exc())
        atomic_json(activity/'failure.json',failure);atomic_json(out/'status.json',failure);raise
    finally:
        if active is not None:elapsed+=time.perf_counter()-active
        atomic_json(activity/'resource.json',dict(process_inclusive_wall_seconds=time.perf_counter()-began,
            evaluation_wall_seconds=elapsed,new_capture_evaluations=new,attempted_capture_evaluations=attempted,
            cumulative_evaluation_wall_seconds=prior+elapsed,
            completed=completed,gpu_calls=0,threads=2,accounting='Evaluation includes capture/weight load and arithmetic; inclusive process also includes provenance checks, snapshots, indexing and summary. Clocks overlap.'))


if __name__=='__main__':main()
