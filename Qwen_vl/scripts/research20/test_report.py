"""Statistical/reporting gates; no model or GPU is needed."""
import json

import pytest

from scripts.idea_sweep.storage import Store
from scripts.research20.report import (
    build_report, comparison_inputs, paired, pope_summary, quality_records, read_calls, seed_mean,
    timing_summary, write_report,
)


def item(name,parent=None,dataset='DocVQA_TRAIN',score=None,**kwargs):
    row=dict(item_id=name,item=name,parent_id=parent or name,dataset=dataset,
             token_ids=[2,3],text='two tokens',status='complete',**kwargs)
    if score is not None:row['score']=score
    return row


def manifest():
    d={name:dict(screen=[item(name+'a'),item(name+'b')],dev=[item(name+'dev')])
       for name in ('DocVQA_TRAIN','InfoVQA_TRAIN','TextVQA_TRAIN','AI2D_TEST','ChartQA_TEST','POPE')}
    for name,splits in d.items():
        for rows in splits.values():
            for row in rows:row['dataset']=name
    return dict(datasets=d,bundles=[item('bundle')],multiquestion=[[item('m1','page'),item('m2','page')]],
                confirmation_identity_only=[])


def test_parent_weighting_and_paired_repair_break_use_independent_pages():
    expected={n:item(n,p) for n,p in [('a1','a'),('a2','a'),('a3','a'),('b1','b')]}
    left={n:dict(r,score=1 if r['parent_id']=='a' else 0) for n,r in expected.items()}
    right={n:dict(r,score=0 if r['parent_id']=='a' else 1) for n,r in expected.items()}
    result=paired(left,right,expected,bootstrap=100,tag='cluster-test')
    assert result['quality']['main']['mean']==0
    assert result['quality']['main']['parents']==2
    assert result['improved_samples']==3 and result['degraded_samples']==1


def test_three_seed_mean_requires_every_seed_and_never_selects_the_best():
    values={
        'a':{'x':item('x',score=1),'y':item('y',score=1)},
        'b':{'x':item('x',score=.5),'y':item('y',score=0)},
        'c':{'x':item('x',score=0)},
    }
    mean=seed_mean(values,['a','b','c'])
    assert set(mean)=={'x'} and mean['x']['score']==.5
    assert len(mean['x']['seed_outputs'])==3 and mean['x']['token_ids'] is None


def test_incomplete_and_conflicting_scores_do_not_become_zeros_or_best_runs():
    expected={'screen':{'x':item('x'),'y':item('y')}}
    rows=[item('x',score=.5,phase='screen',arm='full',cap=128,block=0),
          item('x',score=1,phase='screen',arm='full',cap=256,block=0),
          item('y',phase='screen',arm='full',cap=128,block=0)]
    accepted,issues=quality_records(rows,expected)
    assert not accepted
    assert {p['reason'] for p in issues}=={'ambiguous_multiple_QA_outputs','not_complete_or_missing_finite_score'}


def test_formal_cost_refuses_cached_quality_and_contaminated_or_unfinished_calls():
    base=item('a',phase='timing',arm='full',cap=16,block=0,elapsed_ms=10,
              fixed_generation_length=True,fresh_request=True,stages_ms={'prefill':3,'decode':7})
    rows=[base,dict(base,item='b',contaminated=True),
          dict(base,item='c',quality_context_cache_used=True),dict(base,item='d',status='failed')]
    report=timing_summary(rows)
    assert report['valid_calls']==1 and len(report['excluded_calls'])==3
    assert report['by_arm_cap_dataset'][0]['median_ms']==10


def test_natural_output_cost_is_valid_and_separate_from_fixed_length():
    base=item('a',phase='timing',arm='full',cap=16,block=0,elapsed_ms=10,
              fixed_generation_length=True,fresh_request=True)
    result=timing_summary([base,dict(base,cap=128,fixed_generation_length=False,elapsed_ms=7)])
    assert result['valid_calls']==2
    assert {r['generation_mode'] for r in result['by_arm_cap_dataset']}=={'fixed','natural_EOS'}


def test_stochastic_sampling_controls_average_all_matched_seeds():
    rows={name:{'x':item('x',score=value)} for name,value in (
        ('i13_method',1),('i13_seed23',0),('i13_seed37',.5),
        ('i13_count',.5),('i13_count23',.5),('i13_count37',.5))}
    main=seed_mean(rows,['i13_method','i13_seed23','i13_seed37'])
    a,b,main_names,control_names=comparison_inputs(13,'i13_count',rows,main)
    assert a['x']['score']==b['x']['score']==.5
    assert len(main_names)==len(control_names)==3


def test_pope_f1_matches_official_category_explosion_not_row_accuracy():
    expected={'a':item('a',dataset='POPE',answers=['Yes'],category='random,popular,adversarial'),
              'b':item('b',dataset='POPE',answers=['Yes'],category='random')}
    rows={'a':dict(expected['a'],score=1,score_details={'parsed':'Yes'}),
          'b':dict(expected['b'],score=0,score_details={'parsed':None})}
    result=pope_summary(rows,expected)
    assert result['row_accuracy']==.5 and result['category_expanded_accuracy']==.75
    assert result['f1']==pytest.approx(6/7) and result['unknown']==1


def test_empty_or_pilot_only_report_preserves_twenty_missing_candidates(tmp_path):
    m=manifest();(tmp_path/'manifest.json').write_text(json.dumps(m))
    store=Store(tmp_path/'results.sqlite')
    row=m['datasets']['DocVQA_TRAIN']['dev'][0]
    store.put('pilot',row['item_id'],'i02_candidate',dict(row,score=1),cap=16)
    store.close()
    result,details=build_report(tmp_path,bootstrap=20)
    assert len(result['ideas'])==20 and result['counts']['quality_complete_ideas']==0
    assert result['arms']['screen']['i02_candidate']['quality']['main']['mean'] is None
    assert result['arms']['pilot']['i02_candidate']['completed']==1
    assert result['ideas'][19]['diagnostic_only'] is True
    assert result['ideas'][17]['phase_results']['bundle']['primary']['expected']==1
    assert not details
    first=write_report(tmp_path,bootstrap=10)
    second=write_report(tmp_path,bootstrap=10)
    assert first['snapshot_dir']!=second['snapshot_dir']
    assert len(list((tmp_path/'reports').glob('*/report.json')))==2
    assert len(read_calls(tmp_path/'results.sqlite'))==1


def test_bundle_completion_cannot_replace_missing_screen_for_round_completion(tmp_path):
    from scripts.research20.catalog import IDEAS
    m=manifest();(tmp_path/'manifest.json').write_text(json.dumps(m));store=Store(tmp_path/'results.sqlite')
    for name in IDEAS[17]['arms']:
        r=m['bundles'][0];store.put('bundle',r['item_id'],name,dict(r,score=1),cap=256)
    store.close()
    result,_=build_report(tmp_path,bootstrap=10)
    idea=result['ideas'][16]
    assert idea['phase_results']['bundle']['all_required_arms_complete']
    assert not idea['first_round_quality_complete']
