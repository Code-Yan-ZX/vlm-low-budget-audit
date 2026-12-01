"""Append-stage reporting and blinded review preparation, CPU only.

Never imports the inference model. Raw official eval_score is a literal proxy;
its normal GPT-4o answer-extraction stage is deliberately not called.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

ARMS = ('full_bf16_prefix','full_quanto4_prefix','rres_prefix','feature_spatial_mean_prefix')
REQUIRED_FUNCTIONS = {'levenshtein_distance','anls_compute','is_float_equal','get_clean_string','is_exact_match','isfloat','eval_score'}
BLIND_SALT = 'prefix_lifecycle_20261116_supplement_review_v1'
OFFICIAL_METRIC_SHA256 = 'cafa268358b08521cfc9a805c67d86732d943677e4408c5751f336123d09631f'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def average(values): return mean(values) if values else None


def load_metric(path):
    """Load only named pure function definitions; restrict source eval to literals."""
    if sha(path)!=OFFICIAL_METRIC_SHA256:raise ValueError('Pinned official metric source SHA changed')
    tree=ast.parse(Path(path).read_text(),filename=str(path))
    nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in REQUIRED_FUNCTIONS]
    if {x.name for x in nodes}!=REQUIRED_FUNCTIONS:raise ValueError('Official metric function set changed')
    for node in nodes:
        if node.decorator_list:raise ValueError('Unexpected official metric decorator')
    allowed={name:getattr(__builtins__ if not isinstance(__builtins__,dict) else __import__('builtins'),name)
             for name in ('len','str','range','min','max','float','int','bool','isinstance','list','sorted','zip','round','enumerate','Exception','ValueError')}
    namespace={'__builtins__':allowed,'re':re,'isclose':math.isclose,'eval':ast.literal_eval,'print':lambda *args,**kwargs:None}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace['eval_score'],{'path':str(Path(path).resolve()),'sha256':sha(path),'functions':sorted(REQUIRED_FUNCTIONS),'loading':'AST selected function definitions only; no module imports/side effects','safety_change':'eval bound to ast.literal_eval; official literal inputs preserve behavior; executable expressions rejected','official_answer_extraction_executed':False}


def read_events(path):
    rows=[];errors=[]
    if not Path(path).exists():return rows,errors
    for i,line in enumerate(Path(path).read_text().splitlines(),1):
        if not line.strip():continue
        try:
            x=json.loads(line)
            if not isinstance(x,dict):raise ValueError('event is not an object')
            rows.append(dict(x,_line=i))
        except Exception as exc:errors.append({'line':i,'error':repr(exc)})
    return rows,errors


def index_events(rows, phase, fields):
    grouped={}
    for row in rows:
        if row.get('phase')==phase:
            key=tuple(row.get(k) for k in fields);grouped.setdefault(key,[]).append(row)
    single={k:v[0] for k,v in grouped.items() if len(v)==1}
    duplicate=[{'key':list(k),'lines':[x['_line'] for x in v]} for k,v in grouped.items() if len(v)>1]
    return single,duplicate


def score_row(row,gold,metric):
    result={'document_id':row.get('document_id'),'question_id':row.get('question_id'),'arm':row.get('arm'),'event_line':row.get('_line'),'prediction':row.get('text',''),'reference':gold['answer'],'answer_format':gold['answer_format'],'generated_length':row.get('generated_length',len(row.get('token_ids',[]))),'hit_generation_cap':row.get('truncated'),'empty_prediction':not str(row.get('text','')).strip(),'metric':'official_eval_score_on_raw_output_LITERAL_PROXY_WITHOUT_GPT_EXTRACTION','score':None,'score_error':None}
    try:result['score']=float(metric(gold['answer'],str(row.get('text','')),gold['answer_format']))
    except Exception as exc:result['score_error']=repr(exc)
    return result


def peak_memory(records):
    keys=('allocated','reserved','peak_allocated','peak_reserved')
    result={}
    for key in keys:
        values=[x['memory'][key] for x in records if isinstance(x.get('memory'),dict) and isinstance(x['memory'].get(key),(int,float))]
        result[key]=max(values) if values else None
    # Feature construction may be reset before the identity gate; retain its own peak.
    for key in keys:
        values=[x['feature_build_memory'][key] for x in records if isinstance(x.get('feature_build_memory'),dict) and isinstance(x['feature_build_memory'].get(key),(int,float))]
        result['feature_build_'+key]=max(values) if values else None
    return result



def frozen_prior_targets(run, manifest):
    """Use the attempt's SHA-frozen target contract, never infer a doc subset."""
    path=Path(run)/'prior_identity_targets.json';freeze_path=Path(run)/'freeze.json'
    freeze=json.loads(freeze_path.read_text())
    entries=[r for r in freeze['files'] if Path(r['source']).resolve()==path.resolve()]
    if len(entries)!=1:raise ValueError('Prior identity target contract not uniquely frozen')
    entry=entries[0];snapshot=Path(entry['snapshot'])
    if sha(path)!=entry['sha256'] or sha(snapshot)!=entry['sha256']:raise ValueError('Prior identity target contract SHA changed')
    targets=json.loads(snapshot.read_text())
    if targets['prior_manifest_sha256']!=manifest['parent_manifest_sha256']:raise ValueError('Prior identity target parent mismatch')
    source=Path(targets['source_events_path'])
    if sha(source)!=targets['source_events_sha256']:raise ValueError('Prior frozen source events SHA changed')
    keys=[(r['document_id'],r['question_id']) for r in targets['targets']]
    if len(keys)!=4 or len(set(keys))!=4:raise ValueError('Prior target contract must contain four distinct old questions')
    expected_tokens={(r['document_id'],r['question_id']):r['token_ids'] for r in targets['targets']}
    original,errors=read_events(source)
    if errors:raise ValueError('Prior source events have parse errors')
    selected={}
    for r in original:
        key=(r.get('document_id'),r.get('question_id'))
        if r.get('phase')=='natural_answer' and r.get('arm')=='full_bf16_prefix' and key in expected_tokens:
            if key in selected:raise ValueError('Duplicate original prior identity answer')
            selected[key]=r['token_ids']
    if selected!=expected_tokens:raise ValueError('Frozen target tokens differ from frozen prior full-prefix outputs')
    evidence={'contract_source':'attempt prior_identity_targets.json, frozen before inference','path':str(path),'sha256':entry['sha256'],'snapshot':str(snapshot),'freeze_sha256':sha(freeze_path),'prior_source_events_path':str(source),'prior_source_events_sha256':targets['source_events_sha256'],'target_keys':[list(k) for k in keys]}
    return set(keys),expected_tokens,evidence

def build_report(run, data, output):
    run,data,output=Path(run).resolve(),Path(data).resolve(),Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data/'manifest.json').read_text());golddata=json.loads((data/'gold.json').read_text());gold={x['question_id']:x for x in golddata['questions']}
    parent_path=Path(manifest['parent_manifest_path'])
    if sha(parent_path)!=manifest['parent_manifest_sha256']:raise ValueError('Parent manifest SHA changed')
    parent=json.loads(parent_path.read_text())
    old_qids={q['question_id'] for d in parent['documents'] for q in d['questions']}
    new_qids={q['question_id'] for d in manifest['documents'] for q in d['questions']}
    if old_qids & new_qids or old_qids!=set(manifest['excluded_question_ids']):raise ValueError('Append reuses or misidentifies old questions')
    metric_path=data/'source/official_eval_eval_score.py'
    if not metric_path.exists():metric_path=parent_path.parent/'source/official_eval_eval_score.py'
    metric,metric_source=load_metric(metric_path)
    events,parse_errors=read_events(run/'events.jsonl')
    if any(k in q for d in manifest['documents'] for q in d['questions'] for k in ('answer','answers','gold','reference_answer')):raise ValueError('Gold in public inference manifest')
    docs=manifest['documents'];expected={(d['document_id'],q['question_id'],a) for d in docs for q in d['questions'] for a in ARMS};expected_build={(d['document_id'],a) for d in docs for a in ARMS}
    natural,dup_n=index_events(events,'natural_answer',('document_id','question_id','arm'));fixed,dup_f=index_events(events,'fixed_timing',('document_id','question_id','arm'));builds,dup_b=index_events(events,'arm_build',('document_id','arm'))
    neg,dup_neg=index_events(events,'text_only_negative_control',('document_id','question_id'))
    unexpected={'natural':[list(k) for k in sorted(set(natural)-expected)],'fixed':[list(k) for k in sorted(set(fixed)-expected)],'build':[list(k) for k in sorted(set(builds)-expected_build)]}
    valid_n={k:r for k,r in natural.items() if k in expected};valid_f={k:r for k,r in fixed.items() if k in expected};valid_b={k:r for k,r in builds.items() if k in expected_build}
    scored=[score_row(row,gold[key[1]],metric) for key,row in sorted(valid_n.items())]
    negative_scored=[score_row(row,gold[key[1]],metric) for key,row in sorted(neg.items()) if key[1] in gold]
    integrity=[]
    for kind,records in [('natural',valid_n),('fixed',valid_f)]:
        for key,row in records.items():
            if row.get('generated_length')!=len(row.get('token_ids',[])):integrity.append({'kind':kind,'key':list(key),'error':'generated_length/token_ids mismatch'})
            if kind=='fixed' and (row.get('generated_length')!=16 or row.get('cap')!=16):integrity.append({'kind':kind,'key':list(key),'error':'fixed output is not exactly 16 tokens'})
            for field in ['query_ttft_ms','query_total_ms']:
                if not isinstance(row.get(field),(float,int)) or row[field]<0:integrity.append({'kind':kind,'key':list(key),'error':'invalid '+field})
            if not row.get('no_gold_access'):integrity.append({'kind':kind,'key':list(key),'error':'missing no_gold_access attestation'})
    duplicates={'natural':dup_n,'fixed':dup_f,'build':dup_b,'text_only':dup_neg}
    complete_event=[r for r in events if r.get('phase')=='complete']; stopped=[r for r in events if r.get('phase')=='stopped']
    primary_complete=(set(valid_n)==expected and not dup_n);timing_complete=(set(valid_f)==expected and set(valid_b)==expected_build and not dup_f and not dup_b)
    expected_short={(d['document_id'],q['question_id']) for d in docs for q in d['questions'][:2]}
    expected_prior,expected_prior_tokens,prior_contract=frozen_prior_targets(run,manifest)
    if not expected_prior <= {(d['document_id'],q['question_id']) for d in parent['documents'] for q in d['questions']}:raise ValueError('Prior target outside registered parent questions')
    identity,dup_i=index_events(events,'identity_gate',('document_id','question_id'))
    prior_identity,dup_pi=index_events(events,'prior_stock_identity',('document_id','question_id'))
    prior_raw,dup_pr=index_events(events,'prior_stock_raw_answer',('document_id','question_id'))
    expected_negative={(d['document_id'],q['question_id']) for d in docs for q in d['questions']}
    short_complete=set(identity)==expected_short and not dup_i and all(r.get('tokens_equal') is True and isinstance(r.get('max_abs_logit_difference'),(int,float)) and math.isfinite(r['max_abs_logit_difference']) and r['max_abs_logit_difference']<=r.get('max_abs_logit_threshold',0.5) for r in identity.values())
    prior_complete=set(prior_identity)==expected_prior and set(prior_raw)==expected_prior and not dup_pi and not dup_pr and all(r.get('tokens_equal') is True and r.get('no_new_QA') is True for r in prior_identity.values()) and all(prior_raw[k].get('token_ids')==expected_prior_tokens[k] and prior_raw[k].get('no_new_QA') is True for k in expected_prior)
    cuda_gates=[r for r in events if r.get('phase')=='cuda_quanto_tensor_gate']
    cuda_complete=len(cuda_gates)==1 and cuda_gates[0].get('no_QA') is True and cuda_gates[0].get('pass_gate') is True
    identity_complete=short_complete and prior_complete and cuda_complete
    gate_calls_expected=len(expected_negative)+2*len(expected_short)+len(expected_prior)
    completion_counts_ok=len(complete_event)==1 and complete_event[0].get('counts')=={'natural':len(expected),'fixed':len(expected),'gate':gate_calls_expected}
    scoring_complete=len(scored)==len(expected) and all(r['score_error'] is None for r in scored)
    all_complete=scoring_complete and identity_complete and completion_counts_ok and primary_complete and timing_complete and set(neg)==expected_negative and len(complete_event)==1 and not stopped and not parse_errors and not integrity and not any(duplicates.values()) and not any(unexpected.values())
    status='missing' if not events else ('complete' if all_complete else 'partial')
    costs=[]
    for doc in docs:
        for arm in ARMS:
            b=valid_b.get((doc['document_id'],arm));questions=[q['question_id'] for q in doc['questions']]
            nn=[valid_n.get((doc['document_id'],q,arm)) for q in questions];ff=[valid_f.get((doc['document_id'],q,arm)) for q in questions]
            cold=None if b is None else b.get('build_features_ms',0)+b.get('prefix_build_ms',0)
            session={}
            for name,rows in [('natural',nn),('fixed16',ff)]:
                observed=[r for r in rows if r is not None];complete=len(observed)==len(questions)
                session[name]={'questions_expected':len(questions),'questions_observed':len(observed),'complete':complete,'observed_query_total_ms':sum(r['query_total_ms'] for r in observed),'observed_identity_audit_ms':sum(r.get('identity_audit_ms',0) for r in observed),'observed_query_wall_including_audit_ms':sum(r.get('query_wall_including_audit_ms',r['query_total_ms']+r.get('identity_audit_ms',0)) for r in observed),'session_total_wall_including_audit_ms':cold+sum(r.get('query_wall_including_audit_ms',r['query_total_ms']+r.get('identity_audit_ms',0)) for r in observed) if complete and cold is not None else None,'session_total_ms':cold+sum(r['query_total_ms'] for r in observed) if complete and cold is not None else None,'per_question':[{'question_id':r['question_id'],'query_ttft_ms':r['query_ttft_ms'],'query_total_ms':r['query_total_ms'],'generated_length':r['generated_length'],'identity_audit_ms':r.get('identity_audit_ms'),'query_wall_including_audit_ms':r.get('query_wall_including_audit_ms'),'branch_copy_ms':r.get('branch_copy_ms'),'query_prefill_ms':r.get('query_prefill_ms'),'cache_bytes':r.get('cache_bytes'),'query_prefill_length':r.get('query_prefill_length'),'memory':r.get('memory')} for r in observed]}
            records=([b] if b else [])+[r for r in nn+ff if r]
            costs.append({'document_id':doc['document_id'],'arm':arm,'cold_build_ms':cold,'build_breakdown':{k:b.get(k) for k in ('preprocess_ms','encoder_ms','selector_and_packet_ms','build_features_ms','prefix_build_ms')} if b else None,'cold_first_question_ttft_ms':cold+nn[0]['query_ttft_ms'] if cold is not None and nn[0] is not None else None,'persistent_prefix_bank_bytes':b.get('prefix_bank_bytes') if b else None,'persistent_feature_bank_bytes':b.get('persistent_feature_bank_bytes') if b else None,'temporary_full_feature_bank_bytes':b.get('feature_bank_bytes') if b else None,'memory_observed_max':peak_memory(records),'sessions':session,'limitations':['physical shared-storage overlap between active branch and persistent bank must not be summed blindly','packed cache bytes include tensor storage only; Python object/allocator overhead is outside tensor accounting','CPU or GPU peak from events is not a multi-session concurrency benchmark']})
    quality=[]
    for arm in ARMS:
        rows=[r for r in scored if r['arm']==arm];scores=[r['score'] for r in rows if r['score'] is not None]
        quality.append({'arm':arm,'expected':len(expected)//len(ARMS),'observed':len(rows),'raw_literal_proxy_mean_observed':average(scores),'raw_literal_proxy_mean_complete_panel':average(scores) if len(scores)==len(expected)//len(ARMS) else None,'metric_errors':sum(r['score_error'] is not None for r in rows),'hit_generation_cap':sum(bool(r['hit_generation_cap']) for r in rows),'empty_outputs':sum(r['empty_prediction'] for r in rows),'document_all_questions_raw_proxy_1':[{ 'document_id':d['document_id'],'complete':len(rr)==len(d['questions']),'all_proxy_scores_1':all(r['score']==1 for r in rr) if len(rr)==len(d['questions']) else None} for d in docs for rr in [[r for r in rows if r['document_id']==d['document_id']]]]})
    report={'analysis_status':status,'primary_natural_complete':primary_complete,'timing_complete':timing_complete,'identity_complete':identity_complete,'identity_gate_details':{'short_complete':short_complete,'prior_stock_complete':prior_complete,'prior_target_contract':prior_contract,'cuda_tensor_complete':cuda_complete,'short_expected_keys':[list(k) for k in sorted(expected_short)],'short_missing_keys':[list(k) for k in sorted(expected_short-set(identity))],'prior_expected_keys':[list(k) for k in sorted(expected_prior)],'prior_missing_keys':[list(k) for k in sorted(expected_prior-set(prior_identity))],'short_duplicates':dup_i,'prior_duplicates':dup_pi,'prior_raw_duplicates':dup_pr,'cuda_events':cuda_gates},'completion_counts_match':completion_counts_ok,'raw_proxy_scoring_complete':scoring_complete,'run_path':str(run),'inputs':{'manifest_sha256':sha(data/'manifest.json'),'manifest_path':str(data/'manifest.json'),'parent_manifest_path':str(parent_path),'gold_sha256':sha(data/'gold.json'),'events_sha256':sha(run/'events.jsonl') if (run/'events.jsonl').exists() else None,'metric_source':metric_source,'analysis_source_sha256':sha(Path(__file__)),'review_rubric_sha256':sha(Path(__file__).with_name('review_rubric.json'))},'expected':{'natural_answers':len(expected),'fixed16_outputs':len(expected),'arm_builds':len(expected_build),'text_only_diagnostics':sum(len(d['questions']) for d in docs),'identity_gate_generation_calls':2*len(expected_short),'prior_stock_identity_generation_calls':len(expected_prior),'total_gate_generation_calls':gate_calls_expected,'cuda_tensor_gate_QA_calls':0},'observed':{'event_rows':len(events),'natural_rows':sum(r.get('phase')=='natural_answer' for r in events),'natural_unique_unambiguous':len(valid_n),'fixed16_rows':sum(r.get('phase')=='fixed_timing' for r in events),'fixed16_unique_unambiguous':len(valid_f),'arm_builds_unambiguous':len(valid_b),'text_only_diagnostics':len(neg),'identity_gate_events':len(identity),'prior_stock_identity_events':len(prior_identity),'prior_stock_raw_answer_events':len(prior_raw),'cuda_tensor_gate_events':len(cuda_gates),'complete_events':len(complete_event),'stopped_events':len(stopped)},'missing':{'natural':[list(k) for k in sorted(expected-set(valid_n))],'fixed16':[list(k) for k in sorted(expected-set(valid_f))],'arm_builds':[list(k) for k in sorted(expected_build-set(valid_b))]},'duplicates':duplicates,'unexpected':unexpected,'event_parse_errors':parse_errors,'integrity_errors':integrity,'stop_events':stopped,'completion_events':complete_event,'quality_metric_warning':'Raw official eval_score is a literal-output proxy WITHOUT GPT answer extraction; it is not the official benchmark pipeline or a semantic human judgment. No significance/CI/generalization claim from this three-document panel.','quality_by_arm':quality,'scored_natural_outputs':scored,'text_only_diagnostic_raw_proxy':negative_scored,'costs':costs,'loaded_environment_events':[r for r in events if r.get('phase')=='loaded'],'timing_boundary_warning':'query_ttft_ms in the runner ends when query-prefill logits are ready; token argmax/host delivery is outside that interval. It is a first-token-logits readiness proxy, not a network/client TTFT. Session_total_ms excludes the separately reported identity audit; session_total_wall_including_audit_ms includes it. Both exclude model load, retain cold feature+prefix construction once, and sum exactly the registered five or six new future requests; no extrapolated concurrency.','stage':'supplement_v1','analysis_revision':'v2 frozen prior-target contract repair','quality_scope':'17 new questions only; no old-stock control included in new QA quality','parent_manifest_sha256':manifest['parent_manifest_sha256'],'old_new_question_ids_disjoint':True,'blinded_reference_review_completed':False,'review_status':'unreviewed; future review must explicitly state human versus independent AI and never substitute for official extraction','no_model_or_external_judge_calls':True}
    write(output/'analysis_report.json',report)
    # Independent randomized view order and anonymous prediction IDs; mapping is a separate file.
    ranked=sorted(scored,key=lambda r:hashlib.sha256((BLIND_SALT+'\0'+r['document_id']+'\0'+r['question_id']+'\0'+r['arm']).encode()).hexdigest())
    review=[];mapping=[]
    for i,r in enumerate(ranked,1):
        pid=f'S{i:03d}';g=gold[r['question_id']]
        review.append({'prediction_id':pid,'question':g['question'],'reference':g['answer'],'answer_format':g['answer_format'],'prediction':r['prediction'],'judgment':'','ambiguity':'','review_notes':''})
        mapping.append({'prediction_id':pid,'document_id':r['document_id'],'question_id':r['question_id'],'arm':r['arm'],'event_line':r['event_line']})
    existing_review=output/'blinded_review.csv'
    if existing_review.exists():
        with existing_review.open(newline='') as stream:
            prior=list(csv.DictReader(stream))
        if any(r.get('judgment') or r.get('ambiguity') or r.get('review_notes') for r in prior):
            report['blinded_review_preserved_existing_manual_judgments']=True
            write(output/'analysis_report.json',report)
            return report
    fields=['prediction_id','question','reference','answer_format','prediction','judgment','ambiguity','review_notes']
    with (output/'blinded_review.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(review)
    write(output/'blinded_review.json',{'status':'unreviewed','expected_rows':len(expected),'observed_rows':len(review),'complete_panel':primary_complete,'rubric_path':str(Path(__file__).with_name('review_rubric.json').resolve()),'rows':review})
    write(output/'blinded_mapping_private.json',{'keep_separate_from_reviewer':True,'salt':BLIND_SALT,'rows':mapping})
    return report



def merge_quality(prior_report_path, supplement, output_dir):
    prior_path=Path(prior_report_path).resolve();prior=json.loads(prior_path.read_text())
    if prior['inputs']['manifest_sha256']!=supplement['parent_manifest_sha256']:raise ValueError('Prior analysis is not for the parent manifest')
    parent=json.loads(Path(supplement['inputs']['parent_manifest_path']).read_text());newmanifest=json.loads(Path(supplement['inputs']['manifest_path']).read_text())
    expected_doc_counts={d['document_id']:len(d['questions']) for d in parent['documents']}
    for d in newmanifest['documents']:expected_doc_counts[d['document_id']]+=len(d['questions'])
    old=prior['scored_natural_outputs'];new=supplement['scored_natural_outputs']
    old_q={r['question_id'] for r in old};new_q={r['question_id'] for r in new}
    if old_q&new_q:raise ValueError('Merged quality repeats an old question')
    oldkeys={(r['document_id'],r['question_id'],r['arm']) for r in old};newkeys={(r['document_id'],r['question_id'],r['arm']) for r in new}
    if len(oldkeys)!=len(old) or len(newkeys)!=len(new):raise ValueError('Duplicate quality key within a stage')
    rows=[dict(r,source_stage='initial_six') for r in old]+[dict(r,source_stage='supplement_seventeen') for r in new]
    arms=[]
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm];scores=[r['score'] for r in rr if r['score'] is not None]
        docs=[]
        for did in sorted({r['document_id'] for r in rr}):
            dd=[r for r in rr if r['document_id']==did];expected_doc=expected_doc_counts[did]
            docs.append({'document_id':did,'expected_questions':expected_doc,'observed_questions':len(dd),'all_proxy_scores_1':all(r['score']==1 for r in dd) if len(dd)==expected_doc else None})
        arms.append({'arm':arm,'expected_questions':23,'observed_questions':len(rr),'raw_literal_proxy_mean_complete_23':average(scores) if len(scores)==23 else None,'raw_literal_proxy_mean_observed':average(scores),'hit_cap':sum(bool(r['hit_generation_cap']) for r in rr),'metric_errors':sum(r['score_error'] is not None for r in rr),'documents':docs})
    complete=prior['analysis_status']=='complete' and supplement['analysis_status']=='complete' and len(old_q)==6 and len(new_q)==17 and len(rows)==92
    result={'analysis_status':'complete' if complete else 'partial','quality_only_merge':True,'expected_questions':{'initial':6,'supplement':17,'total':23},'expected_outputs':92,'observed_outputs':len(rows),'old_new_question_ids_disjoint':True,'prior_report_sha256':sha(prior_path),'quality_by_arm':arms,'scored_natural_outputs':rows,'costs_by_attempt_separate':[{'source_stage':'initial_six','run_path':prior['run_path'],'costs':prior['costs']},{'source_stage':'supplement_seventeen','run_path':supplement['run_path'],'costs':supplement['costs']}],'timing_contract':'No pooled TTFT/session-cost estimate: each attempt independently built each document/arm prefix once. Both construction records remain separate. Prior-stock identity and fixed16 controls never add quality rows.','limitations':['raw literal proxy without official GPT extraction','same-document exploratory expansion, not independent confirmation','no aggregate semantic correctness without separately attributed review','no significance or population claims']}
    write(Path(output_dir)/'merged_quality_23.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--prior-report');p.add_argument('--check-plan',action='store_true');a=p.parse_args()
    if a.check_plan:
        m=json.loads((Path(a.data_dir)/'manifest.json').read_text());n=sum(len(d['questions']) for d in m['documents']);print(json.dumps({'stage':m['stage'],'questions_per_document':[len(d['questions']) for d in m['documents']],'new_questions':n,'natural':n*len(ARMS),'fixed':n*len(ARMS),'prior_stock_generation_calls':4,'new_short_identity_generation_calls':sum(min(2,len(d['questions'])) for d in m['documents'])*2,'text_only':n,'gate':4+n+sum(min(2,len(d['questions'])) for d in m['documents'])*2,'no_GPU':True},indent=2));return
    report=build_report(a.run_dir,a.data_dir,a.output_dir)
    if a.prior_report:merge_quality(a.prior_report,report,a.output_dir)
    print(json.dumps({'analysis_status':report['analysis_status'],'observed':report['observed'],'output':str(Path(a.output_dir).resolve())},indent=2))
if __name__=='__main__':main()
