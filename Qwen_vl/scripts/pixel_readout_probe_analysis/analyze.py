"""Analyze frozen old/new TextVQA predictions; never imports a model or calls GPU."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
from pathlib import Path
import statistics

from Qwen_vl.scripts.student_transfer import metrics

ARMS=('full','rres512','lr512_up1024','rres512_generic','rres512_neutral')
STRATA=('full1_rres0','rres1_full0','both1','both0')
EPS=1e-12


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def avg(x):return statistics.mean(x) if x else None
def med(x):return statistics.median(x) if x else None


def index(rows,phase,fields):
    grouped=collections.defaultdict(list)
    for r in rows:
        if r.get('phase')==phase:grouped[tuple(r.get(k) for k in fields)].append(r)
    duplicates=[{'key':list(k),'lines':[r['_line'] for r in v]} for k,v in grouped.items() if len(v)>1]
    return {k:v[0] for k,v in grouped.items() if len(v)==1},duplicates


def paired(rows,left,right):
    out=[]
    for r in rows:
        a,b=r['arms'].get(left),r['arms'].get(right)
        if a is not None and b is not None:
            delta=a['score']-b['score'];out.append({'item_id':r['item_id'],'left':a['score'],'right':b['score'],'delta':delta,'left_text':a['text'],'right_text':b['text']})
    return {'left_arm':left,'right_arm':right,'paired_questions':len(out),'mean_score_delta':avg([r['delta'] for r in out]),'positive':sum(r['delta']>EPS for r in out),'negative':sum(r['delta']<-EPS for r in out),'tie':sum(abs(r['delta'])<=EPS for r in out),'zero_to_one':sum(r['right']<=EPS and r['left']>=1-EPS for r in out),'one_to_zero':sum(r['right']>=1-EPS and r['left']<=EPS for r in out),'rows':out}


def freeze_audit(run,data):
    errors=[];entries=[];fpath=run/'freeze.json'
    if not fpath.exists():return {'complete':False,'errors':['freeze.json missing'],'entries':[]}
    f=json.loads(fpath.read_text())
    if f.get('manifest_sha256')!=sha(data/'manifest.json'):errors.append('frozen manifest SHA mismatch')
    if f.get('old_targets_sha256')!=sha(data/'old_targets.json'):errors.append('frozen old targets SHA mismatch')
    for r in f['files']:
        source,snapshot=Path(r['source']),Path(r['snapshot']);ok=source.exists() and snapshot.exists() and sha(source)==r['sha256'] and sha(snapshot)==r['sha256'];entries.append({'source':str(source),'snapshot':str(snapshot),'sha256':r['sha256'],'both_match':ok})
        if not ok:errors.append('source/snapshot mismatch: '+str(source))
    return {'complete':not errors,'freeze_sha256':sha(fpath),'errors':errors,'entries':entries}


def analyze(run_dir,data_dir,output_dir):
    run,data,out=Path(run_dir).resolve(),Path(data_dir).resolve(),Path(output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((data/'manifest.json').read_text());selection=json.loads((data/'selection.json').read_text());gold={r['item_id']:r['answers'] for r in json.loads((data/'gold.json').read_text())['items']};targets={r['item_id']:r for r in json.loads((data/'old_targets.json').read_text())['items']};items={r['item_id']:r for r in manifest['items']};stratum={r['item_id']:r['stratum'] for r in selection['selected']}
    if len(items)!=32 or len({r['source_pixel_sha256'] for r in items.values()})!=32:raise ValueError('Need exactly32 distinct source-pixel parents')
    if set(items)!=set(targets) or set(items)!=set(gold) or set(items)!=set(stratum):raise ValueError('Public, private, gold and old-target identities differ')
    if any(len(x)!=10 for x in gold.values()):raise ValueError('TextVQA needs original ten annotation votes')
    if any(v!=8 for v in collections.Counter(stratum.values()).values()) or set(stratum.values())!=set(STRATA):raise ValueError('Exactly8 in each fixed stratum required')
    errors=[]
    for item in items.values():
        if sha(item['image_path'])!=item['image_sha256']:errors.append('source image SHA mismatch '+item['item_id'])
    events=[];parse_errors=[];ep=run/'events.jsonl'
    if ep.exists():
        for lineno,line in enumerate(ep.read_text().splitlines(),1):
            if not line.strip():continue
            try:events.append(dict(json.loads(line),_line=lineno))
            except Exception as exc:parse_errors.append({'line':lineno,'error':repr(exc)})
    natural,dup_n=index(events,'natural_answer',('item_id','arm'));fixed,dup_f=index(events,'fixed_timing',('item_id','arm','rep'));gates,dup_g=index(events,'identity_gate',('item_id','arm'))
    expected_n={(iid,a) for iid in items for a in ARMS[2:]};expected_f={(iid,a,rep) for iid in manifest['timing_item_ids'] for a in ARMS for rep in range(3)};expected_g={(r['item_id'],a) for r in manifest['items'][:2] for a in ARMS[:2]}
    valid_n={k:r for k,r in natural.items() if k in expected_n};valid_f={k:r for k,r in fixed.items() if k in expected_f}
    unexpected={'natural':[list(k) for k in sorted(set(natural)-expected_n)],'fixed':[list(k) for k in sorted(set(fixed)-expected_f)],'gates':[list(k) for k in sorted(set(gates)-expected_g)]}
    for kind,rr in [('natural',valid_n),('fixed',valid_f)]:
        for key,r in rr.items():
            if r['generated_length']!=len(r['token_ids']):errors.append(kind+' length/token mismatch '+str(key))
            if kind=='fixed' and (r['generated_length']!=16 or r['cap']!=16):errors.append('fixed16 output length mismatch '+str(key))
            if not r.get('no_gold_access'):errors.append('missing no_gold_access '+str(key))
            if not all(isinstance(r.get(k),(int,float)) and r[k]>=0 for k in ('total_ms','ttft_logits_ready_ms')):errors.append('invalid timing '+str(key))
            if kind=='natural' and r.get('actual_visual_count')!=(1024 if r['arm']=='lr512_up1024' else 256):errors.append('unexpected visual token count '+str(key))
    gate_ok=set(gates)==expected_g and not dup_g
    for k,g in gates.items():
        if k in expected_g:
            expected=targets[k[0]][k[1]]['token_ids'][:8]
            if not (g.get('passed') is True and g.get('all_retained_streams_exact') is True and g.get('token_ids')==g.get('stock_token_ids')==g.get('expected_old_prefix')==expected):gate_ok=False
    frozen=freeze_audit(run,data)
    proof_path=run/'cpu_pixel_qualification.json';proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
    proof_ok=proof.get('status')=='PASS' and proof.get('manifest_sha256')==sha(data/'manifest.json') and {r['item_id'] for r in proof.get('rows',[])}==set(items)
    completed=[r for r in events if r.get('phase')=='complete'];stopped=[r for r in events if r.get('phase')=='stopped'];counts_ok=len(completed)==1 and all(completed[0].get(k)==v for k,v in [('new_natural_answers',96),('fixed_timing_calls',120),('gate_generation_calls',8)])
    rows=[];old_metric_check=[]
    for iid,item in sorted(items.items()):
        arms={}
        for arm in ARMS:
            r=targets[iid][arm] if arm in ARMS[:2] else valid_n.get((iid,arm))
            if r is None:continue
            score=metrics.score_item('TextVQA_VAL',r['text'],gold[iid])
            arms[arm]={'text':r['text'],'score':score,'truncated':r.get('truncated',False),'generated_length':len(r['token_ids']),'token_ids':r['token_ids'],'source':'reused_old_natural' if arm in ARMS[:2] else 'new_natural','event_line':r.get('_line')}
        f,r=arms['full']['score'],arms['rres512']['score'];expected_pair={'full1_rres0':(1.,0.),'rres1_full0':(0.,1.),'both1':(1.,1.),'both0':(0.,0.)}[stratum[iid]];ok=abs(f-expected_pair[0])<=EPS and abs(r-expected_pair[1])<=EPS;old_metric_check.append({'item_id':iid,'old_scores_match_frozen_stratum':ok})
        rows.append({'item_id':iid,'parent_id':item['parent_id'],'source_pixel_sha256':item['source_pixel_sha256'],'question':item['question'],'answers_ten_votes':gold[iid],'stratum':stratum[iid],'arms':arms})
    bystratum=[]
    for label in STRATA:
        rr=[r for r in rows if r['stratum']==label];arm_summaries=[]
        for arm in ARMS:
            aa=[r['arms'][arm] for r in rr if arm in r['arms']];arm_summaries.append({'arm':arm,'expected':8,'observed':len(aa),'score_mean_observed':avg([a['score'] for a in aa]),'strict_score1':sum(a['score']>=1-EPS for a in aa),'strict_score0':sum(a['score']<=EPS for a in aa),'truncated':sum(bool(a['truncated']) for a in aa)})
        comparisons=[paired(rr,a,b) for a,b in [('lr512_up1024','rres512'),('rres512_generic','rres512_neutral'),('rres512_generic','rres512'),('rres512_neutral','rres512')]]
        bystratum.append({'stratum':label,'questions':len(rr),'arms':arm_summaries,'comparisons':comparisons})
    thresholds=[]
    for arm in ARMS[2:]:
        loss=[r['arms'][arm]['score'] for r in rows if r['stratum']=='full1_rres0' and arm in r['arms']];preserve=[r['arms'][arm]['score'] for r in rows if r['stratum']=='both1' and arm in r['arms']];thresholds.append({'arm':arm,'loss_questions_observed':len(loss),'loss_strict_recovered':sum(s>=1-EPS for s in loss),'both1_observed':len(preserve),'both1_strict_preserved':sum(s>=1-EPS for s in preserve),'exploratory_gate_met':len(loss)==len(preserve)==8 and sum(s>=1-EPS for s in loss)>=4 and sum(s>=1-EPS for s in preserve)>=7,'interpretation':'qualification signal only; does not authorize training or claim novelty/causal mechanism'})
    timing=[]
    for arm in ARMS:
        rr=[r for (iid,a,rep),r in valid_f.items() if a==arm];peritem=[]
        for iid in manifest['timing_item_ids']:
            aa=[r for r in rr if r['item_id']==iid];peritem.append({'item_id':iid,'stratum':stratum[iid],'repetitions':len(aa),'ttft_logits_ready_median_ms':med([r['ttft_logits_ready_ms'] for r in aa]),'fixed16_total_median_ms':med([r['total_ms'] for r in aa]),'stages_median_ms':{stage:med([r['stages_ms'][stage] for r in aa]) for stage in ['preprocess','encoder','prefill','decode']}})
        timing.append({'arm':arm,'expected_calls':24,'observed_calls':len(rr),'median_per_parent_then_equal_parent_mean_ttft_ms':avg([r['ttft_logits_ready_median_ms'] for r in peritem if r['ttft_logits_ready_median_ms'] is not None]),'median_per_parent_then_equal_parent_mean_fixed16_total_ms':avg([r['fixed16_total_median_ms'] for r in peritem if r['fixed16_total_median_ms'] is not None]),'stages_parent_median_then_mean_ms':{stage:avg([r['stages_median_ms'][stage] for r in peritem if r['stages_median_ms'][stage] is not None]) for stage in ['preprocess','encoder','prefill','decode']},'peak_allocated_bytes':max([r['peak_allocated'] for r in rr],default=None),'peak_reserved_bytes':max([r['peak_reserved'] for r in rr],default=None),'per_parent':peritem})
    complete=(len(valid_n)==96 and len(valid_f)==120 and gate_ok and counts_ok and proof_ok and frozen['complete'] and all(x['old_scores_match_frozen_stratum'] for x in old_metric_check) and not stopped and not parse_errors and not errors and not dup_n and not dup_f and not any(unexpected.values()))
    status='missing' if not events else ('complete' if complete else 'partial')
    report={'analysis_status':status,'scope':'32 outcome-stratified historical exposed TextVQA parents, no population accuracy claim','metric':'official local TextVQA ten-vote leave-one-annotator-out consensus using pinned VLMEvalKit normalization; benchmark score is not independent semantic correctness','expected':{'new_natural':96,'reused_old_natural':64,'fixed16_calls':120,'identity_gate_events':4,'identity_generation_calls':8},'observed':{'new_natural':len(valid_n),'reused_old_natural':64,'fixed16_calls':len(valid_f),'identity_gate_events':len(gates),'identity_generation_calls':2*len(gates),'complete_events':len(completed),'stop_events':len(stopped),'event_rows':len(events)},'checks':{'unique_sourcepixel_parents':len({r['source_pixel_sha256'] for r in items.values()}),'stratum_counts':dict(collections.Counter(stratum.values())),'identity_passed':gate_ok,'completion_counts_passed':counts_ok,'CPU_proof_passed':proof_ok,'old_metric_matches_stratum':all(x['old_scores_match_frozen_stratum'] for x in old_metric_check)},'missing':{'natural':[list(k) for k in sorted(expected_n-set(valid_n))],'fixed':[list(k) for k in sorted(expected_f-set(valid_f))],'gates':[list(k) for k in sorted(expected_g-set(gates))]},'duplicates':{'natural':dup_n,'fixed':dup_f,'gates':dup_g},'unexpected':unexpected,'errors':errors,'parse_errors':parse_errors,'stop_events':stopped,'freeze_audit':frozen,'source_hashes':{'analyzer_sha256':sha(__file__),'events_sha256':sha(ep) if ep.exists() else None,'manifest_sha256':sha(data/'manifest.json'),'selection_sha256':sha(data/'selection.json'),'gold_sha256':sha(data/'gold.json'),'old_targets_sha256':sha(data/'old_targets.json'),'metric_wrapper_sha256':sha(metrics.__file__),'metric_dependencies':metrics.source_metadata()},'quality_by_stratum':bystratum,'per_question':rows,'exploratory_thresholds':thresholds,'timing':{'sampling_strata':dict(collections.Counter(stratum[i] for i in manifest['timing_item_ids'])),'parents':8,'repetitions_per_arm':3,'fixed_tokens':16,'arms':timing,'loaded_events':[r for r in events if r.get('phase')=='loaded'],'completion_events':completed,'boundary':'TTFT interval ends at first-token logits readiness. Each call includes actual preprocessing/upsampling, full encoder, prefill and decode; post-output identity hashing and fsync are outside timed inference. Model load separately reported. Shared desktop GPU exploratory timings.','representativeness':'Fixed timing parents are outcome-stratified and skewed toward reverse cases; not an estimate of full TextVQA latency or throughput.'},'limitations':['new outputs and reused old natural controls come from separate historical executions; fixed16 costs are current symmetric reruns','semantic aliases and annotator disagreements are not repaired by this benchmark metric','LR-up may recover from the same pixels through token count/geometry/model-prior changes; no exclusive encoder or LLM attribution','generic-v-neutral uses equal token-length instructions and identical pixels; quality changes still need content verification','no bootstrap, significance, independent confirmation, new method or training claim'],'no_new_model_calls':True}
    write(out/'analysis_report.json',report)
    lines=['# 低清像素／读取鉴别结果','',f"状态：{status}。新自然回答{len(valid_n)}/96，复用旧回答64，固定16计时{len(valid_f)}/120，身份门禁{len(gates)}/4 events（每event两路，共8次）。",'', '以下为十票TextVQA共识指标，不是人工语义正确率；四层各8题为按旧结果抽样，不能当总体准确率。','', '|旧结果分层|Full|R-res|LR-up|Generic|Neutral|','|---|---:|---:|---:|---:|---:|']
    for s in bystratum:
        values=[]
        for arm in ARMS:
            a=next(x for x in s['arms'] if x['arm']==arm);values.append('—' if a['score_mean_observed'] is None else f"{a['score_mean_observed']*100:.2f}")
        lines.append('|'+s['stratum']+'|'+'|'.join(values)+'|')
    lines += ['', '|新臂|full1/Rres0恢复满分|both1保全满分|探索门槛|','|---|---:|---:|---|']
    for q in thresholds:lines.append(f"|{q['arm']}|{q['loss_strict_recovered']}/8|{q['both1_strict_preserved']}/8|{q['exploratory_gate_met']}|")
    lines += ['', '计时：8个固定父图，每臂每父图3次、16token；层分布 '+json.dumps(report['timing']['sampling_strata'],ensure_ascii=False)+'。先取每父图重复中位数再等父图平均，模型载入另列。不能外推总体吞吐。','', '|臂|首token logits就绪ms|固定16总ms|','|---|---:|---:|']
    for a in timing:
        f=lambda x:'—' if x is None else f'{x:.2f}'
        lines.append('|'+a['arm']+'|'+f(a['median_per_parent_then_equal_parent_mean_ttft_ms'])+'|'+f(a['median_per_parent_then_equal_parent_mean_fixed16_total_ms'])+'|')
    lines += ['', '逐题原文、十票reference、paired正负／严格恢复计数、阶段计时及完整性／SHA检查见analysis_report.json。未追加实验或训练。']
    (out/'report.md').write_text('\n'.join(lines)+'\n');return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--data-dir',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();r=analyze(a.run_dir,a.data_dir,a.output_dir);print(json.dumps({'analysis_status':r['analysis_status'],'observed':r['observed'],'exploratory_thresholds':r['exploratory_thresholds'],'report':str(Path(a.output_dir).resolve()/'analysis_report.json')},indent=2))
if __name__=='__main__':main()
