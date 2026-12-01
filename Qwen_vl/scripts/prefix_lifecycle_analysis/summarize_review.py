"""Aggregate completed human judgments after the reviewer has finished blindness."""
import argparse
import csv
import json
from pathlib import Path
from .analyze import ARMS,sha,write


def summarize_review(output_dir):
    root=Path(output_dir).resolve();review=root/'blinded_review.csv';mapping_path=root/'blinded_mapping_private.json'
    with review.open(newline='') as stream:rows=list(csv.DictReader(stream))
    mapping=json.loads(mapping_path.read_text())['rows'];byid={r['prediction_id']:r for r in mapping}
    if len(byid)!=len(mapping):raise ValueError('Duplicate mapping identity')
    ids=[r['prediction_id'] for r in rows]
    if len(set(ids))!=len(ids) or set(ids)!=set(byid):raise ValueError('Review/mapping row identity mismatch')
    joined=[]
    for row in rows:
        judgment=row.get('judgment','').strip().lower()
        if judgment not in ('','correct','incorrect','ambiguous'):raise ValueError('Invalid human judgment '+judgment)
        joined.append(dict(row,judgment=judgment,**{k:v for k,v in byid[row['prediction_id']].items() if k!='prediction_id'}))
    evidence=json.loads((root/'blinded_review.json').read_text());expected=evidence['expected_rows']
    complete=len(rows)==expected and all(r['judgment'] for r in joined)
    byarm=[]
    for arm in ARMS:
        rr=[r for r in joined if r['arm']==arm];docids=sorted({r['document_id'] for r in rr});cc=sum(r['judgment']=='correct' for r in rr);aa=sum(r['judgment']=='ambiguous' for r in rr)
        docs=[]
        for did in docids:
            dd=[r for r in rr if r['document_id']==did];jj=[r['judgment'] for r in dd]
            exact=(False if 'incorrect'in jj else (True if len(dd)==2 and jj.count('correct')==2 else None))
            docs.append({'document_id':did,'questions_observed':len(dd),'all_questions_correct':exact})
        byarm.append({'arm':arm,'observed':len(rr),'judged':sum(bool(r['judgment']) for r in rr),'correct':cc,'incorrect':sum(r['judgment']=='incorrect' for r in rr),'ambiguous':aa,'unreviewed':sum(not r['judgment'] for r in rr),'correct_fraction_including_ambiguous_in_denominator':cc/len(rr) if rr else None,'documents':docs})
    table={(r['question_id'],r['arm']):r for r in joined};paired=[]
    for arm in ARMS[1:]:
        for qid in sorted({r['question_id'] for r in joined}):
            b=table.get((qid,ARMS[0]));a=table.get((qid,arm));status='missing'
            if a and b:
                aa,bb=a['judgment'],b['judgment']
                if aa in ('correct','incorrect') and bb in ('correct','incorrect'):
                    status='repair' if aa=='correct' and bb=='incorrect' else ('break' if aa=='incorrect' and bb=='correct' else 'unchanged_'+aa)
                else:status='uncertain_or_unreviewed'
            paired.append({'question_id':qid,'arm':arm,'status':status})
    result={'analysis_status':'complete' if complete else 'partial','review_csv_sha256':sha(review),'mapping_sha256':sha(mapping_path),'expected_rows':expected,'observed_rows':len(rows),'judged_rows':sum(bool(r['judgment']) for r in joined),'by_arm':byarm,'paired_vs_full_bf16':paired,'judgments':joined,'limitations':['tiny exploratory 3-document panel; no significance or population inference','semantic human judgments are separate from raw literal metric and official GPT extraction','ambiguous rows retained; no removal or automatic relabeling','no future question or answer used by inference']}
    write(root/'human_review_summary.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);args=p.parse_args();r=summarize_review(args.output_dir)
    print(json.dumps({'analysis_status':r['analysis_status'],'expected':r['expected_rows'],'reviewed':r['judged_rows']},indent=2))
if __name__=='__main__':main()
