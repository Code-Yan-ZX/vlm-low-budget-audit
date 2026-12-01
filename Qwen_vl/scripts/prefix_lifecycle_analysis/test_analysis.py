"""CPU tests exercise report completeness, literal scoring and safe review output."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from .analyze import ARMS, build_report, load_metric
from .summarize_review import summarize_review

ROOT=Path(__file__).resolve().parents[3]
DATA=ROOT/'Qwen_vl/outputs/prefix_lifecycle/run_20261116/data'


def synthetic_events():
    manifest=json.loads((DATA/'manifest.json').read_text());gold={x['question_id']:x for x in json.loads((DATA/'gold.json').read_text())['questions']};rows=[]
    for doc in manifest['documents']:
        for q in doc['questions']:rows.append({'phase':'text_only_negative_control','document_id':doc['document_id'],'question_id':q['question_id'],'text':'unknown','token_ids':[1]})
    rows += [{'phase':'identity_gate','tokens_equal':True} for _ in range(2)]
    for doc in manifest['documents']:
        for arm in ARMS:
            rows.append({'phase':'arm_build','document_id':doc['document_id'],'arm':arm,'build_features_ms':10.,'prefix_build_ms':5.,'prefix_bank_bytes':{'cpu':0,'cuda':100},'persistent_feature_bank_bytes':{'cpu':0,'cuda':0},'feature_bank_bytes':{'cpu':0,'cuda':500},'memory':{'allocated':200,'reserved':300,'peak_allocated':400,'peak_reserved':500}})
            for q in doc['questions']:
                for fixed in (False,True):
                    n=16 if fixed else 2
                    rows.append({'phase':'fixed_timing' if fixed else 'natural_answer','document_id':doc['document_id'],'arm':arm,'question_id':q['question_id'],'text':gold[q['question_id']]['answer'],'token_ids':[1]*n,'generated_length':n,'cap':16 if fixed else 128,'truncated':False,'query_ttft_ms':2.,'query_total_ms':10.,'no_gold_access':True,'branch_copy_ms':0.1,'query_prefill_ms':1.9,'memory':{'peak_allocated':700,'peak_reserved':800},'cache_bytes':{'cpu':0,'cuda':110}})
    rows.append({'phase':'complete','counts':{'natural':24,'fixed':24,'gate':10}})
    return rows


class AnalysisTests(unittest.TestCase):
    def make(self, rows):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup);p=Path(temp.name);run=p/'execution';run.mkdir();out=p/'analysis'
        if rows is not None:(run/'events.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
        return run,out

    def test_missing_does_not_claim_complete(self):
        run,out=self.make(None);r=build_report(run,DATA,out)
        self.assertEqual(r['analysis_status'],'missing');self.assertEqual(len(r['missing']['natural']),24)
        self.assertFalse(r['blinded_human_review_completed'])

    def test_complete_scores_costs_and_blinds(self):
        run,out=self.make(synthetic_events());r=build_report(run,DATA,out)
        self.assertEqual(r['analysis_status'],'complete');self.assertEqual(len(r['scored_natural_outputs']),24)
        self.assertTrue(all(x['score']==1 for x in r['scored_natural_outputs']))
        self.assertEqual(r['costs'][0]['sessions']['natural']['session_total_ms'],35)
        self.assertEqual(r['costs'][0]['cold_first_question_ttft_ms'],17)
        self.assertEqual(r['costs'][0]['memory_observed_max']['peak_allocated'],700)
        with (out/'blinded_review.csv').open(newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual(len(rows),24);self.assertFalse(any('arm' in x for x in rows));self.assertTrue(all(x['judgment']=='' for x in rows))
        a=json.loads((out/'blinded_review.json').read_text());build_report(run,DATA,out)
        self.assertEqual(a,json.loads((out/'blinded_review.json').read_text()))

    def test_partial_and_truncation_retained(self):
        rows=synthetic_events();rows.pop();row=next(x for x in rows if x['phase']=='natural_answer');row.update(token_ids=[1]*128,generated_length=128,truncated=True)
        rows.append({'phase':'stopped','error':'budget'})
        run,out=self.make(rows);r=build_report(run,DATA,out)
        self.assertEqual(r['analysis_status'],'partial');self.assertTrue(r['primary_natural_complete']);self.assertEqual(sum(x['hit_generation_cap'] for x in r['quality_by_arm']),1)
        self.assertEqual(len(r['scored_natural_outputs']),24)

    def test_duplicate_not_last_writer_wins(self):
        rows=synthetic_events();rows.append(next(x for x in rows if x['phase']=='natural_answer').copy());run,out=self.make(rows);r=build_report(run,DATA,out)
        self.assertEqual(r['analysis_status'],'partial');self.assertEqual(len(r['duplicates']['natural']),1);self.assertEqual(len(r['scored_natural_outputs']),23)

    def test_identity_or_fixed_failure_is_partial(self):
        rows=synthetic_events();next(x for x in rows if x['phase']=='identity_gate')['tokens_equal']=False
        f=next(x for x in rows if x['phase']=='fixed_timing');f['generated_length']=15
        run,out=self.make(rows);r=build_report(run,DATA,out)
        self.assertEqual(r['analysis_status'],'partial');self.assertFalse(r['identity_complete']);self.assertTrue(r['integrity_errors'])

    def test_review_judgments_preserved(self):
        run,out=self.make(synthetic_events());build_report(run,DATA,out);p=out/'blinded_review.csv';s=p.read_text();p.write_text(s.replace(',\n',',manual note\n',1))
        before=p.read_bytes();r=build_report(run,DATA,out);self.assertTrue(r['blinded_review_preserved_existing_manual_judgments']);self.assertEqual(before,p.read_bytes())

    def test_review_aggregation_retains_ambiguity(self):
        run,out=self.make(synthetic_events());build_report(run,DATA,out)
        r=summarize_review(out);self.assertEqual(r['analysis_status'],'partial');self.assertEqual(r['judged_rows'],0)
        path=out/'blinded_review.csv'
        with path.open(newline='') as stream:reader=csv.DictReader(stream);fields=reader.fieldnames;rows=list(reader)
        for row in rows:row['judgment']='correct'
        rows[0]['judgment']='ambiguous';rows[0]['review_notes']='unclear reference'
        with path.open('w',newline='') as stream:writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        r=summarize_review(out);self.assertEqual(r['analysis_status'],'complete');self.assertEqual(sum(x['ambiguous'] for x in r['by_arm']),1);self.assertEqual(len(r['judgments']),24)

    def test_official_literal_eval_safety(self):
        metric,source=load_metric(DATA/'source/official_eval_eval_score.py')
        self.assertEqual(metric("['A','B']","['B','A']",'List'),1)
        with self.assertRaises((SyntaxError,ValueError)):
            metric("['A']","[__import__('os').getcwd()]",'List')
        self.assertFalse(source['official_answer_extraction_executed'])

if __name__=='__main__':unittest.main()
