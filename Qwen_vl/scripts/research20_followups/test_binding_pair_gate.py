"""CPU-only scientific and persistence gates; no model construction."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from scripts.research20_followups import binding_pair_gate as b


class PixelGates(unittest.TestCase):
    def test_exact_inverse_outside_scope_and_source_not_mutated(self):
        a=np.arange(12*14*3,dtype=np.uint8).reshape(12,14,3); saved=a.copy()
        boxes=[[1,2,5,6],[8,7,12,11]];x=b.swap_pixels(a,boxes)
        np.testing.assert_array_equal(a,saved)
        np.testing.assert_array_equal(b.swap_pixels(x,boxes),a)
        np.testing.assert_array_equal(x[2:6,1:5],a[7:11,8:12])
        mask=np.zeros((12,14),bool);mask[2:6,1:5]=1;mask[7:11,8:12]=1
        np.testing.assert_array_equal(x[~mask],a[~mask])

    def test_size_overlap_bounds_and_non_rgb_rejected(self):
        a=np.zeros((12,14,3),dtype=np.uint8)
        for boxes in ([[0,0,4,4],[7,7,12,11]],[[0,0,4,4],[2,2,6,6]],[[0,0,4,4],[12,7,16,11]]):
            with self.assertRaises(ValueError):b.swap_pixels(a,boxes)
        with self.assertRaises(ValueError):b.swap_pixels(a.astype(float),[[0,0,4,4],[7,7,11,11]])

    def test_png_roundtrip_and_existing_image_never_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.png';a=np.arange(90,dtype=np.uint8).reshape(5,6,3)
            b.png_frozen(p,a); before=p.read_bytes();b.png_frozen(p,a)
            self.assertEqual(before,p.read_bytes())
            np.testing.assert_array_equal(np.array(Image.open(p)),a)
            with self.assertRaises(ValueError):b.png_frozen(p,a+1)
            self.assertEqual(before,p.read_bytes())

    def test_real_spec_design_has_fixed_24_and_three_exposed_parents(self):
        s=json.loads(b.DEFAULT_SPEC.read_text());m=json.loads((b.DEFAULT_RUN/'manifest.json').read_text())
        exposed={x['parent_id'] for d in m['datasets'].values() for x in d.get('screen',[])}
        confirm={x['parent_id'] for x in m['confirmation_identity_only']}
        self.assertEqual(s['planned_natural_calls'],24)
        self.assertEqual(len(set(x['parent_id'] for x in s['pairs'])),3)
        for p in s['pairs']:
            self.assertIn(p['parent_id'],exposed);self.assertNotIn(p['parent_id'],confirm)
            b.boxes_valid(p['boxes_xyxy'],p['original_size'])
            self.assertEqual(b.sha256(p['source_path']),p['source_sha256'])


class MetricGates(unittest.TestCase):
    def test_numeric_exact_not_chart_tolerance_or_multiple_guess(self):
        for value in ('1.6','The value is 1.6.','1.6%'):self.assertEqual(b.score_prediction(value,'number',['1.6']),1.)
        for value in ('1.65','1.6 or 2.3','16',''):self.assertEqual(b.score_prediction(value,'number',['1.6']),0.)

    def test_dates_require_both_when_requested_and_reject_conflicting_date(self):
        answers=['April 27, 1973','4/18/73']
        for value in ('April 27, 1973; 4/18/73','4/18/1973; April 27th, 1973'):
            self.assertEqual(b.score_prediction(value,'date_set',answers),1.)
        for value in ('April 27, 1973','4/27/73;4/18/73;4/19/73','April 27, 1972;4/18/73','4/27/73;4/99/73'):
            self.assertEqual(b.score_prediction(value,'date_set',answers),0.)
        self.assertEqual(b.score_prediction('4/18/73','date_set',['4/18/73']),1.)
        self.assertEqual(b.score_prediction('4/18/73;4/27/73','date_set',['4/18/73']),0.)

    def test_religion_exact_aliases_no_both_answers(self):
        self.assertEqual(b.score_prediction('Muslims.','religion',['Muslim']),1.)
        self.assertEqual(b.score_prediction('Hindus or Muslims','religion',['Muslim']),0.)
        self.assertEqual(b.score_prediction('Hindus','religion',['Muslim']),0.)


class StreamGates(unittest.TestCase):
    def test_four_stream_native_grid_means_receivers_and_dtype(self):
        x=torch.arange(1024*3,dtype=torch.float32).reshape(1024,3)
        keep,streams=b.mean_streams([x,x+1,x*2,x*3])
        self.assertEqual(keep.tolist()[:18],[*range(0,32,2),64,66]);self.assertEqual(keep.dtype,torch.long)
        for i,k in enumerate(keep):
            self.assertTrue(torch.equal(streams[0][i],x[[int(k),int(k)+1,int(k)+32,int(k)+33]].mean(0)))
        self.assertTrue(torch.equal(streams[1],streams[0]+1))
        self.assertTrue(torch.equal(streams[3],streams[0]*3))
        _,bf=b.mean_streams([x.bfloat16()]*4)
        self.assertEqual(bf[0].dtype,torch.bfloat16)

    def test_wrong_budget_or_nonfinite_stream_rejected(self):
        with self.assertRaises(ValueError):b.mean_streams([torch.zeros(256,2)]*4)
        x=torch.zeros(1024,2);x[9]=float('nan')
        with self.assertRaises(ValueError):b.mean_streams([x]*4)


def fixture():
    items=[]
    for parent in ('p0','p1','p2'):
        for state in ('original','swap'):
            for kind in ('binding','perception'):
                items.append(dict(item_id=f'{parent}__{state}__{kind}',parent_id=parent,parent_item_id=parent,
                    image_state=state,question_kind=kind,question='Q',inference_question='Q',image_sha256='I',
                    dataset='ChartQA_TEST',metric='number',answers=['1.6']))
    return dict(items=items)


def row(item,arm,ms='M',fs='F'):
    n=1024 if arm=='full1024' else 256
    return dict(state='complete',item_id=item['item_id'],parent_id=item['parent_id'],arm=arm,image_sha256='I',question='Q',
        inference_question='Q',manifest_sha256=ms,freeze_sha256=fs,cap=128,fixed=False,score=1.,request_ms=1.,
        other_compute_before=[],other_compute_after=[],prediction=dict(text='1.6',token_ids=[1,2],truncated=False,
            actual_visual_count=n,source_visual_count=1024,ds_lengths=[n]*3,answer_in_selection=False,fresh_kv=True,fixed_generation_length=False,
            keep_idx=list(range(1024)) if arm=='full1024' else [r*32+c for r in range(0,32,2) for c in range(0,32,2)],native_positions=True))


class PersistenceGates(unittest.TestCase):
    def test_interrupted_resource_wall_is_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);(out/'attempts/one').mkdir(parents=True)
            r=b.resource_summary(out)
            self.assertFalse(r['complete_process_resource_accounting_available'])
            self.assertIsNone(r['attempts'][0]['wall_seconds'])
            b.atomic_json(out/'attempts/one/resource.json',dict(state='complete',wall_seconds=2.))
            self.assertTrue(b.resource_summary(out)['complete_process_resource_accounting_available'])

    def test_orphan_attempt_never_silently_repeats_and_unknown_cost_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);event=out/'events/a.json'
            b.atomic_json(event,dict(kind='qa',name='a',state='running'))
            with self.assertRaises(RuntimeError):b.qa_spent(out)
            b.atomic_json(event,dict(kind='qa',name='a',state='complete',elapsed_ms=200.))
            with self.assertRaises(RuntimeError):b.qa_spent(out)
            b.atomic_json(out/'predictions/a.json',{})
            self.assertEqual(b.qa_spent(out),.2)

    def test_resume_rejects_wrong_source_budget_answer_and_state(self):
        item=fixture()['items'][0];r=row(item,'grid_mean256');b.validate_row(r,item,'grid_mean256','M','F')
        for field,value in (('freeze_sha256','wrong'),('state','running'),('score',0),('parent_id','other'),('request_ms',float('nan'))):
            bad=copy.deepcopy(r);bad[field]=value
            with self.assertRaises(ValueError):b.validate_row(bad,item,'grid_mean256','M','F')
        bad=copy.deepcopy(r);bad['prediction']['ds_lengths']=[256,256,1024]
        with self.assertRaises(ValueError):b.validate_row(bad,item,'grid_mean256','M','F')

    def test_report_never_promotes_partial_or_failed_full_pair(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);m=fixture();b.atomic_json(out/'data/manifest.json',m);ms=b.sha256(out/'data/manifest.json')
            freeze={'sha256':'F'}
            result=b.report(out,m,freeze);self.assertEqual(result['state'],'partial')
            for key,(item,arm) in b.expected_keys(m).items():
                r=row(item,arm,ms)
                if item['parent_id']=='p0' and arm=='grid_mean256' and item['question_kind']=='binding':
                    r['score']=0;r['prediction']['text']='2.3'
                if item['parent_id']=='p1' and arm=='full1024':r['score']=0;r['prediction']['text']='2.3'
                if item['parent_id']=='p2' and arm=='grid_mean256' and item['question_kind']=='perception':
                    r['score']=0;r['prediction']['text']='2.3'
                b.atomic_json(out/'predictions'/f'{key}.json',r)
            result=b.report(out,m,freeze);self.assertEqual(result['completed_calls'],24)
            self.assertEqual([p['verdict'] for p in result['parents']],['relation_question_loss_number_readable_label_OCR_unresolved','full_counterpart_gate_failed','perception_loss_competing_explanation'])
            self.assertFalse(result['novelty_or_learning_success'])


if __name__=='__main__':unittest.main()
