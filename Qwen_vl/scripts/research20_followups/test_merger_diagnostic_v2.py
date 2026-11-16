"""Small CPU gates for operator order and durable diagnostic bookkeeping."""
import json
import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchMerger
from scripts.research20_followups import merger_diagnostic_v2 as d


def merger(post=False,dtype=torch.float64):
    c=SimpleNamespace(hidden_size=8,spatial_merge_size=2,out_hidden_size=6)
    return Qwen3VLVisionPatchMerger(c,use_postshuffle_norm=post).to(dtype).eval()


class MergerGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):torch.manual_seed(11)

    def test_constant_and_identity_pool(self):
        keep,A=d.geometry(16,4,(4,4),torch.device('cpu'))
        x=torch.ones(16,4,8,dtype=torch.float64)*7
        self.assertTrue(torch.allclose(d.pool(A,x),torch.ones(4,4,8,dtype=x.dtype)*7,atol=1e-6))
        for post in (False,True):
            m=merger(post);raw=torch.randn(64,8,dtype=torch.float64)
            for arm in ('pre_ln','post_ln','post_mlp'):
                got=d.operator(m,raw,torch.eye(16,dtype=torch.float64),arm)
                self.assertTrue(torch.allclose(got,m(raw),atol=1e-12,rtol=1e-12))

    def test_preserve_subslot_axis(self):
        x=torch.arange(8,dtype=torch.float64)[:,None,None]+100*torch.arange(4)[None,:,None]+1000*torch.arange(8)[None,None,:]
        A=torch.zeros(2,8,dtype=torch.float64);A[0,:4]=.25;A[1,4:]=.25
        got=d.pool(A,x)
        expected=torch.stack((x[:4].mean(0),x[4:].mean(0)))
        self.assertTrue(torch.equal(got,expected))
        self.assertTrue(torch.equal(got[:,1]-got[:,0],torch.full((2,8),100.)))

    def test_original_ln_axes(self):
        raw=torch.randn(32,8,dtype=torch.float64)
        for post in (False,True):
            m=merger(post);expected=m.norm(raw.reshape(8,32) if post else raw).reshape(8,32)
            self.assertTrue(torch.equal(d.normalized_groups(m,raw),expected))

    def test_affine_commutes_with_row_stochastic_pool(self):
        x=torch.randn(8,32,dtype=torch.float64)
        A=torch.zeros(2,8,dtype=torch.float64);A[0,:4]=.25;A[1,4:]=.25
        W=torch.randn(32,9,dtype=torch.float64);b=torch.randn(9,dtype=torch.float64)
        self.assertTrue(torch.allclose(d.pool(A,x@W+b),d.pool(A,x)@W+b,atol=1e-12))

    def test_identical_contributors_null(self):
        source=torch.randn(2,4,8,dtype=torch.float64)
        raw=source[:,None].expand(2,4,4,8).reshape(32,8).clone()
        A=torch.zeros(2,8,dtype=torch.float64);A[0,:4]=.25;A[1,4:]=.25
        for post in (False,True):
            m=merger(post);ref=d.operator(m,raw,A,'post_mlp')
            for arm in ('pre_ln','post_ln'):
                self.assertTrue(torch.allclose(d.operator(m,raw,A,arm),ref,atol=1e-12))

    def test_noncommutation_and_four_stream_independence(self):
        A=torch.zeros(2,8,dtype=torch.float64);A[0,:4]=.25;A[1,4:]=.25
        ms=[merger(i>0) for i in range(4)];raw=[torch.randn(32,8,dtype=torch.float64)+i for i in range(4)]
        for arm in ('pre_ln','post_ln','post_mlp'):
            before=[d.operator(m,z,A,arm) for m,z in zip(ms,raw)]
            changed=[z.clone() for z in raw];changed[2][0,0]+=30
            after=[d.operator(m,z,A,arm) for m,z in zip(ms,changed)]
            self.assertTrue(all(torch.equal(before[j],after[j]) for j in (0,1,3)))
            self.assertFalse(torch.equal(before[2],after[2]))
        for m,z in zip(ms,raw):
            a=d.operator(m,z,A,'pre_ln');b=d.operator(m,z,A,'post_ln');c=d.operator(m,z,A,'post_mlp')
            self.assertGreater(float((a-b).abs().max()),1e-5)
            self.assertGreater(float((b-c).abs().max()),1e-5)

    @torch.inference_mode()
    def test_full_payload_builder_and_old_spatial_identity(self):
        # Actual native merger class, small widths, full 32x32 geometry.
        ms=[merger(i>0,torch.float32) for i in range(4)]
        raw=[torch.randn(4096,8) for _ in range(4)]
        streams=[m(z) for m,z in zip(ms,raw)]
        ctx=dict(V=streams[0],DS=streams[1:])
        with tempfile.TemporaryDirectory() as temp:
            keep,payloads,audit=d.build_payloads(ctx,ms,raw,d.Events(temp,streams[0]),256)
            self.assertEqual(set(payloads),set(d.ARMS)-{'rres'})
            self.assertTrue(audit['frozen_post_mlp_identity'])
            self.assertEqual([len(x) for x in payloads['pre_ln']],[256]*4)
            self.assertTrue(all(torch.equal(x[keep],y) for x,y in zip(streams,payloads['native_anchors'])))
            self.assertTrue(all(x['equal'] for x in audit['full_reconstruction']))
            self.assertEqual(len(audit['selected_recompute_shape_errors']),4)
            self.assertTrue(all(json.loads(p.read_text())['state']=='complete' for p in Path(temp).glob('*.json')))

    def test_capture_restores_hooks_on_failure_and_public_guard(self):
        ms=[merger(i>0) for i in range(4)]
        engine=SimpleNamespace(inner=SimpleNamespace(visual=SimpleNamespace(merger=ms[0],deepstack_merger_list=ms[1:])))
        public={key:'test' for key in d.common.PUBLIC}
        with tempfile.TemporaryDirectory() as temp:
            events=d.Events(temp,torch.zeros(1))
            with patch.object(d.common,'prepare',side_effect=ValueError('sentinel')):
                with self.assertRaisesRegex(ValueError,'sentinel'):d.capture(engine,public,events)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in ms))
            with self.assertRaisesRegex(ValueError,'Public'):d.capture(engine,dict(public,answers=['forbidden']),events)

    def test_completion_guard_and_event_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(RuntimeError):d.require_original_complete(temp)
            event=d.Events(temp,torch.zeros(1),deadline=0)
            with self.assertRaises(d.BudgetExhausted):event.call('must_not_run',lambda:self.fail('ran'),'test')
            self.assertEqual(list(Path(temp).glob('*.json')),[])

    def test_durable_resource_sha_and_failed_events(self):
        from scripts.idea_sweep.storage import Store
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);(out/'manifest.json').write_text(json.dumps({'quality_calls':36}))
            directory=out/'parents/p/attempts/a/events';events=d.Events(directory,torch.zeros(1))
            value,event=events.call('generation',lambda:12,'generation')
            self.assertEqual(value,12)
            with self.assertRaises(ZeroDivisionError):events.call('fail',lambda:1/0,'merger')
            pred=out/'raw.json';pred.write_text('{"token_ids":[1,2]}')
            store=Store(out/'results.sqlite')
            store.put('merger','p','full',dict(prediction_file=str(pred),prediction_sha256=d.sha(pred),model_call_event_id=event['event_id']))
            store.close();result=d.resource_summary(out)
            self.assertEqual(result['quality_calls_complete'],1);self.assertEqual(result['incomplete_events'],1)
            self.assertEqual(result['completed_generation_events'],1)
            pred.write_text('{}')
            with self.assertRaisesRegex(RuntimeError,'prediction changed'):d.resource_summary(out)

    def test_v1_operator_asts_unchanged(self):
        names={'configuration','geometry','pool','normalized_groups','mlp','operator','tensor_difference','capture','build_payloads'}
        names.remove('configuration')  # Version label only; fixed input/arm rules are unchanged.
        base=Path(d.__file__).with_name('merger_diagnostic.py')
        def nodes(p):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in names}
        self.assertEqual(nodes(base),nodes(Path(d.__file__)))

    def test_two_stage_lazy_dependency_freeze_and_immutability(self):
        from scripts.idea_sweep.storage import freeze_phase
        from scripts.research20 import audit_sources
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);original=out/'initial.py';original.write_text('initial=1\n')
            lazy=out/'lazy.py';lazy.write_text('lazy=2\n')
            identity={'test_model':'stored-weights'}
            initial=freeze_phase(out,'merger',[original],dict(model_identity=identity,git_commit='test'))
            before=(out/'freeze_merger.json').read_bytes()
            with patch.object(audit_sources,'dependency_paths',return_value=[original,lazy]),patch.object(audit_sources,'model_identity',return_value=identity):
                contract=d.freeze_loaded(initial,out)
                self.assertIn(str(lazy.resolve()),contract['loaded']['files'])
                self.assertEqual((out/'freeze_merger.json').read_bytes(),before)
                self.assertEqual(d.freeze_loaded(initial,out)['loaded_sha256'],contract['loaded_sha256'])
                original.write_text('initial=changed\n')
                with self.assertRaises(ValueError):d.verify_sources(contract)
            original.write_text('initial=1\n')
            extra=out/'late.py';extra.write_text('late=3\n')
            with patch.object(audit_sources,'dependency_paths',return_value=[original,lazy,extra]):
                with self.assertRaisesRegex(RuntimeError,'New dependencies'):d.verify_sources(contract)

    def test_event_source_checks_before_and_after(self):
        checks=[]
        with tempfile.TemporaryDirectory() as temp:
            events=d.Events(temp,torch.zeros(1),verify=lambda:checks.append('verify'))
            result,event=events.call('call',lambda:checks.append('forward') or 12,'generation')
            self.assertEqual(checks,['verify','forward','verify']);self.assertEqual(result,12)

    def test_cannot_invent_loaded_freeze_after_quality(self):
        from scripts.idea_sweep.storage import freeze_phase,Store
        from scripts.research20 import audit_sources
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);source=out/'source.py';source.write_text('x=1\n')
            identity={'test':'model'};initial=freeze_phase(out,'merger',[source],dict(model_identity=identity,git_commit='test'))
            store=Store(out/'results.sqlite');store.put('merger','p','full',{'test':1});store.close()
            with patch.object(audit_sources,'model_identity',return_value=identity):
                with self.assertRaisesRegex(RuntimeError,'after committed QA'):d.freeze_loaded(initial,out)


if __name__=='__main__':unittest.main()
