"""CPU-only protocol gates. These are synthetic/mocked, never VLM QA claims."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.research20_followups import coupled_sampling as core
from scripts.research20_followups import r21_inference as native


class Cache:
    def __init__(self, layers):
        self.layers=layers

    def get_seq_length(self):
        return self.layers[0].keys.shape[-2]


class MockEngine:
    """Small actual QKV tensors; decode simulates bookkeeping, not a model."""
    def __init__(self, groups=2):
        gen=torch.Generator().manual_seed(813)
        self.groups=groups
        heads=2*groups
        self.text=SimpleNamespace(layers=[])
        self.templates=[]
        self.probes={}
        self.decode_observations=[]
        for layer in range(2):
            attn=SimpleNamespace(head_dim=4,scaling=.5,
                o_proj=SimpleNamespace(weight=torch.randn(12,heads*4,generator=gen)))
            self.text.layers.append(SimpleNamespace(self_attn=attn))
            self.templates.append(SimpleNamespace(keys=torch.randn(1,groups,9,4,generator=gen),
                values=torch.randn(1,groups,9,4,generator=gen)))
            self.probes[layer]=(torch.randn(1,heads,2,4,generator=gen),torch.tensor([7,8]))

    def prefill(self,prep,V,DS,keep,deepstack=True):
        assert keep is None and deepstack and len(DS)==3
        return SimpleNamespace(cache=Cache(copy.deepcopy(self.templates)),lk=9,
            prefill_max_pos=21,rope_delta=13,decode_positions=[])

    def decode(self,state,cap,ignore_eos=False):
        # Exercise real compact tensors/offsets, then append synthetic tokens.
        observed=[]
        for index,layer in enumerate(state.cache.layers):
            bias=torch.zeros(self.groups,state.lk)
            summary=self.summaries[index]
            start,count=summary['start'],summary['count']
            bias[:,start:start+count]=summary['log_count']
            logits=layer.keys[0].sum(-1)*.1+bias
            output=torch.einsum('gt,gtd->gd',logits.softmax(-1),layer.values[0])
            observed.append((layer.keys.clone(),layer.values.clone(),bias.clone(),output.clone()))
        self.decode_observations.append(dict(cache=observed,ignore_eos=ignore_eos))
        length=cap if ignore_eos else min(cap,2)
        # This output is a deterministic synthetic function, not a QA answer.
        value=int(sum(x[-1].sum() for x in observed).abs()*1000)%50
        ids=[value+j for j in range(length)]
        forward_calls=length-int(length==cap)
        for step in range(forward_calls):
            state.decode_positions.append(state.lk+step+state.rope_delta)
            for layer in state.cache.layers:
                layer.keys=torch.cat((layer.keys,torch.zeros_like(layer.keys[:,:,:1])),2)
                layer.values=torch.cat((layer.values,torch.zeros_like(layer.values[:,:,:1])),2)
        return ids,'synthetic '+' '.join(map(str,ids))


def context(engine):
    public=dict(dataset='DocVQA_VAL',item_id='cpu',image_path='/not-read/mock.png',
                image_sha256='mock-sha',question='Read the public question.')
    v=torch.zeros(5,6)
    return dict(engine=engine,public=public,source_image_sha256='mock-sha',
        prep=dict(img_start=2,img_end=7),V=v,DS=[v.clone() for _ in range(3)],
        stages_ms=dict(preprocess=1.,vision=2.,query_embedding=3.))


@contextmanager
def captured(engine,*args,**kwargs):
    yield engine.probes


@contextmanager
def biased(engine,summaries):
    engine.summaries=summaries
    try:
        yield
    finally:
        del engine.summaries


class NativeGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def compact(self,engine,variant,k=4,seed=11):
        ctx=context(engine)
        state=engine.prefill(ctx['prep'],ctx['V'],ctx['DS'],None)
        blocks=None
        if variant!='iid_fast':
            native.prepare_model_projection(engine)
            blocks=getattr(engine,native._PROJECTION_ATTRIBUTE)['blocks']
        summaries,audit=native._compact(engine,state,engine.probes,ctx['prep'],variant,seed,k,blocks)
        return state,summaries,audit

    def infer(self,engine,variant,ctx=None,**kwargs):
        ctx=context(engine) if ctx is None else ctx
        with patch.object(native.decoder,'capture_queries',captured), \
             patch.object(native.decoder,'moment_bias',biased):
            return native.infer(engine,ctx['public'],variant,11,k=4,context=ctx,**kwargs)

    def test_projection_cached_charged_and_invalidated(self):
        engine=MockEngine()
        first=native.prepare_model_projection(engine)
        cached=getattr(engine,native._PROJECTION_ATTRIBUTE)
        self.assertTrue(first['setup_applied'])
        self.assertGreater(first['elapsed_ms'],0)
        self.assertEqual(first['resident_bytes'],2*4*4*8*4)
        again=native.prepare_model_projection(engine)
        self.assertFalse(again['setup_applied'])
        self.assertIs(cached,getattr(engine,native._PROJECTION_ATTRIBUTE))
        engine.text.layers[0].self_attn.o_proj.weight.add_(1)
        third=native.prepare_model_projection(engine)
        self.assertTrue(third['setup_applied'])
        self.assertIsNot(cached,getattr(engine,native._PROJECTION_ATTRIBUTE))

    def test_iid_fast_exact_compact_cache_and_rng(self):
        engine=MockEngine()
        before=torch.random.get_rng_state().clone()
        iid,s1,a1=self.compact(engine,'iid')
        fast,s2,a2=self.compact(engine,'iid_fast')
        self.assertTrue(torch.equal(before,torch.random.get_rng_state()))
        for l1,l2 in zip(iid.cache.layers,fast.cache.layers):
            self.assertTrue(torch.equal(l1.keys,l2.keys))
            self.assertTrue(torch.equal(l1.values,l2.values))
        for index in s1:
            self.assertTrue(torch.equal(s1[index]['log_count'],s2[index]['log_count']))
        self.assertEqual(a1['compact_cache_bytes'],a2['compact_cache_bytes'])
        self.assertEqual(iid.lk,8)
        self.assertEqual(iid.lk+iid.rope_delta,22)
        self.assertTrue(all(x['planner_ran'] for x in a1['per_layer']))
        self.assertTrue(all(not x['planner_ran'] for x in a2['per_layer']))

    def test_compaction_preserves_text_and_original_rotated_keys(self):
        engine=MockEngine()
        state,summaries,audit=self.compact(engine,'geometry')
        for index,layer in enumerate(state.cache.layers):
            original=engine.templates[index]
            self.assertTrue(torch.equal(original.keys[:,:,:2],layer.keys[:,:,:2]))
            self.assertTrue(torch.equal(original.keys[:,:,7:],layer.keys[:,:,6:]))
            selected=audit['per_layer'][index]['selected_visual']+2
            self.assertTrue(torch.equal(native.decoder._gather(original.keys,selected),layer.keys[:,:,2:6]))
            for head,unique in enumerate(audit['per_layer'][index]['unique_k']):
                self.assertTrue(torch.isneginf(summaries[index]['log_count'][head,unique:]).all())
        self.assertEqual(audit['dense_cache_bytes'],2*2*2*9*4*4)
        self.assertEqual(audit['compact_cache_bytes'],2*2*2*8*4*4)

    def test_all_variants_run_shared_planner_except_iid_fast(self):
        engine=MockEngine()
        for variant in native.VARIANTS:
            with self.subTest(variant=variant), patch.object(core,'plan_shifts',wraps=core.plan_shifts) as planner:
                _,_,audit=self.compact(engine,variant)
                self.assertEqual(planner.call_count,0 if variant=='iid_fast' else 2)
                if variant=='common':
                    self.assertTrue(all(torch.equal(r['applied_shifts'],torch.zeros_like(r['applied_shifts'])) for r in audit['per_layer']))

    def test_known_uniform_once_each_weighted_attention_identity(self):
        # Draw count N alone never asserts identity; these explicit draws cover N.
        proposal=core.finite_proposal(torch.ones(2,4),bits=12)
        draws=torch.arange(4).expand(2,-1)
        selected,bias,unique=core.compact_draws(draws,proposal)
        logits=torch.tensor([[.2,-.4,.7,.1],[.4,.8,-.3,.2]])
        values=torch.arange(24,dtype=torch.float32).reshape(2,4,3)/10
        full=torch.einsum('gn,gnd->gd',logits.softmax(-1),values)
        compressed=torch.einsum('gn,gnd->gd',(logits.gather(1,selected)+bias).softmax(-1),
            values.gather(1,selected[:,:,None].expand(-1,-1,3)))
        self.assertTrue(torch.equal(full,compressed))
        self.assertEqual(unique,[4,4])
        _,duplicate_bias,duplicate_unique=core.compact_draws(torch.zeros_like(draws),proposal)
        self.assertEqual(duplicate_unique,[1,1])
        self.assertTrue(torch.isneginf(duplicate_bias[:,1:]).all())

    def test_real_moment_bias_hook_repeats_group_offsets_and_keeps_text(self):
        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head_dim=4
                self.q_proj=SimpleNamespace(out_features=16)

            def forward(self,hidden_states,past_key_values,attention_mask=None):
                return attention_mask

        attention=Attention()
        engine=SimpleNamespace(text=SimpleNamespace(layers=[SimpleNamespace(self_attn=attention)]))
        offsets=torch.tensor([[.7,-torch.inf],[-.2,.5]])
        cache=Cache([SimpleNamespace(keys=torch.zeros(1,2,5,4))])
        summary={0:dict(start=2,count=2,log_count=offsets,variance=None)}
        with native.decoder.moment_bias(engine,summary):
            mask=attention(hidden_states=torch.zeros(1,1,16,dtype=torch.bfloat16),past_key_values=cache)
        self.assertEqual(mask.shape,(1,4,1,6))
        self.assertEqual(mask.dtype,torch.bfloat16)
        self.assertTrue(torch.equal(mask[0,:,0,2:4],offsets.repeat_interleave(2,0).bfloat16()))
        self.assertTrue((mask[...,:2]==0).all())
        self.assertTrue((mask[...,4:]==0).all())
        self.assertEqual(len(attention._forward_pre_hooks),0)

    def test_planning_is_independent_of_final_draw_seed(self):
        engine=MockEngine()
        for variant in ('geometry','random_shift'):
            _,_,one=self.compact(engine,variant,seed=11)
            _,_,two=self.compact(engine,variant,seed=37)
            for a,b in zip(one['per_layer'],two['per_layer']):
                self.assertTrue(torch.equal(a['planner_best_shifts'],b['planner_best_shifts']))
                self.assertTrue(torch.equal(a['applied_shifts'],b['applied_shifts']))
                self.assertTrue(torch.equal(a['planner_correlations'],b['planner_correlations']))

    def test_infer_iid_identity_native_positions_and_default_eos(self):
        engine=MockEngine()
        one=self.infer(engine,'iid',cap=5)
        two=self.infer(engine,'iid_fast',cap=5)
        self.assertEqual(one['token_ids'],two['token_ids'])
        self.assertFalse(one['truncated'])
        self.assertTrue(one['projection_setup_applied'])
        self.assertFalse(two['projection_setup_applied'])
        self.assertEqual(one['audit']['decode_positions'],[22,23])
        self.assertTrue(one['quality_context_cache_used'])
        self.assertTrue(all(not x['ignore_eos'] for x in engine.decode_observations))
        self.assertEqual(one['stages_ms']['projection_setup'],one['audit']['projection']['elapsed_ms'])
        self.assertNotIn('vision',one['stages_ms'])
        for row in one['audit']['per_layer']:
            self.assertNotIn('_draws_for_post_ready_counts',row)
            self.assertTrue(all(sum(x)==4 for x in row['selected_multiplicity']))
            for group in range(2):
                unique=row['unique_k'][group]
                self.assertTrue(all(x==0 for x in row['selected_multiplicity'][group][unique:]))
                actual=torch.tensor(row['selected_bias_float32_padding_zero'][group][:unique])
                count=torch.tensor(row['selected_multiplicity'][group][:unique],dtype=torch.float64)
                pi=torch.tensor(row['selected_effective_probability'][group][:unique],dtype=torch.float64)
                self.assertTrue(torch.equal(actual,(count.log()-(4*pi).log()).float()))
        for a,b in zip(engine.decode_observations[0]['cache'],engine.decode_observations[1]['cache']):
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))

    def test_fixed_cap_is_explicit_and_has_correct_cache_positions(self):
        engine=MockEngine()
        result=self.infer(engine,'geometry',cap=4,fixed=True)
        self.assertTrue(result['truncated'])
        self.assertTrue(engine.decode_observations[-1]['ignore_eos'])
        self.assertEqual(result['audit']['decode_positions'],[22,23,24])
        self.assertEqual(result['audit']['cache_length_after_decode'],11)

    def test_fresh_prepare_and_external_projection_are_disclosed(self):
        engine=MockEngine()
        setup=native.prepare_model_projection(engine)
        ctx=context(engine)
        with patch.object(native.common,'prepare',return_value=ctx) as prepare, \
             patch.object(native.decoder,'capture_queries',captured), \
             patch.object(native.decoder,'moment_bias',biased):
            result=native.infer(engine,ctx['public'],'iid',11,k=4,cap=3)
        prepare.assert_called_once_with(engine,ctx['public'])
        self.assertFalse(result['projection_setup_applied'])
        self.assertTrue(result['fresh_request'])
        self.assertEqual(result['stages_ms']['vision'],2.)
        self.assertEqual(result['audit']['projection']['original_setup_ms'],setup['original_setup_ms'])

    def test_reject_private_or_mismatched_inputs_before_model_call(self):
        engine=MockEngine()
        ctx=context(engine)
        with self.assertRaises(ValueError):
            native.infer(engine,dict(ctx['public'],answers=['private']),'iid',11,context=ctx)
        bad=dict(ctx,source_image_sha256='different')
        with self.assertRaises(ValueError):
            self.infer(engine,'iid',ctx=bad)
        with self.assertRaises(ValueError):
            self.compact(engine,'iid',k=6)

    def test_single_unpaired_group_supported_and_full_count_not_shortcut(self):
        engine=MockEngine(groups=1)
        _,_,audit=self.compact(engine,'geometry',k=5)
        self.assertTrue(all(r['planner_ran'] for r in audit['per_layer']))
        self.assertTrue(all(r['pairs']==() for r in audit['per_layer']))
        self.assertTrue(any(r['unique_k'][0]<5 for r in audit['per_layer']))


if __name__=='__main__':
    unittest.main(verbosity=2)
