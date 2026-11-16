"""Tiny CPU protocol gates; synthetic caches do not establish VLM quality."""
from __future__ import annotations

import copy
import json
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.research20_followups import e20_factorial as f


class Cache:
    def __init__(self,layers):
        self.layers=layers
        self.metadata={'history':['source']}

    def get_seq_length(self):return self.layers[0].keys.shape[-2]


class MockEngine:
    """Source-dependent tensors and position-aware mutable decode bookkeeping."""
    def __init__(self,same_argmax=False,initial_eos=False):
        self.text=SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(
            o_proj=SimpleNamespace(weight=torch.zeros(4,4)))) for _ in range(2)])
        self.eos_ids={0};self.same_argmax=same_argmax;self.initial_eos=initial_eos
        self.prefill_calls=[];self.decode_calls=[]

    @staticmethod
    def keep_sequence(prep,keep):
        start,end=prep['img_start'],prep['img_end']
        keep=torch.arange(end-start) if keep is None else keep
        return torch.cat((torch.arange(start),start+keep,torch.arange(end,prep['ids'].shape[1])))

    def prefill(self,prep,V,DS,keep,deepstack=True):
        assert deepstack and len(DS)==3
        keep=torch.arange(len(V)) if keep is None else keep
        compressed=len(keep)<len(V)
        seq=self.keep_sequence(prep,keep);length=len(seq)
        # Prefix is intentionally different too, catching accidental fixed-D
        # prefixes. In a real causal prefill it can be mathematically identical,
        # but the T-source contract must not rely on that coincidence.
        layers=[]
        for index in range(2):
            base=torch.arange(1*2*9*3).reshape(1,2,9,3).float()+index*500
            keys=base[:,:,seq]+int(compressed)*1000
            layers.append(SimpleNamespace(keys=keys,values=keys+2000,
                                          metadata={'seen':[length]}))
        logits=torch.zeros(1,1,16)
        argmax=0 if self.initial_eos else 2 if self.same_argmax or not compressed else 3
        logits[...,argmax]=5+int(compressed)
        positions=(torch.arange(9)[None,None,:].expand(3,1,9)+torch.tensor([0,10,20])[:,None,None])[:,:,seq]
        self.prefill_calls.append(dict(compressed=compressed,keep=keep.tolist()))
        return SimpleNamespace(cache=Cache(layers),logits=logits,n_vis=len(keep),keep_idx=keep.clone(),
            keep_seq=seq,seq_full=9,lk=length,rope_delta=29-length,pos_mode='mrope3d',
            deepstack=True,prefill_max_pos=28,positions_prefill=positions,
            layer_calls_prefill=2,ds_lengths=[len(keep)]*3,decode_positions=[],decode_logits=[])

    def decode(self,state,cap,ignore_eos=False):
        assert not ignore_eos
        first=int(state.logits.argmax(-1).item())
        self.decode_calls.append(dict(first=first,lk=state.lk,rope_delta=state.rope_delta))
        if first in self.eos_ids:return [],''
        # Cache-dependent second token; no use of the initial logits beyond
        # argmax, matching the required natural-greedy alias relationship.
        checksum=int(sum(layer.values.sum() for layer in state.cache.layers))
        tokens=[first,4+checksum%11][:cap]
        for step in range(len(tokens)-int(len(tokens)==cap)):
            state.decode_positions.append(state.lk+step+state.rope_delta)
            for layer in state.cache.layers:
                layer.keys=torch.cat((layer.keys,torch.zeros_like(layer.keys[:,:,:1])),2)
                layer.values=torch.cat((layer.values,torch.zeros_like(layer.values[:,:,:1])),2)
            state.cache.metadata['history'].append('decode')
        return tokens,' '.join(map(str,tokens))


def context(engine):
    public=dict(dataset='DocVQA_TRAIN',item_id='synthetic',image_path='/not-read/mock.png',
                image_sha256='mock-image-sha',question='Read the public question.')
    v=torch.zeros(5,6)
    return dict(engine=engine,public=public,source_image_sha256=public['image_sha256'],
        prep=dict(img_start=2,img_end=7,n_vis=5,ids=torch.arange(9)[None]),
        V=v,DS=[v.clone() for _ in range(3)],stages_ms={'vision':1.})


def sources(engine=None,k=3):
    engine=MockEngine() if engine is None else engine
    ctx=context(engine)
    return f.build_sources(engine,ctx['public'],k,context=ctx)


class FactorialGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_all_twelve_cells_exact_tensor_sources(self):
        s=sources();keep=s['keep'];self.assertEqual(keep.tolist(),[0,2,4])
        errors=s['audit']['text_source_numerical_discrepancies']['per_layer_region_field']
        self.assertEqual(len(errors),8)
        self.assertTrue(all(not r['bitwise_equal'] and r['max_abs']==1000 for r in errors))
        for cell in f.CELLS:
            with self.subTest(cell=cell):
                st=f.compose(s,cell);ls,ts,vs=cell
                t=s[ts];v=s['C' if vs=='CK' else 'D'];end=7 if ts=='D' else 5
                vi=torch.arange(2,7) if vs=='DN' else 2+keep if vs=='DK' else torch.arange(2,5)
                for target,tl,vl in zip(st.cache.layers,t.cache.layers,v.cache.layers):
                    for attr in ('keys','values'):
                        got=getattr(target,attr);tv=getattr(tl,attr);vv=getattr(vl,attr)
                        self.assertTrue(torch.equal(got[:,:,:2],tv[:,:,:2]))
                        self.assertTrue(torch.equal(got[:,:,2:-2],vv[:,:,vi]))
                        self.assertTrue(torch.equal(got[:,:,-2:],tv[:,:,end:]))
                self.assertTrue(torch.equal(st.logits,s[ls].logits))
                self.assertEqual(st.lk,9 if vs=='DN' else 7)
                self.assertEqual(st.lk+st.rope_delta,29)
                seq=torch.arange(9) if vs=='DN' else torch.tensor([0,1,2,4,6,7,8])
                self.assertTrue(torch.equal(st.positions_prefill,s['D'].positions_prefill[:,:,seq]))

    @torch.inference_mode()
    def test_composed_mutation_and_append_cannot_change_any_source(self):
        s=sources();snapshots={key:copy.deepcopy(s[key]) for key in ('D','C')}
        for cell in f.CELLS:
            st=f.compose(s,cell)
            for layer in st.cache.layers:
                layer.keys.add_(123);layer.values.mul_(0)
                layer.keys=torch.cat((layer.keys,layer.keys[:,:,:1]),2)
                layer.values=torch.cat((layer.values,layer.values[:,:,:1]),2)
                layer.metadata['seen'].append(999)
            st.logits.add_(10);st.positions_prefill.add_(12)
            st.keep_seq.zero_();st.keep_idx.zero_();st.ds_lengths[0]=0
            st.cache.metadata['history'].append('mutated');st.decode_positions.append(-1)
        for key in ('D','C'):
            old,new=snapshots[key],s[key]
            for attr in ('logits','positions_prefill','keep_seq','keep_idx'):
                self.assertTrue(torch.equal(getattr(old,attr),getattr(new,attr)))
            self.assertEqual(old.ds_lengths,new.ds_lengths)
            self.assertEqual(old.decode_positions,new.decode_positions)
            self.assertEqual(old.cache.metadata,new.cache.metadata)
            for a,b in zip(old.cache.layers,new.cache.layers):
                self.assertTrue(torch.equal(a.keys,b.keys));self.assertTrue(torch.equal(a.values,b.values))
                self.assertEqual(a.metadata,b.metadata)

    def test_four_corner_outputs_match_frozen_functions(self):
        s=sources()
        for cell,variant in f.CORNERS.items():
            with self.subTest(variant=variant):
                candidate=f.infer_cell(s['engine'],s,cell,cap=5)
                reference=f.native_corner(s['engine'],s,variant,cap=5)
                self.assertEqual(candidate['token_ids'],reference['token_ids'])
                self.assertEqual(candidate['audit']['decode_positions'],[29,30])
        # Extra references pay 1 full + 1 hard + 1 dense-pruned + 2 graft.
        self.assertEqual(len(s['engine'].prefill_calls),7)

    def test_same_argmax_six_aliases_and_distinct_argmax_scope(self):
        s=sources(MockEngine(same_argmax=True))
        rows={f.name(c):f.infer_cell(s['engine'],s,c,cap=5) for c in f.CELLS}
        alias=f.verify_first_token_aliases(rows,s['audit']['first_argmax'])
        self.assertTrue(alias['passed']);self.assertTrue(alias['applicable']);self.assertEqual(len(alias['checks']),6)
        rows[f.name(('C','C','DK'))]['token_ids']=[14]
        self.assertFalse(f.verify_first_token_aliases(rows,s['audit']['first_argmax'])['passed'])
        self.assertFalse(f.verify_first_token_aliases({},dict(D=2,C=3))['applicable'])

    def test_no_pruning_null_collapses_all_cache_sources(self):
        s=sources(k=5);rows=[]
        first=f.compose(s,f.CELLS[0])
        for cell in f.CELLS:
            st=f.compose(s,cell)
            for a,b in zip(first.cache.layers,st.cache.layers):
                self.assertTrue(torch.equal(a.keys,b.keys));self.assertTrue(torch.equal(a.values,b.values))
            rows.append(f.infer_cell(s['engine'],s,cell,cap=5)['token_ids'])
        self.assertTrue(all(row==rows[0] for row in rows))

    def test_natural_eos_and_cap_preserve_decode_opportunity_count(self):
        for cap,expected_ids,expected_calls in ((1,1,0),(2,2,1),(5,2,2)):
            s=sources();r=f.infer_cell(s['engine'],s,('D','D','DK'),cap)
            self.assertEqual(len(r['token_ids']),expected_ids)
            self.assertEqual(r['audit']['decoded_forward_calls'],expected_calls)
            self.assertEqual(r['truncated'],cap<=2)
        s=sources(MockEngine(initial_eos=True));r=f.infer_cell(s['engine'],s,('D','D','DN'),5)
        self.assertEqual(r['token_ids'],[]);self.assertEqual(r['audit']['decoded_forward_calls'],0)

    def test_public_context_and_positions_fail_closed(self):
        engine=MockEngine();ctx=context(engine)
        with self.assertRaisesRegex(ValueError,'Public'):
            f.build_sources(engine,dict(ctx['public'],answers=['not permitted']),3,ctx)
        bad=dict(ctx,source_image_sha256='wrong')
        with self.assertRaisesRegex(ValueError,'Context'):
            f.build_sources(engine,ctx['public'],3,bad)
        original=engine.prefill
        def broken(*args,**kwargs):
            state=original(*args,**kwargs)
            if state.n_vis==3:state.positions_prefill=state.positions_prefill+1
            return state
        with patch.object(engine,'prefill',broken),self.assertRaisesRegex(ValueError,'positions'):
            f.build_sources(engine,ctx['public'],3,ctx)

    def test_original_queue_guard_and_fixed_unselected_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'coordination').mkdir()
            status=root/'coordination/supervisor_status.json'
            status.write_text(json.dumps(dict(state='phase_started',phase='timing')))
            with self.assertRaisesRegex(RuntimeError,'complete first'):f.require_original_complete(root)
            status.write_text(json.dumps(dict(state=f.DONE)))
            self.assertEqual(f.require_original_complete(root)['state'],f.DONE)
            datasets={d:dict(dev=[dict(parent_id=f'{d}-{j}',item_id=f'{d}-{j}',image_sha256=f'{d}-{j}') for j in range(3)]) for d in f.MAIN}
            bundles=[dict(parent_id=f'bundle-{j}',item_id=f'bundle-{j}',image_sha256=f'bundle-{j}',
                          dataset='DocVQA_TRAIN',bundle_answers=[['example']]) for j in range(5)]
            (root/'manifest.json').write_text(json.dumps(dict(datasets=datasets,bundles=bundles)))
            c=f.configuration(root)
            self.assertEqual(len(c['items']),9);self.assertEqual(c['quality_calls'],108)
            self.assertEqual(c['gate_reference_calls'],36);self.assertEqual(c['expected_prefill_passes_no_replay'],63)
            self.assertTrue(all(not i['parent_id'].endswith('-2') for i in c['items'][:6]))
            self.assertEqual([i['parent_id'] for i in c['items'][6:]],['bundle-0','bundle-1','bundle-2'])
            self.assertEqual([i['generation_cap'] for i in c['items']],[128]*6+[256]*3)

    def test_deadline_preserves_partial_contract(self):
        f.check_deadline(None)
        with self.assertRaises(f.BudgetExhausted):f.check_deadline(-1)

    def test_bundle_historical_identity_requires_matching_cap_and_input(self):
        from scripts.idea_sweep.storage import Store
        item=dict(context(MockEngine())['public'],parent_id='p',diagnostic_panel='bundle_doc')
        row=dict(item,status='complete',fixed_generation_length=False,token_ids=[2,4],text='2 4',
                 truncated=False,score=.5)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);store=Store(out/'results.sqlite')
            store.put('bundle',item['item_id'],'i20_method',row,256,0)
            raw=store.db.execute('SELECT payload FROM calls').fetchone()[0];store.close()
            historical=f.historical_corner(out,item,'graft',256)
            self.assertEqual(historical['raw_payload_sha256'],hashlib.sha256(raw.encode()).hexdigest())
            self.assertEqual(historical['token_ids'],[2,4])
            with self.assertRaisesRegex(RuntimeError,'exactly one'):
                f.historical_corner(out,item,'graft',128)
            with self.assertRaisesRegex(RuntimeError,'input identity'):
                f.historical_corner(out,dict(item,image_sha256='wrong'),'graft',256)
            self.assertFalse(f.historical_corner(out,dict(item,diagnostic_panel='main_dev'),'full',128)['available'])

    def test_parent_resume_keeps_rows_and_charges_only_actual_replays(self):
        from scripts.idea_sweep.storage import Store
        from scripts.context_substitution import run as old_run
        engine=MockEngine(same_argmax=True);ctx=context(engine)
        item=dict(ctx['public'],parent_id='p',answers=['2'],generation_cap=4)
        config=dict(k=3,cap=5)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);store=Store(out/'results.sqlite')
            with patch.object(f.common,'prepare',return_value=ctx), \
                 patch.object(f.data,'score',return_value=(1.,{'synthetic':True})), \
                 patch.object(old_run,'other_compute_pids',return_value=[]), \
                 patch.object(torch.cuda,'reset_peak_memory_stats'), \
                 patch.object(torch.cuda,'max_memory_allocated',return_value=0), \
                 patch.object(torch.cuda,'max_memory_reserved',return_value=0):
                first=f.run_parent(engine,item,config,out,store)
                self.assertTrue(first['complete']);self.assertEqual(store.count('factorial'),12)
                self.assertEqual({r[0] for r in store.db.execute("SELECT cap FROM calls WHERE phase='factorial'")},{4})
                before=list(store.db.execute("SELECT payload FROM calls WHERE phase='factorial' ORDER BY arm"))
                ledger=f.resource_summary(out)
                self.assertEqual(ledger['unique_completed_generation_events'],16)
                self.assertEqual(ledger['completed_prefill_passes'],7)
                self.assertEqual(ledger['candidate_replays_or_uncommitted_attempt_events'],0)
                calls=len(engine.prefill_calls)
                f.run_parent(engine,item,config,out,store)
                self.assertEqual(len(engine.prefill_calls),calls)
                # Simulate interruption after every durable QA row but before
                # committing the parent alias gate. New corner/reference calls
                # and sources must be charged, while all 12 old rows survive.
                (out/'parents'/item['item_id']/'complete.json').unlink()
                recovered=f.run_parent(engine,item,config,out,store)
                self.assertTrue(recovered['complete'])
                after=list(store.db.execute("SELECT payload FROM calls WHERE phase='factorial' ORDER BY arm"))
                self.assertEqual(before,after)
                ledger=f.resource_summary(out)
                self.assertEqual(ledger['unique_completed_generation_events'],24)
                self.assertEqual(ledger['candidate_replays_or_uncommitted_attempt_events'],4)
                self.assertEqual(ledger['completed_prefill_passes'],14)
                self.assertEqual(ledger['quality_cells_complete'],12)
                self.assertEqual(ledger['source_build_attempts_complete'],2)
            store.close()


if __name__=='__main__':unittest.main()
