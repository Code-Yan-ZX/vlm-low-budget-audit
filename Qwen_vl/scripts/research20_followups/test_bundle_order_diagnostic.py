"""CPU-only semantic/identity/recovery gates; never loads a model."""
import copy
from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from scripts.research20_followups import bundle_order_diagnostic as d


def source():
    q=['alpha?', 'beta?', 'gamma?']
    return dict(item_id='original',parent_id='parent',image_sha256='image',dataset='DocVQA_TRAIN',
        bundle_questions=q,bundle_answers=[['A'],['B'],['C']],answers=['A'],
        question=d.HEADER+'\n'.join(f'{i+1}. {v}' for i,v in enumerate(q)))


def state(n=4,start=2,suffix=3,h=2,layers=2):
    length=start+n+suffix
    class Cache(NS):
        def get_seq_length(self):return self.layers[0].keys.shape[-2]
    cache=Cache(layers=[NS(keys=torch.arange(h*length*3,dtype=torch.float64).reshape(1,h,length,3)+1000*i,
                         values=torch.arange(h*length*3,dtype=torch.float64).reshape(1,h,length,3)+2000*i+3) for i in range(layers)])
    return NS(cache=cache,lk=length,rope_delta=21-length,prefill_max_pos=20,
        logits=torch.tensor([[1.,5.,2.]]),positions_prefill=torch.arange(length)[None,None].expand(3,1,-1),ds_lengths=[n]*3),dict(img_start=start,img_end=start+n,ids=torch.arange(length)[None])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_question_answer_mapping_and_official_score(self):
        s=source()
        for order in d.ORDERS:
            i=d.permute_item(s,order)
            self.assertEqual(i['bundle_answers'],[s['bundle_answers'][j] for j in order])
            text='\n'.join(f'{k+1}. {s["bundle_answers"][j][0]}' for k,j in enumerate(order))
            score,detail=d.data.score(i,text)
            self.assertEqual(score,1);self.assertEqual(detail['parts'],[1,1,1])
            self.assertEqual([x['original_question_index'] for x in i['slot_map']],list(order))
        self.assertEqual(d.permute_item(s,d.ORDERS[0])['question'],s['question'])
        with self.assertRaises(ValueError):d.permute_item(s,(2,1,0))

    def test_exact_manifest_roster_27_unique_keys_no_confirm(self):
        c=d.configuration(d.RUN)
        self.assertEqual(len(d.expected(c)),27)
        self.assertEqual([i['parent_id'] for i in c['items'][::3]],['jyxf0227','rtdv0228','zhhd0227'])
        self.assertFalse(c['confirmation_used'])
        self.assertTrue(all(len(i['bundle_answers'])==3 for i in c['items']))

    def test_per_head_gather_preserves_current_text_logits_and_positions(self):
        s,p=state();old=copy.deepcopy(s);logits=s.logits;positions=s.positions_prefill
        indices=[[[0,2],[1,3]],[[1,3],[0,2]]]
        _,a=d.compact_fixed(s,p,indices)
        for l,ix in enumerate(indices):
            for h,head in enumerate(ix):
                seq=[0,1]+[2+i for i in head]+[6,7,8]
                self.assertTrue(torch.equal(s.cache.layers[l].keys[:,h],old.cache.layers[l].keys[:,h,seq]))
                self.assertTrue(torch.equal(s.cache.layers[l].values[:,h],old.cache.layers[l].values[:,h,seq]))
        self.assertIs(s.logits,logits);self.assertIs(s.positions_prefill,positions)
        self.assertEqual(s.lk,7);self.assertEqual(s.rope_delta,14)
        self.assertEqual(s.lk+s.rope_delta,21)
        self.assertEqual(a['current_text_kv_bitwise_preserved_per_layer'],[True,True])

    def test_full_budget_is_bitwise_null_and_fresh_prompt_is_not_old_cache(self):
        s,p=state();old=copy.deepcopy(s)
        d.compact_fixed(s,p,[[list(range(4))]*2]*2)
        self.assertEqual(s.lk,old.lk);self.assertEqual(s.rope_delta,old.rope_delta)
        for a,b in zip(s.cache.layers,old.cache.layers):
            self.assertTrue(torch.equal(a.keys,b.keys));self.assertTrue(torch.equal(a.values,b.values))
        current,p=state();current.cache.layers[0].keys[:,:,6:]+=9999
        reference=current.cache.layers[0].keys[:,:,6:].clone()
        d.compact_fixed(current,p,[[[0,2],[1,3]]]*2)
        self.assertTrue(torch.equal(current.cache.layers[0].keys[:,:,4:],reference))

    def test_frozen_original_compaction_equivalence(self):
        s,p=state();old=copy.deepcopy(s)
        engine=NS(text=NS(layers=[NS(self_attn=NS(scaling=.5))]*2))
        probes={i:(torch.zeros(1,2,1,3),torch.tensor([8])) for i in range(2)}
        scores=torch.tensor([[8.,1.,6.,0.],[0.,7.,1.,9.]])
        with patch.object(d.decoder,'selection_scores',return_value=scores):
            _,audit=d.decoder.compact_cache(engine,old,probes,p,'attention_kv',2)
        _,other=d.compact_fixed(s,p,audit['per_layer_head_indices'])
        for a,b in zip(s.cache.layers,old.cache.layers):
            self.assertTrue(torch.equal(a.keys,b.keys));self.assertTrue(torch.equal(a.values,b.values))
        self.assertEqual(s.lk,old.lk);self.assertEqual(s.rope_delta,old.rope_delta)
        self.assertEqual(other['per_layer_head_indices'],audit['per_layer_head_indices'])

    def test_invalid_bank_rejected_before_mutation(self):
        s,p=state();old=s.cache.layers[0].keys
        for ix in ([[[0,0],[1,3]]]*2,[[[0,4],[1,3]]]*2,[[[0,2],[1,3]]],[[[2,0],[1,3]]]*2):
            with self.assertRaises(ValueError):d.compact_fixed(s,p,ix)
            self.assertIs(s.cache.layers[0].keys,old)

    def test_observer_records_public_last_probe_and_restores_on_failure(self):
        s,p=state();ctx=dict(V=torch.zeros(4,3),DS=[torch.zeros(4,3)]*3)
        engine=NS(tok=NS(decode=lambda ids,**kw:' '.join(map(str,ids))))
        original=d.decoder.compact_cache
        with self.assertRaisesRegex(ValueError,'sentinel'):
            with d.observe_compaction(engine,ctx,[[[0,2],[1,3]]]*2) as obs:
                probes={i:(torch.zeros(1,2,2,3),torch.tensor([7,8])) for i in range(2)}
                d.decoder.compact_cache(engine,s,probes,p,'attention_kv',2)
                self.assertEqual(obs['probes'][0]['token_ids'],[7,8])
                self.assertEqual(obs['probes'][0]['rows'],[7,8])
                self.assertEqual(obs['absolute_decode_origin'],21)
                raise ValueError('sentinel')
        self.assertIs(d.decoder.compact_cache,original)

    def test_native_decoder_fresh_frozen_token_null_on_fixture(self):
        # Runs the unchanged decoder.infer_packet and its native compaction.
        initial,p=state();p['n_vis']=4
        engine=NS(text=NS(layers=[NS(self_attn=NS(scaling=.5))]*2),
                  tok=NS(decode=lambda ids,**kw:str(ids)))
        engine.prefill=lambda *args,**kwargs:copy.deepcopy(initial)
        def decode(s,cap,ignore_eos):
            values=[int(x.values.sum())%101 for x in s.cache.layers]
            return values,str(values)
        engine.decode=decode
        ctx=dict(prep=p,V=torch.zeros(4,3),DS=[torch.zeros(4,3)]*3)
        @contextmanager
        def probes(*args,**kwargs):yield {i:(torch.zeros(1,2,1,3),torch.tensor([8])) for i in range(2)}
        with patch.object(d.decoder,'capture_queries',probes),patch.object(d.decoder,'selection_scores',return_value=torch.tensor([[8.,1.,6.,0.],[0.,7.,1.,9.]])):
            first=d.decoder.infer_packet(engine,ctx,dict(key='attention_kv',k=2),cap=10)
            with d.observe_compaction(engine,ctx,first['audit']['per_layer_head_indices']):
                fixed=d.decoder.infer_packet(engine,ctx,dict(key='attention_kv',k=2),cap=10)
        self.assertEqual(first['token_ids'],fixed['token_ids']);self.assertEqual(first['text'],fixed['text'])

    def test_failed_events_charged_unknown_cost_refuses_resume(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);p=out/'attempts/a';p.mkdir(parents=True)
            d.atomic_json(p/'activity.json',dict(state='failed',wall_seconds=7,post_load_wall_seconds=5))
            d.atomic_json(p/'events/e.json',dict(state='failed',elapsed_ms=3000))
            self.assertEqual(d.budget_used(out),5)
            d.atomic_json(p/'events/interrupted.json',dict(state='running'))
            with self.assertRaisesRegex(RuntimeError,'Unknown'):d.budget_used(out)

    def test_before_call_budget_and_failure_record(self):
        with tempfile.TemporaryDirectory() as t:
            e=d.Events(t,'cpu',0,lambda:None)
            with self.assertRaises(TimeoutError):e.call('expired',lambda:None,'test')
            self.assertEqual(list(Path(t).glob('*.json')),[])
            e.deadline=float('inf')
            def fail():raise ValueError('test failure')
            with self.assertRaises(ValueError):e.call('failed',fail,'test')
            row=json.loads(next(Path(t).glob('*.json')).read_text())
            self.assertEqual(row['state'],'failed');self.assertGreater(row['elapsed_ms'],0)

    def test_returned_raw_survives_postverify_failure_and_refuses_repeated_qa(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);attempt=out/'attempts/a';attempt.mkdir(parents=True)
            d.atomic_json(attempt/'activity.json',dict(state='failed',wall_seconds=8,post_load_wall_seconds=6))
            calls=[];checks=[]
            def verify():
                checks.append(1)
                if len(checks)>1:raise ValueError('injected post-generation verification failure')
            def generate():calls.append(1);return dict(text='answer',token_ids=[7]),dict(prompt=[1,2])
            e=d.Events(attempt/'events','cpu',float('inf'),verify)
            with self.assertRaisesRegex(ValueError,'post-generation'):
                e.call('one',generate,'natural_generation',dict(row_key='one',source_freeze_sha256='s'))
            self.assertEqual(len(calls),1)
            event=json.loads(next((attempt/'events').glob('*.json')).read_text())
            self.assertTrue(event['native_result_received']);self.assertEqual(event['state'],'failed')
            raw=json.loads(Path(event['raw_result_path']).read_text())
            self.assertEqual(raw['prediction']['token_ids'],[7]);self.assertEqual(raw['current_prompt_audit'],dict(prompt=[1,2]))
            with self.assertRaisesRegex(RuntimeError,'Uncommitted'):d.budget_used(out)
            self.assertEqual(len(calls),1)
            r=d.resource_summary(out)
            self.assertEqual(r['attempted_natural_generation_events'],1)
            self.assertEqual(r['returned_natural_generation_outputs'],1)

    def test_returned_raw_before_scoring_and_missing_row_refuses_resume(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);attempt=out/'attempts/a';attempt.mkdir(parents=True)
            d.atomic_json(attempt/'activity.json',dict(state='failed',wall_seconds=8,post_load_wall_seconds=6))
            e=d.Events(attempt/'events','cpu',float('inf'),lambda:None)
            value,event=e.call('score_failed',lambda:(dict(text='x'),dict(prompt=[1])),'natural_generation',dict(row_key='score_failed'))
            self.assertEqual(json.loads(Path(event['raw_result_path']).read_text())['prediction'],value[0])
            # Simulate an exception during metric calculation, before row commit.
            with self.assertRaisesRegex(RuntimeError,'Uncommitted'):d.budget_used(out)

    def test_complete_gate_refuses_missing_rows(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);d.atomic_json(p/'historical_references.json',{})
            c=dict(items=[],arms=d.ARMS)
            with self.assertRaises((ValueError,KeyError)):
                d.finish(p,dict(c,items=[d.permute_item(source(),d.ORDERS[0])]),dict(sha256='x'),{})

    def test_resume_checks_source_row_hash_indices_and_native_null(self):
        item=d.permute_item(source(),d.ORDERS[0]);config=dict(items=[item])
        source_key=item['item_id']+'__reselect_attention_kv'
        fixed_key=item['item_id']+'__frozen_original_indices'
        indices=[[[0,2],[1,3]]]*2
        pred=dict(token_ids=[1,2],text='x',audit=dict(per_layer_head_indices=indices))
        a=dict(arm='reselect_attention_kv',parent_id=item['parent_id'],order=[0,1,2],prediction=pred)
        with tempfile.TemporaryDirectory() as t,patch.object(d,'validate_row',lambda *args:None):
            out=Path(t);folder=out/'predictions';folder.mkdir()
            d.atomic_json(folder/(source_key+'.json'),a)
            b=dict(arm='frozen_original_indices',parent_id=item['parent_id'],order=[0,1,2],prediction=copy.deepcopy(pred),
                original_order_null=dict(token_ids_equal=True,text_equal=True,indices_equal=True),
                selection_source=dict(row_key=source_key,row_sha256=d.sha256(folder/(source_key+'.json')),indices_sha256=d.digest(indices)))
            path=folder/(fixed_key+'.json');d.atomic_json(path,b)
            self.assertEqual(len(d.load_rows(out,config,dict(sha256='x'))),2)
            b['prediction']['token_ids']=[1,9];d.atomic_json(path,b)
            with self.assertRaisesRegex(ValueError,'null'):d.load_rows(out,config,dict(sha256='x'))
            b['prediction']['token_ids']=[1,2];b['selection_source']['row_sha256']='wrong';d.atomic_json(path,b)
            with self.assertRaisesRegex(ValueError,'source payload'):d.load_rows(out,config,dict(sha256='x'))
            b['selection_source']['row_sha256']=d.sha256(folder/(source_key+'.json'))
            b['prediction']['audit']['per_layer_head_indices'][0][0]=[0,3];d.atomic_json(path,b)
            with self.assertRaisesRegex(ValueError,'indices'):d.load_rows(out,config,dict(sha256='x'))
            path.unlink();d.atomic_json(folder/'unexpected.json',a)
            with self.assertRaisesRegex(ValueError,'Unexpected'):d.load_rows(out,config,dict(sha256='x'))


if __name__=='__main__':unittest.main()
