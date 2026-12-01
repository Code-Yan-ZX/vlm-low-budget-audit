"""Independent CPU API checks; these artificial runs are not QA experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
from unittest.mock import patch

import torch

from scripts.idea_sweep.features import inference_inputs
from scripts.idea_sweep.runtime import contextual_question
from scripts.idea_sweep.structure_screens import evaluate_role_side
from scripts.idea_sweep.train_queue import train_all
from scripts.idea_sweep.test_train_queue import cache_fixture, CONFIG
from scripts.student_broad import runtime as broad


class TinyPublicModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.embedding=torch.nn.Embedding(64,8)
    @property
    def device(self): return self.embedding.weight.device
    def get_input_embeddings(self): return self.embedding


class TinyTokenizer:
    def __call__(self,text,**kwargs):
        ids=[sum(word.encode())%64 for word in text.split()]
        return {'input_ids':torch.tensor([ids or [1]])}


def test_real_installed_qwen_text_context_layers_have_expected_shape_and_cleanup():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    cfg=Qwen3VLTextConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=2,head_dim=8,
        rope_scaling={'rope_type':'default','mrope_section':[2,1,1]})
    cfg._attn_implementation='eager'
    model=Qwen3VLTextModel(cfg).eval().requires_grad_(False)
    engine=SimpleNamespace(text=model,model=model)
    result=contextual_question(engine,torch.randn(5,16))
    assert result.shape==(5,16) and torch.isfinite(result).all()
    assert not result.requires_grad and not model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert not model.layers[1]._forward_hooks


def test_native_role_and_matched_control_keep_public_options_and_all_available_seeds():
    with tempfile.TemporaryDirectory() as directory:
        run=Path(directory);entries=cache_fixture(run)
        for entry in entries:
            path=run/entry['path'];row=torch.load(path,weights_only=True)
            row['variant_inputs']['role_options']=dict(eligible=True,
                question=row['question']+.3,question_content=row['question'][:2],
                option_embeddings=torch.randn(2,2,8),option_mask=torch.ones(2,2,dtype=torch.bool))
            torch.save(row,path);entry['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        (run/'cache/index.json').write_text(json.dumps(dict(rows=entries,complete=True)))
        trained=train_all(run,'cpu',1,(11,23,37),variants=('role_options',),budget=4,
                          model_config=CONFIG,validation_every=1)
        assert trained['counts']=={'trained':6}
        assert all(job['subset_audit']['label_scope'].startswith('synthetic MCQ') for job in trained['jobs'].values())
        model=TinyPublicModel().eval().requires_grad_(False)
        engine=SimpleNamespace(model=model,tok=TinyTokenizer())
        item=dict(dataset='AI2D_TEST',item_id='native_mcq',image_path='unused.png',image_sha256='unused',
            question='Which object is larger?',options={'A':'small cat','B':'large dog'},hint=None,
            has_image=True,parent_id='native_parent',answers=['B'],role='side')
        side=dict(datasets={'AI2D_TEST':[item]},scope='artificial API fixture')
        observed=[]
        def native_prepare(engine,public):
            assert set(public)==broad.PUBLIC_FIELDS and public['options']==item['options']
            assert 'answers' not in public
            prompt=broad.prompt_text(public)
            assert 'A. small cat' in prompt and 'B. large dog' in prompt
            ids=engine.tok(prompt)['input_ids']
            return dict(V=torch.randn(12,8),DS=[torch.randn(12,8) for _ in range(3)],
                question_embeddings=engine.model.get_input_embeddings()(ids)[0],prep={'n_vis':12})
        def checked_inputs(engine,public,ctx,variant):
            assert public['options']==item['options'] and 'answers' not in public
            assert 'has_image' not in public
            result=inference_inputs(engine,public,ctx,variant)
            if variant=='role_options': assert result['options'].shape[1]==2
            observed.append(variant)
            return result
        def native_generate(engine,ctx,keep,cap,fixed):
            assert len(keep)==4 and len(keep.unique())==4
            return dict(text='B',token_ids=[2],truncated=False,generation_ready_perf_counter=time.perf_counter(),
                actual_visual_count=4,ds_lengths=[4]*3,audit={'positions_preserved':True})
        with patch('scripts.idea_sweep.structure_screens.broad.prepare',native_prepare), \
             patch('scripts.idea_sweep.features.inference_inputs',checked_inputs), \
             patch('scripts.idea_sweep.structure_screens.runtime.generate',native_generate), \
             patch('scripts.idea_sweep.structure_screens.runtime.sync',lambda:None):
            result=evaluate_role_side(engine,run,side_manifest=side,k=4)
            assert result['status']=='complete' and len(result['jobs'])==6
            assert observed.count('role_options')==3 and observed.count(0)==3
            assert all(job['metric']['primary_score']==1. for job in result['jobs'].values())
            observed.clear()
            evaluate_role_side(engine,run,side_manifest=side,k=4)
            assert not observed  # durable results resumed; no duplicate inference
