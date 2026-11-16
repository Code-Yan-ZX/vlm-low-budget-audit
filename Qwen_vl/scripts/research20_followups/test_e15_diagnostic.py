"""CPU gates for tensor-only reconstruction; no full model or GPU allocation."""
import types
import unittest

import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer

from scripts.research20_followups.e15_diagnostic import clone_stored_layer_fp32


class ParentTrap:
    copied=0

    def __deepcopy__(self,memo):
        type(self).copied+=1
        raise AssertionError('Parent or runtime dispatch closure must not be copied')

    def bound_forward(self,*args,**kwargs):
        raise AssertionError('The source instance-bound runtime forward must not be copied')


class TinyLayer(torch.nn.Module):
    def __init__(self,config,layer_idx):
        super().__init__()
        self.self_attn=types.SimpleNamespace(config=config,layer_idx=layer_idx)
        self.proj=torch.nn.Linear(config.hidden,config.hidden)
        self.register_buffer('counter',torch.tensor(2,dtype=torch.int64))

    def forward(self,x):return self.proj(x)


class E15CloneGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_two_clones_copy_only_state_and_leave_parent_source_untouched(self):
        source=TinyLayer(types.SimpleNamespace(hidden=4),3).to(torch.bfloat16).eval()
        parent=ParentTrap();ParentTrap.copied=0
        # Mirrors unregistered runtime closure/bound method/Accelerate state.
        source.forward=parent.bound_forward
        source._hf_hook=types.SimpleNamespace(owner=parent)
        source._old_forward=parent.bound_forward
        source.register_forward_hook(lambda *args:parent.bound_forward())
        before={k:v.clone() for k,v in source.state_dict().items()}
        first,a=clone_stored_layer_fp32(source,device='cpu')
        second,b=clone_stored_layer_fp32(source,device='cpu')
        self.assertEqual(ParentTrap.copied,0)
        self.assertFalse(hasattr(first,'_hf_hook'));self.assertFalse(hasattr(first,'_old_forward'))
        self.assertIs(first.forward.__self__,first);self.assertFalse(first._forward_hooks)
        self.assertTrue(a['stored_state_exact'] and a['target_equals_stored_cast'])
        self.assertEqual(a['constructor_allocated_weight_storage_bytes'],0)
        self.assertEqual(a['cpu_staging_bytes'],b['cpu_staging_bytes'])
        for key,original in before.items():
            self.assertTrue(torch.equal(source.state_dict()[key],original))
            expected=original.float() if original.is_floating_point() else original
            self.assertTrue(torch.equal(first.state_dict()[key],expected))
            self.assertTrue(torch.equal(second.state_dict()[key],expected))
            self.assertNotEqual(first.state_dict()[key].data_ptr(),second.state_dict()[key].data_ptr())
            self.assertNotEqual(source.state_dict()[key].data_ptr(),first.state_dict()[key].data_ptr())
        self.assertEqual(source.proj.weight.dtype,torch.bfloat16)
        self.assertEqual(first.proj.weight.dtype,torch.float32)

    def test_actual_native_layer_strict_weights_and_forward_class(self):
        config=Qwen3VLTextConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=4,
            num_attention_heads=4,num_key_value_heads=2,head_dim=4)
        config._attn_implementation='sdpa'
        source=Qwen3VLTextDecoderLayer(config,layer_idx=3).to(torch.bfloat16).eval()
        source._hf_hook=types.SimpleNamespace(owner=ParentTrap())
        cloned,audit=clone_stored_layer_fp32(source,device='cpu')
        self.assertIs(type(cloned),Qwen3VLTextDecoderLayer)
        self.assertIs(cloned.forward.__func__,Qwen3VLTextDecoderLayer.forward)
        self.assertEqual(audit['state_tensor_count'],len(source.state_dict()))
        self.assertEqual(audit['fp32_resident_state_bytes'],2*audit['stored_state_bytes'])
        self.assertTrue(all(torch.equal(v.float(),cloned.state_dict()[k]) for k,v in source.state_dict().items()))
        self.assertTrue(all(not p.requires_grad for p in cloned.parameters()))

    def test_unexpected_or_wrong_shape_state_fails_before_partial_load(self):
        source=TinyLayer(types.SimpleNamespace(hidden=4),0).to(torch.bfloat16)
        source.register_parameter('unexpected',torch.nn.Parameter(torch.ones(2,dtype=torch.bfloat16)))
        with self.assertRaisesRegex(ValueError,'keys differ'):clone_stored_layer_fp32(source,'cpu')
        del source.unexpected
        source.proj.weight=torch.nn.Parameter(torch.zeros(5,4,dtype=torch.bfloat16))
        with self.assertRaisesRegex(ValueError,'shape differs'):clone_stored_layer_fp32(source,'cpu')


if __name__=='__main__':unittest.main()
