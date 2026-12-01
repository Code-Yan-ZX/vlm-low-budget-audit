"""CPU checks for the real pinned processor and a tiny native Qwen projection."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from scripts.rres_field_distill.runtime import Runtime, capture_rgb, stock_geometry
from scripts.rres_repair.common import MODEL, UPSTREAM


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
        import torch
        from PIL import Image
        from qwen_vl_utils import process_vision_info, smart_resize
        from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        cls.torch = torch
        config = Qwen2_5_VLConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
            attention_dropout=0., rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2]},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64,
                           'num_heads': 4, 'out_hidden_size': 32, 'patch_size': 14,
                           'spatial_merge_size': 2, 'temporal_patch_size': 2,
                           'window_size': 56, 'fullatt_block_indexes': [1]},
            image_token_id=60, video_token_id=61, vision_start_token_id=58,
            vision_end_token_id=59, pad_token_id=0, eos_token_id=2,
        )
        torch.manual_seed(42)
        model = Qwen2_5_VLForConditionalGeneration(config).to(torch.bfloat16).eval().requires_grad_(False)
        processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
        cls.engine = SimpleNamespace(
            model=model, processor=processor, torch=torch, device='cpu', Image=Image,
            smart_resize=smart_resize, process_vision_info=process_vision_info,
            HawkConfig=lambda **kwargs: kwargs, configure_model=lambda *args: None,
        )

    def test_same_rgb_ancestor_and_native_processor_does_not_resample_delivered_pixels(self):
        runtime = Runtime(self.engine)
        image_api = self.engine.Image
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'probe.png'
            size = (200, 100)
            image_api.frombytes('RGB', size, bytes(i % 233 for i in range(60_000))).save(path)
            item = {'id': 'cpu', 'image_path': str(path), 'prompt': 'What does the sign say?'}
            native, up = [runtime.prepare(item, view=view, answer='250') for view in ('native', 'up')]
            self.assertEqual(native['audit']['delivered_rgb_sha256'], up['audit']['low_rgb_sha256'])
            self.assertNotEqual(native['audit']['grid'], up['audit']['grid'])
            self.assertTrue(self.torch.equal(native['targets'], up['targets']))
            geometry = stock_geometry(self.engine.smart_resize, *size)
            budget = geometry['low_pixels']
            image = {'type': 'image', 'image': path.as_uri(), 'min_pixels': budget, 'max_pixels': budget}
            batch = [[{'role': 'user', 'content': [image, {'type': 'text', 'text': item['prompt']}]}]]
            for view in ('native', 'up'):
                (images, _), _ = capture_rgb(
                    self.engine.process_vision_info, batch, view, geometry, image_api.Resampling.BICUBIC,
                )
                processor = self.engine.processor.image_processor
                packet = processor(images=images, return_tensors='pt')
                no_resize = processor(images=images, do_resize=False, return_tensors='pt')
                self.assertTrue(self.torch.equal(packet.pixel_values, no_resize.pixel_values))

    def test_native_ce_projection_update_and_exact_restore(self):
        torch = self.torch
        runtime = Runtime(self.engine)
        ids = torch.tensor([[10, 58, *([60] * 6), 59, 11, 12, 13, 2]])
        inputs = {'input_ids': ids, 'attention_mask': torch.ones_like(ids),
                  'pixel_values': torch.randn(24, 1176), 'image_grid_thw': torch.tensor([[1, 4, 6]])}
        prepared = {'inputs': inputs, 'prompt_length': 11, 'targets': torch.tensor([[13, 2]]),
                    'audit': {'view': 'native'}}
        labels = ids.clone()
        labels[:, :11] = -100
        with torch.no_grad():
            baseline = runtime.answer_logits(prepared)
            runtime.reset_hawk()
            native = runtime.model(**inputs, labels=labels, use_cache=False).loss
            self.assertTrue(torch.equal(runtime.loss(prepared), native))
        trainable = runtime.start_projection_training()
        try:
            self.assertTrue(all(weight.dtype == torch.float32 for weight in trainable))
            with self.assertRaisesRegex(ValueError, 'native small image'):
                runtime.loss(prepared | {'audit': {'view': 'up'}})
            runtime.loss(prepared).backward()
            self.assertTrue(any(weight.grad is not None and weight.grad.abs().sum() > 0 for weight in trainable))
            torch.optim.AdamW(trainable, lr=.1).step()
            runtime.assert_frozen()
        finally:
            runtime.end_projection_training()
        try:
            self.assertTrue(all(weight.dtype == torch.bfloat16 for weight in runtime.projection.parameters()))
            self.assertFalse(torch.equal(runtime.answer_logits(prepared), baseline))
        finally:
            runtime.restore_projection()
        self.assertTrue(torch.equal(runtime.answer_logits(prepared), baseline))
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
