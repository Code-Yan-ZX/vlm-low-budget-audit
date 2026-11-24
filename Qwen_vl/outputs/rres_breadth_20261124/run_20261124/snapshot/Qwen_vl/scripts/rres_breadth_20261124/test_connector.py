"""CPU geometry and scale-one gates on the pinned native Qwen2.5-VL tower."""

import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from scripts.rres_repair.common import UPSTREAM

from .connector import CONNECTOR_ARMS, CONNECTOR_IDENTITY_ARMS, connector_context


class ConnectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = UPSTREAM / '.runtime/python'
        sys.path.insert(0, str(runtime))
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

        if not Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime):
            raise RuntimeError('The tests require the author-pinned Transformers package')
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        config = Qwen2_5_VLVisionConfig(depth=3, hidden_size=32, intermediate_size=64,
                                        out_hidden_size=16, num_heads=4, window_size=56,
                                        fullatt_block_indexes=[1])
        config._attn_implementation = 'sdpa'
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(293)
            cls.visual = Qwen2_5_VisionTransformerPretrainedModel(config).bfloat16().eval()
        cls.processor = Qwen2VLImageProcessor()
        rng = np.random.default_rng(419)
        cls.low = Image.fromarray(rng.integers(0, 256, size=(140, 84, 3), dtype=np.uint8))
        cls.dense = cls.low.resize((168, 280), Image.Resampling.BICUBIC)

    @torch.inference_mode()
    def invoke(self, arm):
        engine = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(visual=self.visual)),
                                 processor=SimpleNamespace(image_processor=self.processor),
                                 process_vision_info=lambda _: ([self.low], None))
        original_process = engine.process_vision_info
        with connector_context(engine, arm, gate=True) as audit:
            images, _ = engine.process_vision_info(None)
            packet = self.processor(images=images, do_resize=False, return_tensors='pt')
            output = self.visual(packet.pixel_values.bfloat16(), grid_thw=packet.image_grid_thw)
        self.assertIs(engine.process_vision_info, original_process)
        self.assertNotIn('forward', vars(self.visual))
        self.assertNotIn('forward', vars(self.visual.merger))
        self.assertEqual(audit['vision_forwards'], 1)
        self.assertEqual(audit['output_tokens'], output.shape[0])
        return output, audit

    @torch.inference_mode()
    def reference(self, raster):
        packet = self.processor(images=[raster], do_resize=False, return_tensors='pt')
        return self.visual(packet.pixel_values.bfloat16(), grid_thw=packet.image_grid_thw)

    def test_identity_gates_exact(self):
        reference = self.reference(self.low)
        for arm in CONNECTOR_IDENTITY_ARMS:
            with self.subTest(arm=arm):
                actual, audit = self.invoke(arm)
                self.assertTrue(torch.equal(reference, actual))
                self.assertTrue(audit['encoder_pixels_match_native_processor'])

    def test_crossed_interfaces_and_rgb(self):
        results = {arm: self.invoke(arm) for arm in CONNECTOR_ARMS}
        native = self.reference(self.low)
        dense = self.reference(self.dense)
        dense_raster = dense.reshape(10, 6, -1)
        sparse_raster = native.reshape(5, 3, -1)
        dense_mean = torch.stack([dense_raster[2*i:2*i+2, 2*j:2*j+2].float().mean((0, 1))
                                  for i in range(5) for j in range(3)]).bfloat16()
        sparse_long = torch.stack([sparse_raster[i // 2, j // 2] for i in range(10) for j in range(6)])
        self.assertTrue(torch.equal(dense, results['connector_dense_long'][0]))
        self.assertTrue(torch.equal(sparse_long, results['connector_sparse_long'][0]))
        self.assertTrue(torch.equal(dense_mean, results['connector_dense_mean'][0]))
        for arm, (output, audit) in results.items():
            with self.subTest(arm=arm):
                prefix_long = arm.endswith('_long')
                vision_dense = arm.startswith('connector_dense_')
                self.assertEqual(output.shape[0], 60 if prefix_long else 15)
                self.assertEqual(audit['llm_grid_thw'], [1, 20, 12] if prefix_long else [1, 10, 6])
                self.assertEqual(audit['encoder_grid_thw'], [1, 20, 12] if vision_dense else [1, 10, 6])
                self.assertEqual(audit['low_rgb_sha256'], results['connector_dense_long'][1]['low_rgb_sha256'])
                if arm.startswith('connector_native_'):
                    self.assertFalse(torch.equal(native, output))
                else:
                    self.assertEqual(audit['dense_rgb_sha256'], results['connector_dense_long'][1]['dense_rgb_sha256'])

    @torch.inference_mode()
    def test_premerger_pool_matches_independent_spatial_reference(self):
        features = []
        handle = self.visual.merger.register_forward_pre_hook(lambda _, args: features.append(args[0]))
        try:
            self.reference(self.dense)
        finally:
            handle.remove()
        dense_window, _ = self.visual.get_window_index(torch.tensor([[1, 20, 12]]))
        coarse_window, _ = self.visual.get_window_index(torch.tensor([[1, 10, 6]]))
        self.assertFalse(torch.equal(coarse_window, torch.arange(coarse_window.numel())))
        dense_groups = features[0].reshape(60, 4, -1)[dense_window.argsort()]
        coarse_raster = dense_groups.reshape(10, 6, 4, -1).float().mean(2).bfloat16()
        ordered = torch.stack([coarse_raster[2*i+di, 2*j+dj]
                               for location in coarse_window.tolist()
                               for i, j in [divmod(location, 3)] for di in range(2) for dj in range(2)])
        expected = self.visual.merger(ordered)[coarse_window.argsort()]
        actual, _ = self.invoke('connector_dense_premerger')
        self.assertTrue(torch.equal(expected, actual))


if __name__ == '__main__':
    unittest.main()
