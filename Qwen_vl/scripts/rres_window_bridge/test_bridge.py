"""CPU gates for partition identity and a complete author-pinned tiny vision tower."""
from collections import Counter
import inspect
from pathlib import Path
import sys
import unittest

from PIL import Image
import torch

from scripts.rres_repair.common import MODEL, UPSTREAM, read
from .bridge import BLOCK, bridge_attention, candidate, cumulative, partition, repartition
from .development import BOXED, DEV_MANIFESTS


class WindowBridgeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = UPSTREAM / ".runtime/python"
        sys.path.insert(0, str(runtime))
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

        if not Path(inspect.getfile(Qwen2_5_VisionTransformerPretrainedModel)).is_relative_to(runtime):
            raise ValueError("Expected the author's pinned Transformers runtime")
        torch.set_num_threads(1)
        torch.manual_seed(319)
        cls.model_config = Qwen2_5_VLVisionConfig
        cls.model_type = Qwen2_5_VisionTransformerPretrainedModel
        cls.image_processor = Qwen2VLImageProcessor

    def test_production_stage_configuration(self):
        config = read(MODEL / "config.json")["vision_config"]
        self.assertEqual(config["depth"], 32)
        self.assertEqual(config["patch_size"], 14)
        self.assertEqual(config["spatial_merge_size"], 2)
        self.assertEqual(config["window_size"], 112)
        self.assertEqual(config["fullatt_block_indexes"], [7, 15, 23, 31])
        self.assertNotIn(BLOCK, config["fullatt_block_indexes"])

    def test_all_phases_preserve_exact_window_lengths_and_raster_ancestry(self):
        for height in (9, 10, 11, 17):
            for width in (9, 10, 11, 19):
                native = partition(height, width)
                for arm in ("identity", "horizontal", "vertical"):
                    with self.subTest(height=height, width=width, arm=arm):
                        plan = repartition(height, width, arm)
                        self.assertEqual(Counter(plan.shifted_lengths), Counter(native.lengths))
                        self.assertEqual(set(plan.before), set(range(height * width * 4)))
                        self.assertEqual(tuple(plan.before[index] for index in plan.after), tuple(range(height * width * 4)))
                        ordered = [native.cells[plan.before[index] // 4] for index in range(0, len(plan.before), 4)]
                        offsets = cumulative(plan.shifted_lengths)
                        windows = [ordered[a//4:b//4] for a, b in zip(offsets, offsets[1:])]
                        for window in windows:
                            rows, cols = zip(*(divmod(cell, width) for cell in window))
                            y0, y1, x0, x1 = min(rows), max(rows), min(cols), max(cols)
                            self.assertEqual(len(window), (y1-y0+1)*(x1-x0+1))
                            self.assertLess(y1-y0, 4)
                            self.assertLess(x1-x0, 4)

    def test_horizontal_repartition_joins_original_horizontal_neighbors(self):
        native = partition(13, 14)
        horizontal = partition(13, 14, phase_x=2)
        vertical = partition(13, 14, phase_y=1)

        def connected(view, first, second):
            ordered = [view.cells.index(row*14+col) * 4 for row, col in (first, second)]
            offsets = cumulative(view.lengths)
            return any(left <= min(ordered) <= max(ordered) < right for left, right in zip(offsets, offsets[1:]))

        self.assertFalse(connected(native, (2, 3), (2, 4)))
        self.assertFalse(connected(vertical, (2, 3), (2, 4)))
        self.assertTrue(connected(horizontal, (2, 3), (2, 4)))
        self.assertTrue(connected(native, (2, 1), (2, 2)))
        self.assertFalse(connected(horizontal, (2, 1), (2, 2)))

    def test_deployable_routing_without_boxes_or_labels(self):
        grid = {"grid": [1, 26, 28]}
        item = {"question": "what does the sign say?", "geometry": {"uniform118": grid}}
        self.assertEqual(candidate(item), ("uniform118", "horizontal"))
        self.assertEqual(candidate(item | {"question": "how many people are there?"}), ("rres20", None))
        grid["grid"] = [1, 24, 28]
        self.assertEqual(candidate(item), ("uniform118", None))

    def test_complete_tiny_tower_same_geometry_and_identity_exact(self):
        grid = [1, 20, 18]
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend), torch.inference_mode():
                config = self.model_config(depth=4, hidden_size=32, intermediate_size=64, out_hidden_size=16,
                                           num_heads=4, window_size=112, fullatt_block_indexes=[3])
                config._attn_implementation = backend
                vision = self.model_type(config).to(torch.bfloat16).eval()
                patches = torch.randn(grid[1]*grid[2], 3*2*14*14).bfloat16()
                grid_tensor = torch.tensor([grid])
                stock = vision(patches, grid_tensor)
                outputs = {}
                logs = {}
                for arm in ("identity", "horizontal", "vertical"):
                    patch_calls = []
                    handle = vision.patch_embed.register_forward_hook(lambda *_: patch_calls.append(1))
                    try:
                        with bridge_attention(vision, grid, arm, check_native_layout=True) as stats:
                            outputs[arm] = vision(patches, grid_tensor)
                    finally:
                        handle.remove()
                    self.assertEqual(patch_calls, [1])
                    self.assertEqual(stats["calls"], 1)
                    self.assertEqual(stats["vision_calls"], 1)
                    self.assertEqual(outputs[arm].shape, stock.shape)
                    self.assertEqual(stock.shape, (90, 16))
                    logs[arm] = stats["query_key_pairs"], stats["window_lengths_multiset"]
                self.assertTrue(torch.equal(outputs["identity"], stock))
                self.assertTrue(torch.equal(vision(patches, grid_tensor), stock))
                self.assertFalse(torch.equal(outputs["horizontal"], stock))
                self.assertFalse(torch.equal(outputs["vertical"], outputs["horizontal"]))
                self.assertEqual(logs["identity"], logs["horizontal"])
                self.assertEqual(logs["identity"], logs["vertical"])

    def test_actual_development_input_grids_against_the_official_windows(self):
        config = self.model_config(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=16,
                                   num_heads=4, window_size=112, fullatt_block_indexes=[])
        config._attn_implementation = "eager"
        vision = self.model_type(config).eval()
        items = [row for manifest in DEV_MANIFESTS for row in read(manifest)["items"] if row["role"] == "dev"]
        for row in read(BOXED / "manifest.json")["items"]:
            if row["role"] == "fresh":
                items.append(row | {"geometry": {"uniform118": {"grid": row["C_grid"], "pixels": row["C_pixels"]}}})
        fixtures = {}
        for item in items:
            _, action = candidate(item)
            if action:
                geometry = item["geometry"]["uniform118"]
                fixtures.setdefault(tuple(geometry["grid"]), (item["image_path"], geometry["pixels"]))
        self.assertGreater(len(fixtures), 5)
        for grid, (path, area) in sorted(fixtures.items()):
            with self.subTest(grid=grid), Image.open(path) as image:
                processor = self.image_processor(min_pixels=area, max_pixels=area)
                packet = processor(images=[image.convert("RGB")], return_tensors="pt")
                observed = tuple(packet.image_grid_thw[0].tolist())
                self.assertEqual(observed, grid)
                _, height, width = observed
                self.assertEqual(packet.pixel_values.shape[0], height*width)
                official_order, boundaries = vision.get_window_index(packet.image_grid_thw)
                stock = partition(height//2, width//2)
                self.assertEqual(tuple(official_order.tolist()), stock.cells)
                self.assertEqual(sorted(set(boundaries)), cumulative(stock.lengths))
        print(f"Verified {len(fixtures)} unique stock development grids from actual processed source images", flush=True)

    def test_wrong_actual_grid_raises_and_restores_the_stock_methods(self):
        config = self.model_config(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=16,
                                   num_heads=4, window_size=112, fullatt_block_indexes=[])
        config._attn_implementation = "eager"
        model = self.model_type(config).eval()
        right, wrong = [1, 18, 20], [1, 20, 18]
        patches = torch.randn(360, 3*2*14*14)
        attention = model.blocks[BLOCK].attn
        original_hook_count = len(model._forward_pre_hooks)
        with torch.inference_mode():
            expected = model(patches, torch.tensor([wrong]))
            with self.assertRaisesRegex(ValueError, "Actual visual input differs"):
                with bridge_attention(model, right, "horizontal"):
                    model(patches, torch.tensor([wrong]))
            self.assertEqual(len(model._forward_pre_hooks), original_hook_count)
            self.assertNotIn("forward", vars(attention))
            self.assertTrue(torch.equal(model(patches, torch.tensor([wrong])), expected))


if __name__ == "__main__":
    unittest.main()
