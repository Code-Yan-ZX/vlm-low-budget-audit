"""CPU integration with the actual native gold-batch builder and real processor.

Tiny frozen modules replace the expensive pretrained weights; no downloads.
These tests establish training plumbing, not research performance.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from scripts.idea_sweep.resolution import transform_image
from scripts.idea_sweep.resolution_training import (
    FourStreamAdapter, _masks, adapted_context, independent_visibility,
    load_trained_input, patchify_normalized, processor_identity_gate,
    resizer_pixel_values, train_input_adapter, unpatchify_normalized,
    numeric_negative, numeric_margin_loss,
)


class TinyText(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 8)
        self.config = SimpleNamespace(attention_dropout=0.)

    def gradient_checkpointing_enable(self, **kwargs):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False

    def forward(self, inputs_embeds, attention_mask, position_ids,
                visual_pos_masks, deepstack_visual_embeds, use_cache):
        assert use_cache is False
        hidden = inputs_embeds.clone()
        visual_slots = visual_pos_masks[0].nonzero(as_tuple=True)[0]
        for stream in deepstack_visual_embeds:
            hidden = hidden.index_add(1, visual_slots, stream[None] * .2)
        hidden = hidden + position_ids[0].unsqueeze(-1).to(hidden) * .0001
        count = torch.arange(1, hidden.shape[1]+1, device=hidden.device).view(1, -1, 1)
        hidden = hidden.cumsum(1) / count
        return SimpleNamespace(last_hidden_state=self.projection(hidden).tanh())


class TinyVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(1536, 8)

    def forward(self, pixels, grid_thw):
        grouped = pixels.reshape(-1, 4, 1536).mean(1)
        visual = self.projection(grouped).tanh()
        return visual, [visual*.4, visual*.6, visual*.8]


class TinyInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(19, 8)
        self.language_model = TinyText()
        self.visual = TinyVisual()

    def get_input_embeddings(self):
        return self.embedding


class TinyNativeEngine:
    def __init__(self):
        torch.manual_seed(12)
        self.model = nn.Module()
        self.model.inner = TinyInner()
        self.model.lm_head = nn.Linear(8, 19)
        self.inner = self.model.inner
        self.text = self.inner.language_model
        self.tok = SimpleNamespace(encode=lambda answer, add_special_tokens=False: [3+ord(char)%16 for char in answer])
        self.vlm = SimpleNamespace(processor=SimpleNamespace(image_processor=Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, temporal_patch_size=2)))
        self.model.eval().requires_grad_(False)

    def positions_full(self, prep):
        positions = torch.arange(prep["ids"].shape[1]).view(1, 1, -1).expand(3, 1, -1)
        return positions, torch.zeros(1, 1, dtype=torch.long)


def tiny_prepare(engine, item, variant, side):
    with Image.open(item["image_path"]) as image:
        # Only the input resolution changes here; the actual gold-batch builder
        # sees the resulting native spans and preserved spatial positions.
        output, metadata = transform_image(image, "once_bicubic", budget=(side//32)**2)
    inputs = engine.vlm.processor.image_processor(images=output, do_resize=False, return_tensors="pt")
    pixels, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    n = side*side//1024
    ids = torch.tensor([[2]+[1]*n+[4, 5]])
    prep = dict(ids=ids, gthw=grid, img_start=1, img_end=1+n, n_vis=n, pv=pixels)
    with torch.no_grad():
        visual, deepstack = engine.inner.visual(pixels, grid_thw=grid)
    return dict(prep=prep, V=visual, DS=deepstack, sampling=metadata)


class ResolutionTrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.engine = TinyNativeEngine()
        self.items = []
        for index, role in enumerate(["fit", "fit", "val"]):
            pixels = np.random.default_rng(index).integers(0, 256, (32+index*3, 64+index, 3), dtype=np.uint8)
            path = self.root/f"image_{index}.png"
            Image.fromarray(pixels).save(path)
            self.items.append(dict(dataset="DocVQA_TRAIN", item_id=f"question_{index}", parent_id=f"parent_{index}",
                                   image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   question="Which value?", answers=["yes"], role=role))

    def tearDown(self):
        torch.set_num_threads(self.threads)
        self.directory.cleanup()

    def test_patch_order_and_normalisation_match_installed_processor(self):
        gate = processor_identity_gate(self.engine)
        self.assertTrue(gate["pixel_values_allclose"])
        self.assertTrue(gate["pixel_values_roundtrip_bitwise"])
        image = torch.randn(1, 3, 64, 96, requires_grad=True)
        patches = patchify_normalized(image)
        recovered = unpatchify_normalized(patches, torch.tensor([[1, 4, 6]]))
        self.assertTrue(torch.equal(image, recovered))
        recovered.square().sum().backward()
        self.assertTrue(torch.equal(image.grad, image.detach()*2))

    def test_ordinary_kd_updates_only_adapters_and_saves_real_checkpoint(self):
        before = {key: value.clone() for key, value in self.engine.model.state_dict().items()}
        summary = train_input_adapter(self.engine, self.items[:2], self.items[2:], tiny_prepare,
                                      self.root/"ordinary", "ordinaryKD", 23, 3,
                                      side=32, learning_rate=.02, checkpointing=True)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["optimizer_updates"], 3)
        self.assertTrue(summary["identity_gate"]["initial_four_streams_bitwise"])
        self.assertTrue(summary["parameter_gradients_none"])
        self.assertTrue(all(torch.equal(before[key], value) for key, value in self.engine.model.state_dict().items()))
        module, config = load_trained_input(summary["checkpoint"])
        self.assertEqual(config["kind"], "ordinaryKD")
        context = tiny_prepare(self.engine, self.items[2], "once_bicubic", 32)
        changed = adapted_context(self.engine, context, module, config["kind"])
        self.assertFalse(torch.equal(changed["V"], context["V"]))
        self.assertEqual(changed["prep"], context["prep"])
        self.assertEqual(len(summary["validation_after"]), 1)

    def test_missing_visibility_labels_are_explicitly_blocked_before_gpu_work(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("Missing-label route must not generate teacher outputs")
        for kind in ("visibilityKD", "randommaskKD"):
            summary = train_input_adapter(self.engine, self.items[:2], self.items[2:], forbidden,
                                          self.root/kind, kind, 1, 2, side=32)
            self.assertEqual(summary["status"], "blocked_missing_independent_labels")
            self.assertEqual(summary["optimizer_updates"], 0)
            self.assertIsNone(summary["checkpoint"])

    def test_visibility_train_and_random_control_match_token_exposures(self):
        items = [dict(item, readability_mask=index != 1,
                      readability_source="original_annotation_OCR_fontsize_silver") for index, item in enumerate(self.items)]
        records = [dict(tokens=3, item=item) for item in items[:2]]
        visible = _masks(records, "visibilityKD", 3, "readability_mask")
        random = _masks(records, "randommaskKD", 3, "readability_mask")
        self.assertEqual(sum(int(x.sum()) for x in visible), sum(int(x.sum()) for x in random))
        summary = train_input_adapter(self.engine, items[:2], items[2:], tiny_prepare,
                                      self.root/"visibility", "visibilityKD", 3, 2, side=32, checkpointing=False)
        self.assertEqual(summary["fit_eligible_tokens"], 3)
        self.assertEqual(summary["fit_answer_tokens"], 6)
        self.assertEqual(summary["status"], "complete")

    def test_confirm_items_and_source_overlap_are_rejected(self):
        with self.assertRaises(ValueError):
            train_input_adapter(self.engine, [dict(self.items[0], role="confirm")], self.items[2:], tiny_prepare,
                                self.root/"bad", "ordinaryKD", 1, 1)
        leaked = dict(self.items[0], role="val", item_id="another_question")
        with self.assertRaises(ValueError):
            train_input_adapter(self.engine, self.items[:2], [leaked], tiny_prepare,
                                self.root/"bad", "ordinaryKD", 1, 1)

    def test_readability_source_cannot_be_target_model_predictions(self):
        with self.assertRaises(ValueError):
            independent_visibility(dict(readability_mask=True, readability_source="teacher_correctness"), 3)
        with self.assertRaises(ValueError):
            independent_visibility(dict(readability_mask=.8, readability_source="annotation_silver"), 3)

    def test_resizer_native_graph_updates_prefilter_and_preserves_base_model(self):
        before = {key: value.clone() for key, value in self.engine.model.state_dict().items()}
        summary = train_input_adapter(self.engine, self.items[:2], self.items[2:], tiny_prepare,
                                      self.root/"resizer", "discriminative_resizer", 11, 2,
                                      side=32, hidden=4, checkpointing=True, learning_rate=.01)
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["identity_gate"]["initial_pixel_values_bitwise"])
        self.assertTrue(summary["identity_gate"]["initial_logits_bitwise"])
        module, config = load_trained_input(summary["checkpoint"])
        context = tiny_prepare(self.engine, self.items[0], "once_bicubic", 32)
        packed, _ = resizer_pixel_values(self.engine, context, self.items[0], module)
        self.assertFalse(torch.equal(packed, context["prep"]["pv"]))
        self.assertGreater(summary["history"][0]["gradient_norm"], 0)
        self.assertTrue(all(torch.equal(before[key], value) for key, value in self.engine.model.state_dict().items()))

    def test_completed_run_can_resume_without_extra_updates(self):
        first = train_input_adapter(self.engine, self.items[:2], self.items[2:], tiny_prepare,
                                    self.root/"resume", "ordinaryKD", 4, 2, side=32, checkpointing=False)
        second = train_input_adapter(self.engine, self.items[:2], self.items[2:], tiny_prepare,
                                     self.root/"resume", "ordinaryKD", 4, 2, side=32, checkpointing=False)
        self.assertEqual(first["history"], second["history"])
        self.assertEqual(len(second["history"]), 2)
        self.assertEqual(json.loads((self.root/"resume"/"summary.json").read_text())["status"], "complete")

    def test_silver_numeric_candidate_requires_digit_change_and_excludes_alias_values(self):
        self.assertIsNone(numeric_negative(dict(answers=["yes"])))
        self.assertEqual(numeric_negative(dict(answers=["12.3"], silver_numeric_negative="12.8")), "12.8")
        for item in [dict(answers=["12.3", "12.80"], silver_numeric_negative="12.8"),
                     dict(answers=["12.3"], silver_numeric_negative="122.3"),
                     dict(answers=["12.3"], silver_numeric_negative="-2.3"),
                     dict(answers=["yes"], silver_numeric_negative="no!")]:
            with self.assertRaises(ValueError):
                numeric_negative(item)

    def test_numeric_margin_changes_correct_wrong_gradients(self):
        correct = torch.tensor(1., requires_grad=True)
        wrong = torch.tensor(1.2, requires_grad=True)
        baseline = correct.square()
        ordinary_grad = torch.autograd.grad(baseline, correct, retain_graph=True)[0]
        combined = baseline + .2*numeric_margin_loss(correct, wrong)
        correct_grad, wrong_grad = torch.autograd.grad(combined, (correct, wrong))
        self.assertGreater(correct_grad.item(), ordinary_grad.item())
        self.assertLess(wrong_grad.item(), 0)

    def test_discriminative_resizer_adds_real_native_wrong_answer_margin_with_coverage(self):
        items = [dict(item) for item in self.items]
        items[0].update(answers=["12.3"], silver_numeric_negative="12.8")
        items[2].update(answers=["4.0"], silver_numeric_negative="4.7")
        ordinary = train_input_adapter(self.engine, items[:2], items[2:], tiny_prepare,
                                       self.root/"ordinary_resizer", "ordinary_resizer", 11, 2,
                                       side=32, hidden=4, checkpointing=True, learning_rate=.01)
        discriminative = train_input_adapter(self.engine, items[:2], items[2:], tiny_prepare,
                                             self.root/"disc_resizer", "discriminative_resizer", 11, 2,
                                             side=32, hidden=4, checkpointing=True, learning_rate=.01)
        self.assertTrue(all(row["numeric_margin_loss"] == 0 for row in ordinary["history"]))
        selected = [row for row in discriminative["history"] if row["numeric_margin_applied"]]
        self.assertEqual(len(selected), 1)
        self.assertGreater(selected[0]["numeric_margin_loss"], 0)
        unselected = [row for row in discriminative["history"] if not row["numeric_margin_applied"]]
        self.assertEqual(len(unselected), 1)
        self.assertEqual(unselected[0]["numeric_margin_loss"], 0)
        self.assertEqual(discriminative["numeric_margin_coverage"], dict(fit=1, val=1, fit_total=2, val_total=1))
        self.assertNotEqual(ordinary["history"][0]["gradient_norm"], discriminative["history"][0]["gradient_norm"])
        self.assertEqual(ordinary["config"]["fit_ids"], discriminative["config"]["fit_ids"])
        module, config = load_trained_input(ordinary["checkpoint"])
        self.assertEqual(config["kind"], "ordinary_resizer")


if __name__ == "__main__":
    unittest.main()
