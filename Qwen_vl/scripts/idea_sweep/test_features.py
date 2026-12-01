"""CPU provenance/acquisition tests with an explicit tiny runtime fixture."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from scripts.idea_sweep import features as f
from scripts.idea_sweep.test_resolution_training import TinyNativeEngine, tiny_prepare


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return [3+ord(char)%16 for char in text]

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[2]+self.encode(text)])}


class SeedModel(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.scalar = nn.Parameter(torch.tensor(float(seed)), requires_grad=False)
        self.checkpoint_path = "/fixture/explicitly_no_pretrained_checkpoint.pt"


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root/"run"
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.engine = TinyNativeEngine()
        self.engine.model.get_input_embeddings = self.engine.inner.get_input_embeddings
        self.engine.tok = Tokenizer()
        self.models = {f"bag{seed}": SeedModel(seed) for seed in (11, 23, 37)}
        self.items, datasets = [], {}
        for dataset in ("DocVQA_TRAIN", "TextVQA_TRAIN"):
            splits = {"fit": [], "val": [], "screen": [], "confirm": []}
            for index, role in enumerate(("fit", "fit", "val")):
                path = self.root/f"{dataset}_{index}.png"
                pixels = np.random.default_rng(index+len(self.items)).integers(0, 256, (32, 64, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(path)
                item = dict(dataset=dataset, item_id=f"{dataset}_{index}", parent_id=f"parent_{dataset}_{index}",
                            image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            question="Which value?", answers=["yes", "yes", "YES"], role=role, original_split="train")
                splits[role].append(item)
                self.items.append(item)
            # These rows must never be traversed by the teacher builder.
            splits["screen"] = [dict(self.items[-1], role="screen", item_id="forbidden_screen")]
            splits["confirm"] = [dict(self.items[-1], role="confirm", item_id="forbidden_confirm")]
            datasets[dataset] = splits
        self.manifest = dict(datasets=datasets, schema=1)
        self.events = []
        self.fail_visual_once = False
        self.has_failed = False

        def prepare(engine, item, variant="stock", side=1024):
            self.events.append(("prepare", item["item_id"]))
            self.assertNotIn("answers", item)
            context = tiny_prepare(engine, item, variant, 512)
            context["question_embeddings"] = f._embed(engine, item["question"], "cpu")
            context["message"] = [{"type": "text", "value": item["question"]}]
            context["dataset"] = item["dataset"]
            return context

        def teacher(engine, ctx, answer, wrong=None, visual_words=False):
            self.assertTrue((self.run/"cache"/"active_rosters.json").is_file())
            self.assertEqual(len([event for event in self.events if event[0] == "prepare"]), 6)
            self.events.append(("teacher", answer, visual_words, wrong))
            if self.fail_visual_once and visual_words and not self.has_failed:
                self.has_failed = True
                raise RuntimeError("fixture interruption after durable primary aliases")
            count = ctx["V"].shape[0]
            return dict(scores=torch.arange(1, count+1).float().roll(len(answer)), nll=.5,
                        word_weights=torch.ones(len(answer)) if visual_words else None)

        def scorer(model, ctx):
            scores = torch.arange(ctx["V"].shape[0]).float().roll(int(model.scalar))
            return {"scores": scores[None, None]}

        self.runtime = SimpleNamespace(prepare_context=prepare, contextual_question=lambda engine, q, depth: q*.9,
            scorer_output=scorer, teacher_map=teacher,
            stock_image=lambda engine, item, side: (Image.new("RGB", (side, side)),
                {"source_to_output": [[side/64, 0, 0], [0, side/32, 0], [0, 0, 1]]}),
            generate=lambda *args: {"text": "yes", "truncated": False}, score_item=lambda item, text: 1.)

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)
        self.temp.cleanup()

    @staticmethod
    def structure(item, affine, **kwargs):
        return {"available": False, "reason": "fixture_no_OCR", "words": [], "lines": []}

    @staticmethod
    def readability(item, metadata, allow_validation=False):
        assert allow_validation
        return {"available": False, "reason": "fixture_no_OCR_answer_match", "human_legibility_verified": False}

    @staticmethod
    def budgets(engine, context, teacher, seeds, answer):
        return {str(k): torch.cat([torch.ones(k), torch.zeros(len(teacher)-k)]) for k in (64, 128, 256)}, {
            str(k): {"answer_dependent": True, "scope": "fixture_limited_pool"} for k in (64, 128, 256)}

    def patches(self):
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch.object(f, "_runtime", return_value=self.runtime))
        stack.enter_context(patch.object(f.annotations, "build_structure_metadata", side_effect=self.structure))
        stack.enter_context(patch.object(f.annotations, "training_answer_readability", side_effect=self.readability))
        stack.enter_context(patch.object(f, "_budget_targets", side_effect=self.budgets))
        return stack

    def test_public_role_inputs_strip_labels_and_have_explicit_batch_axes(self):
        public = f._public(self.items[0])
        public["question"] = "Which is correct?\nA. red apple\nB. blue car"
        with self.patches():
            context = self.runtime.prepare_context(self.engine, public)
            inputs = f.inference_inputs(self.engine, public, context, "role_options")
        self.assertEqual(inputs["features"].shape[:3], (1, 4, 256))
        self.assertEqual(inputs["options"].shape[:2], (1, 2))
        self.assertEqual(inputs["option_mask"].dtype, torch.bool)
        stem, options = f.public_roles(public)
        self.assertEqual(stem, "Which is correct?")
        self.assertEqual(options, ["red apple", "blue car"])
        with self.assertRaises(ValueError):
            f.public_roles(dict(public, answers=["B"]))

    def test_no_options_are_empty_rather_than_fabricated(self):
        public = f._public(self.items[0])
        with self.patches():
            context = self.runtime.prepare_context(self.engine, public)
            inputs = f.inference_inputs(self.engine, public, context, 16)
        self.assertEqual(inputs["options"].shape, (1, 0, 1, 8))
        self.assertEqual(inputs["option_mask"].shape, (1, 0, 1))

    def test_broad_public_schema_uses_raw_stem_hint_and_option_values(self):
        public = dict(f._public(self.items[0]), question="Which color?", hint="Look at the arrow.",
                      options={"A": "red", "B": "blue"}, has_image=True)
        with self.patches():
            context = self.runtime.prepare_context(self.engine, f._public(self.items[0]))
            inputs = f.inference_inputs(self.engine, public, context, "role_options")
        stem, options = f.public_roles(public)
        self.assertEqual(stem, "Look at the arrow.\nWhich color?")
        self.assertEqual(options, ["red", "blue"])
        self.assertEqual(inputs["options"].shape[1], 2)

    def test_alias_frequencies_and_silver_negative_provenance_are_retained(self):
        aliases, weights, audit = f.original_aliases(dict(answers=["one", "two", "two", "two", "one", "three"]))
        self.assertEqual(aliases, ["one", "two", "three"])
        self.assertEqual(weights.tolist(), [2., 3., 1.])
        self.assertEqual(audit["original_vote_count"], 6)
        self.assertFalse(audit["equivalence_human_verified"])
        wrong, negative = f.silver_negative(dict(question="Which name?", answers=["Bob"],
            original_questions=[{"question": "Which age?", "answers": ["27"]}]))
        self.assertEqual(wrong, "27")
        self.assertTrue(negative["silver_negative"])
        self.assertFalse(negative["verified_wrong_for_current_question"])

    def test_full_cache_barrier_role_exclusion_hashes_and_resume(self):
        with self.patches():
            index = f.build_cache(self.engine, self.run, self.manifest, self.models)
            before = len(self.events)
            repeated = f.build_cache(self.engine, self.run, self.manifest, self.models)
        self.assertTrue(index["complete"])
        self.assertEqual(len(index["rows"]), 6)
        self.assertEqual(before, len(self.events))
        self.assertEqual(index, repeated)
        roster = json.loads((self.run/"cache"/"active_rosters.json").read_text())
        self.assertEqual(len(roster["active_fit"]), 2)
        self.assertEqual(len(roster["random_fit"]), 2)
        self.assertNotEqual(set(roster["active_fit"]), set(roster["random_fit"]))
        self.assertFalse(roster["selection"]["uses_answers"])
        for entry in index["rows"]:
            self.assertNotIn(entry["role"], ("screen", "confirm"))
            self.assertEqual(entry["sha256"], f._sha(entry["path"]))
            row = torch.load(entry["path"], weights_only=False)
            self.assertEqual(row["features"].dtype, torch.bfloat16)
            self.assertEqual(row["alias_weights"].tolist(), [2., 1.])
            self.assertNotIn("contrastive", row)
            self.assertNotIn("readability_mask", row)
            self.assertIn("contrastive", row["pending"])
            self.assertIn("readability_mask", row["pending"])
            self.assertEqual(set(row["variant_inputs"]), {"prompt_consistency"})

    def test_interrupted_alias_stages_resume_without_relabeling_finished_primary(self):
        self.fail_visual_once = True
        with self.patches():
            with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                f.build_cache(self.engine, self.run, self.manifest, self.models)
            self.assertFalse(json.loads((self.run/"cache"/"index.json").read_text())["complete"])
            index = f.build_cache(self.engine, self.run, self.manifest, self.models)
        self.assertTrue(index["complete"])
        # Six rows each have two aliases. The interrupted row's two completed
        # primary stages remain cached instead of being re-executed.
        ordinary = [event for event in self.events if event[0] == "teacher" and not event[2]]
        self.assertEqual(len(ordinary), 12)

    def test_completed_cache_mutation_is_detected(self):
        with self.patches():
            index = f.build_cache(self.engine, self.run, self.manifest, self.models)
            with Path(index["rows"][0]["path"]).open("ab") as stream:
                stream.write(b"mutation")
            with self.assertRaisesRegex(ValueError, "row changed"):
                f.build_cache(self.engine, self.run, self.manifest, self.models)

    def test_uniform_budget_is_exact_on_square_and_extreme_rectangles(self):
        for grid in [(32, 32), (1, 1024), (1024, 1), (17, 9)]:
            for k in (1, 16, 64, min(128, grid[0]*grid[1])):
                indices = f.uniform_keep(grid, k)
                self.assertEqual(len(indices), k)
                self.assertEqual(len(indices.unique()), k)
                self.assertGreaterEqual(int(indices.min()), 0)
                self.assertLess(int(indices.max()), grid[0]*grid[1])

    def test_real_native_budget_teacher_uses_finite_pool_and_exact_cardinality(self):
        context = tiny_prepare(self.engine, self.items[0], "stock", 512)
        teacher = torch.arange(256).float()
        seeds = torch.stack([teacher.roll(17), teacher, teacher.flip(0)])
        maps, audit = f._budget_targets(self.engine, context, teacher, seeds, "yes")
        self.assertEqual(set(maps), {"64", "128", "256"})
        for key, values in maps.items():
            self.assertEqual(int(values.sum()), int(key))
            self.assertEqual(len(audit[key]["candidate_losses"]), 3)
            self.assertTrue(audit[key]["answer_dependent"])
            self.assertIn("not_deployable", audit[key]["scope"])


if __name__ == "__main__":
    unittest.main()
