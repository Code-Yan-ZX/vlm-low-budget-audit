"""CPU regressions for the real Qwen decoder's prefill and cached branches."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from scripts.rres_repair.common import UPSTREAM

from .runtime import Transplant, shared_branch


class TokenBranchTests(unittest.TestCase):
    def test_eos_is_part_of_token_comparison(self):
        self.assertEqual(shared_branch([6, 2], [6, 7, 2]), ((6,), 2, 7))
        self.assertEqual(shared_branch([6, 2], [6, 2]), ((6, 2), None, None))
        with self.assertRaises(ValueError):
            shared_branch([6], [6, 7, 2])


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(UPSTREAM) / ".runtime/python"))
        import torch
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLTextConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLTextModel

        cls.torch = torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        torch.manual_seed(701)
        language = Qwen2_5_VLTextModel(Qwen2_5_VLTextConfig(
            vocab_size=23, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, attn_implementation="sdpa",
            initializer_range=.18,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        )).eval()
        linear = torch.nn.Linear(32, 23, bias=False).eval()
        engine = SimpleNamespace(torch=torch, model=SimpleNamespace(
            model=SimpleNamespace(language_model=language), lm_head=linear))

        class Fixture(Transplant):
            def _answer(self, item, arm, deadline):
                activations = item[arm]
                n = activations.size(1)
                ids, cache = [], None
                for step in range(self.cap):
                    if step:
                        activations = self.language.embed_tokens(torch.tensor([[ids[-1]]]))
                    positions = (torch.arange(n) if step == 0 else torch.tensor([n + step - 1]))
                    text_positions = positions - (1 if arm == "B" else 0)
                    result = self.language(
                        inputs_embeds=activations, past_key_values=cache, use_cache=True,
                        cache_position=positions, position_ids=text_positions.reshape(1, 1, -1).expand(3, 1, -1),
                        attention_mask=torch.ones(1, n + step, dtype=torch.long),
                    )
                    cache = result.past_key_values
                    scores = self.engine.model.lm_head(result.last_hidden_state)
                    ids.append(int(scores[0, -1].argmax().item()))
                return {"output_token_ids": ids, "low_rgb_sha256": "same", "rendered_prompt": "fixture",
                        "eos_token_ids": [26], "kept_prompt_tokens": n, "original_prompt_tokens": n,
                        "runtime": {"cache_sequence_length": cache.get_seq_length()},
                        "input_ids_sha256": arm, "rgb_sha256": arm, "image_grid_thw": [1, n, 1],
                        "actual_keep_tokens": n - 2}

        cls.runtime = Fixture(engine, cap=3)
        cls.examples = {}
        with torch.inference_mode():
            low = torch.randn(1, 8, 32)
            low_ids = cls.runtime._answer({"A": low}, "A", None)["output_token_ids"]
            for _ in range(128):
                wide = torch.cat((torch.randn(1, 7, 32), low[:, -2:]), dim=1)
                teacher_ids = cls.runtime._answer({"B": wide}, "B", None)["output_token_ids"]
                prefix, native, _ = shared_branch(low_ids, teacher_ids)
                if native is not None:
                    cls.examples.setdefault(len(prefix), {"A": low, "B": wide})
                if 0 in cls.examples and 1 in cls.examples:
                    break

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.threads)

    def check_one_shot(self, expected_step):
        pair = self.runtime.prepare(self.examples[expected_step], None)
        self.assertEqual(len(pair.prefix), expected_step)
        self.assertEqual(pair.branch["teacher_cache_slot"], pair.branch["native_cache_slot"] + 1)
        self.assertEqual(pair.branch["teacher_text_mrope"], pair.branch["native_text_mrope"])
        scan = self.runtime.scan(pair, None)
        self.assertEqual(len(scan["heads"]), 12)
        for head in scan["heads"]:
            coordinate = [(head["layer"], head["head"])]
            patched = self.runtime.patch(pair, coordinate, None)
            receipt = patched["patch"]["layers"][str(head["layer"])]
            self.assertEqual(receipt["actual_sha256"], receipt["source_sha256"])
            self.assertTrue(receipt["other_positions_and_heads_unchanged"])
            self.assertEqual(receipt["selected_shape"], [1, 8])
            self.assertEqual(patched["patch"]["query_forward_index"], expected_step)
            self.assertEqual(patched["output_token_ids"][:expected_step], list(pair.prefix))
            self.assertAlmostEqual(patched["patch"]["prediction"]["margin"], head["margin"], places=5)
        identity = self.runtime.patch(pair, [(0, 0), (2, 1)], None, source="native")
        self.assertTrue(identity["patch"]["branch_logits_equal_native"])
        self.assertEqual(identity["output_token_ids"], pair.native["output_token_ids"])

    def test_prefill_branch(self):
        self.check_one_shot(0)

    def test_cached_branch(self):
        self.check_one_shot(1)


if __name__ == "__main__":
    unittest.main()
