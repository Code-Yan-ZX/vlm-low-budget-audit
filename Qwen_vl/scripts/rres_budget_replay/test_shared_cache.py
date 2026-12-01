"""CPU preflight on a complete pinned tiny BF16 Qwen with native generation."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from contextlib import ExitStack
import inspect
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, sha
from .shared_cache import PairVisualCache, answer_pair, rgb_signature


class TinyEngine:
    def __init__(self):
        runtime = UPSTREAM / ".runtime/python"
        sys.path[0:0] = [str(runtime), str(UPSTREAM / "src")]
        from hawk import HawkConfig, configure_model
        from qwen_vl_utils import process_vision_info
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

        if not Path(inspect.getfile(Qwen2_5_VLForConditionalGeneration)).is_relative_to(runtime):
            raise RuntimeError("Expected the original patched Transformers runtime")
        config = Qwen2_5_VLConfig(
            vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 48, "out_hidden_size": 32,
                           "num_heads": 4, "window_size": 112, "fullatt_block_indexes": [1]},
            text_config={"vocab_size": 96, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
                         "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 256,
                         "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
            image_token_id=13, video_token_id=14, vision_start_token_id=15, vision_end_token_id=16,
            hidden_size=32, vocab_size=96, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )
        config._attn_implementation = "sdpa"
        self.model = Qwen2_5_VLForConditionalGeneration(config).to(torch.bfloat16).eval().requires_grad_(False)
        self.process_vision_info = process_vision_info
        self.processor = Qwen2VLImageProcessor()
        self.configure = lambda: configure_model(self.model, HawkConfig(keep_ratio=1.0, head_weights=(0.25,) * 4))

    def _sync(self):
        pass

    @torch.inference_mode()
    def answer(self, image_path, prompt, *, size):
        self.configure()
        width, height = size
        conversation = [[{"role": "user", "content": [
            {"type": "image", "image": "file://" + str(image_path),
             "min_pixels": width * height, "max_pixels": width * height},
            {"type": "text", "text": prompt},
        ]}]]
        images, videos = self.process_vision_info(conversation)
        assert not videos
        packet = self.processor(images=images, do_resize=False, return_tensors="pt")
        count = packet.image_grid_thw.prod(-1).item() // 4
        # Exercise shifted image slots and different suffix lengths as well as different question words.
        prefix = [20, 21] if prompt == "short" else [22, 23, 24, 25]
        ids = torch.tensor([[*prefix, 15, *([13] * count), 16, *[ord(char) % 40 + 38 for char in prompt]]])
        logits, language, vision_calls, cache_refs = [], [], [], []

        def language_input(_module, _args, kwargs):
            cached = kwargs.get("past_key_values")
            cache_refs.append(cached)
            language.append({"prior_cache_length": int(cached.get_seq_length()) if cached else 0,
                             "cache_position": kwargs["cache_position"].clone(),
                             "position_ids": kwargs["position_ids"].clone(),
                             "inputs_embeds": kwargs["inputs_embeds"].clone()})

        with ExitStack() as stack:
            stack.enter_context(self.model.model.visual.register_forward_hook(lambda *_: vision_calls.append(1)))
            stack.enter_context(self.model.model.language_model.register_forward_pre_hook(language_input, with_kwargs=True))
            stack.enter_context(self.model.lm_head.register_forward_hook(lambda _m, _a, result: logits.append(result.clone())))
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                         **packet, do_sample=False, max_new_tokens=4, min_new_tokens=4)
        return {"status": "complete", "deadline_exceeded_on_return": False, "peak_allocated_bytes": 0,
                "tokens": output[0, ids.shape[1]:].tolist(), "logits": logits, "language": language,
                "vision_bodies": len(vision_calls), "cache": cache_refs[0], "packed": packet.pixel_values}


class SharedCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(227)
        cls.engine = TinyEngine()

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "photo.png"
        pixels = [(10 + x % 130, 25 + y % 160, (x*y+21) % 256) for y in range(84) for x in range(112)]
        image = Image.new("RGB", (112, 84))
        image.putdata(pixels)
        image.save(self.source)

    def options(self, prompts, sizes, keep):
        return [{"image_path": self.source, "prompt": prompt, "options": {"size": size},
                 "keep_for_next": retain} for prompt, size, retain in zip(prompts, sizes, keep, strict=True)]

    def check_generation_identity(self, expected, actual):
        self.assertEqual(actual["tokens"], expected["tokens"])
        self.assertEqual(len(actual["tokens"]), 4)
        self.assertEqual(len(actual["logits"]), len(expected["logits"]))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(actual["logits"], expected["logits"], strict=True)))
        for a, b in zip(actual["language"], expected["language"], strict=True):
            self.assertEqual(a["prior_cache_length"], b["prior_cache_length"])
            for key in ("cache_position", "position_ids", "inputs_embeds"):
                self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertEqual(actual["language"][0]["prior_cache_length"], 0)
        self.assertEqual(actual["language"][0]["cache_position"][0].item(), 0)
        self.assertTrue(all(torch.equal(a, b) for pair_a, pair_b in zip(actual["cache"], expected["cache"], strict=True)
                            for a, b in zip(pair_a, pair_b, strict=True)))
        self.assertTrue(torch.equal(actual["packed"], expected["packed"]))

    def test_same_real_photo_and_grid_deliver_identical_engine_processor_tokens(self):
        from transformers import AutoProcessor

        root = ROOT / "Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124"
        by_parent = defaultdict(list)
        for item in read(root / "data/manifest.json")["items"]:
            by_parent[item["parent"]].append(item)
        pair = next(by_parent[parent] for parent in sorted(by_parent) if len(by_parent[parent]) == 2
                    and len({item["question"] for item in by_parent[parent]}) == 2)
        path = pair[0]["image_path"]
        self.assertEqual(sha(path), pair[0]["image_sha256"])
        self.assertEqual(pair[0]["image_sha256"], pair[1]["image_sha256"])
        processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
        image_token_id = read(MODEL / "config.json")["image_token_id"]
        packets, image_signatures = [], []
        for item in pair:
            messages = [[{"role": "user", "content": [
                {"type": "image", "image": "file://" + path,
                 "min_pixels": item["C_pixels"], "max_pixels": item["C_pixels"]},
                {"type": "text", "text": item["prompt"]},
            ]}]]
            images, videos = self.engine.process_vision_info(messages)
            self.assertEqual(len(images), 1)
            image_signatures.append(rgb_signature(images[0]))
            rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            packet = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors="pt")
            self.assertEqual(packet.image_grid_thw.tolist(), [item["C_grid"]])
            self.assertEqual(packet.input_ids.eq(image_token_id).sum().item(), packet.image_grid_thw.prod(-1).item() // 4)
            packets.append(packet)
        self.assertEqual(image_signatures[0], image_signatures[1])
        self.assertTrue(torch.equal(packets[0].pixel_values, packets[1].pixel_values))
        self.assertFalse(torch.equal(packets[0].input_ids, packets[1].input_ids))

    def test_same_grid_hits_once_and_preserves_every_output_and_position(self):
        size = (84, 84)
        prompts = ("short", "longer actual question")
        isolated = [self.engine.answer(self.source, prompt, size=size) for prompt in prompts]
        result = answer_pair(self.engine, lambda: self.options(prompts, (size, size), (True, False)))
        first, second = result["requests"]
        self.assertEqual([first["cache"]["cache_hit"], second["cache"]["cache_hit"]], [False, True])
        self.assertEqual([first["request"]["vision_bodies"], second["request"]["vision_bodies"]], [1, 0])
        self.assertEqual(result["vision_encoder_calls"], 1)
        self.assertEqual(result["peak_cached_bytes"], first["cache"]["embedding_bytes"])
        self.assertEqual(first["cache"]["embedding_dtype"], "torch.bfloat16")
        self.assertIsNot(first["request"]["cache"], second["request"]["cache"])
        self.assertNotEqual(first["request"]["language"][0]["position_ids"].shape,
                            second["request"]["language"][0]["position_ids"].shape)
        for before, after in zip(isolated, result["requests"], strict=True):
            self.check_generation_identity(before, after["request"])
        self.assertGreaterEqual(result["pair_elapsed_seconds"], second["answer_ready_seconds"])
        self.assertGreater(second["answer_ready_seconds"], first["answer_ready_seconds"])
        self.assertNotIn("get_image_features", vars(self.engine.model.model))

    def test_different_actual_grids_do_not_share_vision_or_language_cache(self):
        prompts, sizes = ("short", "longer actual question"), ((56, 84), (84, 84))
        isolated = [self.engine.answer(self.source, prompt, size=size) for prompt, size in zip(prompts, sizes, strict=True)]
        result = answer_pair(self.engine, lambda: self.options(prompts, sizes, (True, False)))
        self.assertEqual(result["vision_encoder_calls"], 2)
        for before, after in zip(isolated, result["requests"], strict=True):
            self.assertFalse(after["cache"]["cache_hit"])
            self.check_generation_identity(before, after["request"])
        fair = answer_pair(self.engine, lambda: self.options(prompts, sizes, (False, False)))
        self.assertEqual(fair["vision_encoder_calls"], 2)
        self.assertEqual(fair["peak_cached_bytes"], 0)

    def test_same_grid_different_rgb_cannot_hit(self):
        size = (84, 84)
        different = self.source.with_name("different.png")
        Image.new("RGB", (112, 84), "magenta").save(different)
        with PairVisualCache(self.engine) as cache:
            with cache.request(keep_for_next=True) as first:
                self.engine.answer(self.source, "short", size=size)
            with cache.request(keep_for_next=False) as second:
                self.engine.answer(different, "short", size=size)
            self.assertEqual(first["actual_grid"], second["actual_grid"])
            self.assertNotEqual(first["rgb_sha256"], second["rgb_sha256"])
            self.assertFalse(second["cache_hit"])
        self.assertEqual(cache.entries, {})

    def test_exception_and_thread_rejection_restore_the_stock_methods(self):
        original_process = self.engine.process_vision_info
        original_feature = self.engine.model.model.get_image_features
        with self.assertRaisesRegex(LookupError, "forced exception"):
            with PairVisualCache(self.engine) as cache:
                def try_other_thread():
                    with cache.request(keep_for_next=True):
                        self.fail("An unrelated thread entered the serial cache context")

                with ThreadPoolExecutor(1) as pool:
                    with self.assertRaisesRegex(RuntimeError, "owning thread"):
                        pool.submit(try_other_thread).result()
                with self.assertRaisesRegex(RuntimeError, "one serial image pair"):
                    with PairVisualCache(self.engine):
                        self.fail("One model was claimed twice")
                with cache.request(keep_for_next=True):
                    self.engine.answer(self.source, "short", size=(84, 84))
                    raise LookupError("forced exception")
        self.assertIs(self.engine.process_vision_info, original_process)
        self.assertEqual(self.engine.model.model.get_image_features, original_feature)
        self.assertEqual(cache.entries, {})


if __name__ == "__main__":
    unittest.main()
