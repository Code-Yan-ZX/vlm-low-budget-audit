"""CPU integration gates on the real patched Qwen2.5 decoder and tiny visual tower."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from scripts.rres_repair.common import UPSTREAM, ROOT
from scripts.rres_evidence_full.glance import GlanceAdapter


def main():
    sys.path[:0] = [str(UPSTREAM / ".runtime/python"), str(UPSTREAM / "src")]
    from hawk import HawkConfig, configure_model
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(159)
    torch.set_num_threads(2)
    config = Qwen2_5_VLConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
        attention_dropout=0., rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "out_hidden_size": 32, "patch_size": 14,
                       "spatial_merge_size": 2, "temporal_patch_size": 2,
                       "window_size": 56, "fullatt_block_indexes": [1]},
        image_token_id=60, video_token_id=61, vision_start_token_id=58,
        vision_end_token_id=59, pad_token_id=0, eos_token_id=2)
    model = Qwen2_5_VLForConditionalGeneration(config).to(torch.bfloat16).eval().requires_grad_(False)
    configure_model(model, HawkConfig(keep_ratio=1., head_weights=(.25,)*4))
    def tokenize(*args, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[11, 13]]))
    engine = SimpleNamespace(model=model, processor=SimpleNamespace(tokenizer=tokenize), device="cpu")
    assets = ROOT / "Qwen_vl/outputs/rres_evidence_full/assets"

    def check(grid, mode, requested):
        _, h, w = grid
        n = h * w // 4
        ids = torch.tensor([[12, 58, *([60] * n), 59, 11, 13]])
        pixels = torch.randn(h*w, 1176)
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                      pixel_values=pixels, image_grid_thw=torch.tensor([grid]))
        expected_position, _ = model.model.get_rope_index(ids, inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
        observations = []
        def witness(_, __, kwargs):
            observations.append((kwargs["position_ids"].clone(), kwargs["cache_position"].clone()))
        def answer(*args, **kwargs):
            configure_model(model, HawkConfig(keep_ratio=1., head_weights=(.25,)*4))
            hook = model.model.language_model.register_forward_pre_hook(witness, with_kwargs=True)
            try:
                with torch.inference_mode():
                    result = model.generate(**inputs, do_sample=False, min_new_tokens=2, max_new_tokens=2)
            finally:
                hook.remove()
            stats = model.model._hawk_last_stats
            return dict(status="complete", initial_visual_tokens=n, actual_keep_tokens=stats["kept_visual_tokens"],
                        runtime_integrity={"actual_K_matches_ceil": False}, sequence=result)
        engine.answer = answer
        with torch.inference_mode():
            if mode == "identity":
                stock = answer()["sequence"]
                observations.clear()
            row = GlanceAdapter(engine, assets, mode).answer("fixture", "fixture", question="fixture",
                                                              keep_tokens=requested, gate_mode=True)
        kept = model.model._hawk_generation_state["keep_indices"]
        k = n if mode == "identity" else requested
        assert row["sequence"].shape[1] == 5 + k + 2
        assert len(observations) == 2
        assert torch.equal(observations[0][0], expected_position.index_select(2, kept))
        assert torch.equal(observations[0][1], torch.arange(k + 5))
        assert torch.equal(observations[1][0], expected_position[:,:,-1:] + 1)
        assert all(row["runtime_integrity"].values())
        if mode == "identity":
            assert torch.equal(stock, row["sequence"])
        if h*w >= 4096 and mode != "identity":
            assert len(row["glance"]["actual_patch_embed_counts"]) == 2
            assert row["glance"]["pass2_patches"] <= 16 * row["glance"]["zoom_cells"]
        print(grid, mode, "ok", row["glance"]["actual_patch_embed_counts"], "LLM K", k)

    check([1, 8, 10], "identity", 20)
    check([1, 8, 10], "cosine", 6)
    check([1, 62, 68], "cosine", 220)
    check([1, 62, 68], "diversity", 220)


if __name__ == "__main__":
    main()
