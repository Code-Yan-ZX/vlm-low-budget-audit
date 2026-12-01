"""Small real-model CPU gates for the versioned official Hi-Lo loader.

Run under the author's isolated Transformers revision, with CUDA hidden. All
models here have random tiny weights; these are implementation tests, not QA.
The current host torch version is explicitly reported and not called torch2.6.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from .adapter import configure, model_module, write_patch_record, DEFAULT_UPSTREAM


def tiny_config(module, *, keep_ratio=0.5, fusion=True, backend="eager"):
    text = module.Qwen3VLTextConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128,
        rope_parameters={"rope_type": "default", "mrope_section": [1, 1, 2]},
    )
    vision = module.Qwen3VLVisionConfig(
        depth=3, hidden_size=32, intermediate_size=64, num_heads=4,
        patch_size=2, spatial_merge_size=2, temporal_patch_size=2,
        out_hidden_size=32, num_position_embeddings=16,
        deepstack_visual_indexes=[0, 1, 2],
    )
    config = module.Qwen3VLConfig(
        text_config=text.to_dict(), vision_config=vision.to_dict(),
        image_token_id=60, video_token_id=61,
        vision_start_token_id=58, vision_end_token_id=59,
    )
    config._attn_implementation = backend
    config.text_config._attn_implementation = backend
    config.vision_config._attn_implementation = backend
    configure(config, keep_ratio=keep_ratio, candidate_ratio=max(0.75, keep_ratio),
              fusion=fusion)
    return config


def tiny_inputs():
    return {
        "input_ids": torch.tensor([[1, 58, 60, 60, 60, 60, 59, 2, 3]]),
        "attention_mask": torch.ones(1, 9, dtype=torch.long),
        "pixel_values": torch.randn(16, 24),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
        "image_tensor": torch.randn(4, 48),
    }


def check_cpu(upstream: Path):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLForConditionalGeneration as Stock,
    )

    module = model_module(upstream)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    inputs = tiny_inputs()
    results = []

    def record(name, function):
        try:
            detail = function()
            results.append({"name": name, "status": "passed", "detail": detail})
        except Exception as exc:
            results.append({"name": name, "status": "failed", "error_type": type(exc).__name__,
                            "error": str(exc), "traceback": traceback.format_exc()})

    def stock_identity():
        config = tiny_config(module, keep_ratio=1.0, fusion=False)
        ours = module.Qwen3VLForConditionalGeneration(config).eval()
        stock = Stock(copy.deepcopy(config)).eval()
        stock.load_state_dict(ours.state_dict(), strict=True)
        plain = {k: v for k, v in inputs.items() if k != "image_tensor"}
        a = ours(**inputs, use_cache=True)
        b = stock(**plain, use_cache=True)
        assert torch.equal(a.logits, b.logits)
        lengths = [a.past_key_values.get_seq_length(i) for i in range(5)]
        assert lengths == [9] * 5
        decode = {"input_ids": torch.tensor([[4]]), "attention_mask": torch.ones(1, 10, dtype=torch.long),
                  "cache_position": torch.tensor([9]), "use_cache": True}
        ad = ours(**decode, past_key_values=a.past_key_values)
        bd = stock(**decode, past_key_values=b.past_key_values)
        assert torch.equal(ad.logits, bd.logits)
        gen = dict(max_new_tokens=3, do_sample=False, eos_token_id=None, pad_token_id=0)
        ag = ours.generate(**inputs, **gen)
        bg = stock.generate(**plain, **gen)
        assert torch.equal(ag, bg)
        return {"prefill_logit_max_abs": 0.0, "decode_logit_max_abs": 0.0,
                "prefill_cache_lengths": lengths, "greedy_tokens": ag[0, -3:].tolist(),
                "all_three_deepstack": True, "backend": "eager"}

    record("keep_all_no_fusion_stock_identity_prefill_cache_generate", stock_identity)

    def pruned_full():
        config = tiny_config(module)
        model = module.Qwen3VLForConditionalGeneration(config).eval()
        ds_calls = []
        original_ds = model.model.language_model._deepstack_process

        def observed_ds(hidden, mask, features):
            ds_calls.append({"sequence": hidden.shape[1], "visual_count": int(mask.sum()),
                             "feature_count": features.shape[0]})
            return original_ds(hidden, mask, features)

        model.model.language_model._deepstack_process = observed_ds
        out = model(**inputs, use_cache=True)
        assert torch.isfinite(out.logits).all()
        assert out.logits.shape == (1, 7, 64)
        lengths = [out.past_key_values.get_seq_length(i) for i in range(5)]
        assert lengths == [9, 9, 9, 7, 7]
        assert ds_calls == [{"sequence": 9, "visual_count": 4, "feature_count": 4}] * 3
        model.model.language_model._deepstack_process = original_ds
        state = out.past_key_values
        for step in range(3):
            decoded = model(input_ids=torch.tensor([[4 + step]]), past_key_values=state,
                            cache_position=torch.tensor([9 + step]),
                            attention_mask=torch.ones(1, 10 + step, dtype=torch.long), use_cache=True)
            assert decoded.logits.shape == (1, 1, 64)
            assert torch.isfinite(decoded.logits).all()
            state = decoded.past_key_values
        assert [state.get_seq_length(i) for i in range(5)] == [12, 12, 12, 10, 10]
        generated = model.generate(**inputs, max_new_tokens=3, do_sample=False,
                                   eos_token_id=None, pad_token_id=0)
        assert generated.shape == (1, 12)
        return {"prefill_shape": list(out.logits.shape), "cache_lengths": lengths,
                "deepstack_calls": ds_calls, "manual_cache_decode_steps": 3,
                "greedy_tokens": generated[0, -3:].tolist(),
                "all_logits_finite": True, "backend": "eager"}

    record("real_vision_three_deepstack_pruning_cache_generate", pruned_full)

    def deepstack_live():
        model = module.Qwen3VLTextModel(tiny_config(module).text_config).eval()
        ids = inputs["input_ids"]
        visual = ids == 60
        features = [torch.randn(4, 32) for _ in range(3)]
        kwargs = dict(input_ids=ids, input_ids_=ids, image_token_id=60,
                      image_tensor=inputs["image_tensor"], visual_pos_masks=visual, use_cache=False)
        live = model(**kwargs, deepstack_visual_embeds=features).last_hidden_state
        differences = []
        for i in range(3):
            omitted = [x if j != i else torch.zeros_like(x) for j, x in enumerate(features)]
            off = model(**kwargs, deepstack_visual_embeds=omitted).last_hidden_state
            difference = float((live - off).abs().max())
            assert difference > 1e-4
            differences.append(difference)
        return {"individual_stream_omission_max_abs": differences}

    record("all_three_deepstack_individually_live", deepstack_live)

    def sdpa_cpu():
        config = tiny_config(module, backend="sdpa")
        model = module.Qwen3VLForConditionalGeneration(config).eval()
        output = model(**inputs, use_cache=True)
        assert torch.isfinite(output.logits).all()
        generated = model.generate(**inputs, max_new_tokens=3, do_sample=False,
                                   eos_token_id=None, pad_token_id=0)
        assert generated.shape == (1, 12)
        return {"backend": "sdpa", "scope": "Real tiny CPU integration only, not FA2 or timing parity.",
                "greedy_tokens": generated[0, -3:].tolist()}

    record("real_tiny_sdpa_integration", sdpa_cpu)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output path to preserve all attempts")
    args.output.mkdir(parents=True)
    patch = write_patch_record(args.output, args.upstream)
    with torch.inference_mode():
        checks = check_cpu(args.upstream)
    import transformers
    report = {
        "kind": "CPU tiny random-weight integration, not pretrained QA reproduction",
        "upstream": str(args.upstream.resolve()), "patch": patch,
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "transformers_path": transformers.__file__},
        "matches_original_torch_2_6": False,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "pretrained_weights_loaded": False, "gpu_used": False, "training": False,
        "checks": checks,
        "all_passed": all(x["status"] == "passed" for x in checks),
        "scope_limit": "Tiny tests do not verify pretrained quality, actual A40 integration, official FA2 efficiency, or paper benchmark recipe.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
