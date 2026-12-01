"""Qualify the minimal causal repair while retaining the v1 counterexample."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from . import adapter as v1
from . import adapter_v2 as v2
from . import cpu_qualification as common


def causal_edge_check(upstream):
    old = v1.model_module(upstream)
    new = v2.model_module(upstream)
    config = common.tiny_config(new).text_config
    old_attention = old.Qwen3VLTextFlashAttentionPrePrune(config, 0)
    new_attention = new.Qwen3VLTextFlashAttentionPrePrune(config, 0)
    torch.manual_seed(0)
    q = torch.randn(1, 4, 6, 8)
    k = torch.randn(1, 2, 6, 8)
    value = torch.randn(1, 2, 6, 8)
    future = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(1, 1, 6, 6).masked_fill(future, torch.finfo(torch.float32).min)
    # Positions 0/1 have no legal selected key; position 3 has one legal and
    # one masked future key; position 5 has two legal selected keys.
    selected = torch.tensor([2, 4])
    before = old_attention._compute_selective_boost(q, k, value, selected, 1, 5, mask)
    after = new_attention._compute_selective_boost(q, k, value, selected, 1, 5, mask)
    counterexample = float(before[:, :2].abs().max())
    repaired = float(after[:, :2].abs().max())
    assert counterexample > 0
    assert repaired == 0
    assert torch.equal(before[:, [3, 5]], after[:, [3, 5]])
    return {
        "v1_all_future_query_boost_max_abs": counterexample,
        "v2_all_future_query_boost_max_abs": repaired,
        "partially_and_fully_valid_query_outputs_bit_exact_to_v1": True,
        "selected_keys": selected.tolist(),
        "all_future_query_positions": [0, 1],
        "valid_query_positions": [3, 5],
        "mask": "explicit eager float32 finite-minimum triangular causal mask",
        "scope": "Causal contribution deletion only; no re-normalization or altered legal-key weights.",
    }


def default_workpoints(upstream):
    module = v2.model_module(upstream)
    cases = []
    inputs = {
        "input_ids": torch.tensor([[1, 58] + [60] * 16 + [59, 2, 3]]),
        "attention_mask": torch.ones(1, 21, dtype=torch.long),
        "pixel_values": torch.randn(64, 24),
        "image_grid_thw": torch.tensor([[1, 8, 8]]),
        "image_tensor": torch.randn(16, 48),
    }
    for ratio, expected in [(0.1, 2), (0.2, 3)]:
        config = common.tiny_config(module, keep_ratio=ratio)
        v2.configure(config, keep_ratio=ratio, candidate_ratio=0.3, prune_layer=2)
        model = module.Qwen3VLForConditionalGeneration(config).eval()
        output = model(**inputs, use_cache=True)
        assert output.logits.shape == (1, 5 + expected, 64)
        assert torch.isfinite(output.logits).all()
        lengths = [output.past_key_values.get_seq_length(i) for i in range(5)]
        assert lengths == [21, 21, 21, 5 + expected, 5 + expected]
        generated = model.generate(**inputs, max_new_tokens=3, do_sample=False,
                                   eos_token_id=None, pad_token_id=0)
        assert generated.shape == (1, 24)
        cases.append({"keep_ratio": ratio, "candidate_ratio": 0.3,
                      "visual_input_tokens": 16, "actual_kept": expected,
                      "cache_lengths": lengths, "greedy_tokens": generated[0, -3:].tolist()})
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, default=v2.DEFAULT_UPSTREAM)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output directory to preserve attempts")
    args.output.mkdir(parents=True)
    patches = v2.write_patch_record(args.output, args.upstream)
    # Reuse the exact v1 real-model gate functions, substituting only the
    # model factory with the v2 source loader in this isolated test process.
    common.model_module = v2.model_module
    torch.set_num_threads(1)
    with torch.inference_mode():
        checks = common.check_cpu(args.upstream)
        for name, function in [("causal_counterexample_and_legal_edge_preservation", causal_edge_check),
                               ("published_10_and_20_percent_workpoints", default_workpoints)]:
            try:
                checks.append({"name": name, "status": "passed", "detail": function(args.upstream)})
            except Exception as exc:
                checks.append({"name": name, "status": "failed", "error": repr(exc),
                               "traceback": traceback.format_exc()})
    import transformers
    report = {
        "kind": "CPU tiny random-weight implementation qualification only",
        "patch": patches,
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "transformers_path": transformers.__file__},
        "matches_original_torch_2_6": False,
        "checks": checks, "all_passed": all(x["status"] == "passed" for x in checks),
        "gpu_used": False, "pretrained_weights_loaded": False, "training": False,
        "qualified_pretrained_backend": "eager pending root's real A40 identity gate",
        "fa2_qualified": False,
        "scope_limit": "No pretrained QA, no GPU timing, no exact paper-number reproduction. FA2 mask/normalization is not qualified.",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
