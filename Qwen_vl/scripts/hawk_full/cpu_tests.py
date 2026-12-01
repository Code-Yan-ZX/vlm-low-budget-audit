"""Bounded CPU checks of hook semantics. Never loads a checkpoint or CUDA."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
UPSTREAM = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/upstream/HAWK"
sys.path.insert(0, str(UPSTREAM / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import torch
from hawk.config import HawkConfig
import hawk.pruning as hawk
import variants


def main():
    assert not torch.cuda.is_initialized()
    torch.manual_seed(20261118)
    source_paths = [UPSTREAM / "src/hawk/pruning.py", ROOT / "Qwen_vl/model/pruner.py",
                    ROOT / "Qwen_vl/scripts/cvpr2026_reproduction/hawk_engine.py"]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    eadp = variants.load_eadp(source_paths[1])
    original = {"score": hawk.compute_hawk_scores, "select": hawk.select_keep_indices,
                "prune": hawk.prune_qwen_prefill}
    metadata = variants.install_hooks(hawk, eadp)
    checks = []

    def check(name, condition):
        if not bool(condition):
            raise AssertionError(name)
        checks.append(name)

    heads, dim = 2, 8
    model = SimpleNamespace(config=SimpleNamespace(image_token_id=42, video_token_id=43,
        vision_end_token_id=44, vision_config=SimpleNamespace(spatial_merge_size=2)),
        language_model=SimpleNamespace(layers=[SimpleNamespace(
            input_layernorm=torch.nn.LayerNorm(dim), self_attn=SimpleNamespace(
                num_heads=heads, num_key_value_heads=1, head_dim=4,
                num_key_value_groups=2, q_proj=torch.nn.Linear(dim, 8),
                k_proj=torch.nn.Linear(dim, 4)))]))
    ids = torch.tensor([[5, 6] + [42] * 9 + [44] + list(range(70, 87)) + [151645, 99]])
    length = ids.shape[1]
    embeds = torch.randn(1, length, dim)
    mask = torch.ones_like(ids)
    positions = torch.arange(length).view(1, 1, -1).expand(3, 1, -1).clone()
    cache = torch.arange(length)
    grid = torch.tensor([[1, 6, 6]])
    text = torch.randn(1, 19, dim)

    def run(variant, ratio=.2):
        if variant in {"full", "rres20"}:
            ratio = 1.0  # engine's registered full/reference configuration
        ctx = variants.Request(variant, torch, variants.StageTimer(torch, "cpu"),
                               image_grid_thw=grid, text_alone_embeddings=text)
        with variants.request_context(ctx):
            result = hawk.prune_qwen_prefill(model, embeds, ids, mask, positions, cache,
                HawkConfig(keep_ratio=ratio, head_weights=(.4, .6)))
        check("context_reset_" + variant + str(ratio), variants.ACTIVE.get() is None)
        return result, ctx

    baseline = original["prune"](model, embeds, ids, mask, positions, cache,
        HawkConfig(keep_ratio=.2, head_weights=(.4, .6)))
    off, _ = run("hawk20")
    check("off_pruned_indices_exact", torch.equal(off.keep_indices, baseline.keep_indices))
    check("off_pruned_embeddings_exact", torch.equal(off.inputs_embeds, baseline.inputs_embeds))
    check("off_stats_exact", dataclasses.asdict(off.stats) == dataclasses.asdict(baseline.stats))
    for variant in variants.VARIANTS:
        a, ctx = run(variant)
        b, _ = run(variant)
        stages = ctx.timer.milliseconds()
        check("whole_pruning_stage_" + variant,
              "pruning_total" in stages and stages["pruning_total"] >= 0)
        if variant in {"hawk20", "hawk_entropy20"}:
            check("original_topk_stage_" + variant, "topk_selection" in stages)
        check("real_K_" + variant, a.stats.kept_visual_tokens == (9 if variant in {"full", "rres20"} else math.ceil(.2 * 9)))
        check("repeat_exact_" + variant, torch.equal(a.keep_indices, b.keep_indices)
              and torch.equal(a.inputs_embeds, b.inputs_embeds))
        expected = positions.index_select(2, a.keep_indices)
        check("native_positions_" + variant, torch.equal(expected, a.position_ids))
        check("compacted_cache_" + variant, torch.equal(a.cache_position, torch.arange(a.keep_indices.numel())))
        all_tokens, _ = run(variant, 1.0)
        check("all_K_identity_" + variant, torch.equal(all_tokens.inputs_embeds, embeds)
              and torch.equal(all_tokens.keep_indices, torch.arange(length))
              and torch.equal(all_tokens.position_ids, positions)
              and all_tokens.inputs_embeds.data_ptr() == embeds.data_ptr())
        if variant in variants.FACILITY:
            check("FL_topk_identity_" + variant, ctx.diagnostics["facility_score_transform"]["topk_set_identity"])

    # No context must preserve all exact author public entry points.
    q, k, weights = torch.randn(1, 2, 7, 4), torch.randn(1, 2, 9, 4), torch.tensor([.4, .6])
    check("no_context_score_exact", torch.equal(hawk.compute_hawk_scores(q, k, weights), original["score"](q, k, weights)))
    v = torch.tensor([3, 4, 5, 6, 7, 8, 9, 10, 11]);s = torch.randn(9)
    actual = hawk.select_keep_indices(v, s, 15, .2);expected = original["select"](v, s, 15, .2)
    check("no_context_selector_exact", all(torch.equal(a, b) for a, b in zip(actual, expected)))

    # Validate entropy columns and weighted local map against the actual EADP helpers.
    visual, tokens = torch.randn(1, 9, 8), torch.randn(1, 19, 8)
    ctx = variants.Request("hawk_entropy20", torch, variants.StageTimer(torch, "cpu"))
    with variants.request_context(ctx):
        ew, diagnostic = variants.entropy_query_weights(visual, tokens, eadp)
        _, local = eadp._sim_cross(tokens.mean(1), tokens, visual)
        filtered, entropy = eadp._entropy_filter_impl(local, T=100., entropy_keep_ratio=.2)
        aggregate = eadp._local_aggregation_impl(filtered, entropy, M_temp=.01, strategy="negative_entropy")
        reconstructed = (local * ew.view(1, 1, 1, -1)).sum(-1)
        check("entropy_helper_local_equivalence", torch.allclose(aggregate, reconstructed, atol=1e-7, rtol=1e-6))
        check("entropy_keep_floor20percent", torch.count_nonzero(ew) <= 3 and diagnostic["retained_query_count"] == 3)
        check("entropy_weights_sum_one", torch.allclose(ew.sum(), torch.tensor(1.)))
        ctx.query_weights = ew
        q2, k2 = torch.randn(1, 2, 19, 4), torch.randn(1, 2, 9, 4)
        actual_score = hawk.compute_hawk_scores(q2, k2, weights)
        raw = (q2 @ k2.transpose(2, 3)) / math.sqrt(4)
        reduced = (raw.float() * ew.view(1, 1, -1, 1)).sum(2).to(raw.dtype)
        normalized = torch.nn.functional.normalize(torch.nan_to_num(reduced, nan=0., posinf=0., neginf=0.), p=2, dim=-1).float()
        expected_score = (normalized * weights.view(1, -1, 1)).sum(1).squeeze(0)
        check("weighted_HAWK_score_manual_exact", torch.equal(actual_score, expected_score))

    negative = torch.tensor([-8., -4., -3., -.5, -.25, -.1, -.01, -.005, -.001])
    mapped, info = variants.nonnegative_minmax(negative)
    check("negative_score_mapping_nonnegative", bool((mapped >= 0).all()) and bool((mapped <= 1).all()))
    check("negative_score_topk_identity", torch.equal(torch.topk(negative, 4).indices, torch.topk(mapped, 4).indices))
    # A real FP32 rounding counterexample, fixed before any new quality run.
    base = torch.tensor(.1)
    close = torch.nextafter(base, torch.tensor(float("inf")))
    rounding_case = torch.stack([torch.tensor(-1.), close, base, torch.tensor(1.)])
    rounding_weights, _ = variants.nonnegative_minmax(rounding_case)
    diagnostic = variants.diagnose_topk_minmax(rounding_case, rounding_weights, 2, torch)
    check("FP32_new_boundary_tie_recorded_not_fatal", not diagnostic["topk_set_identity"]
          and diagnostic["tie_only_difference"] and diagnostic["new_boundary_tie"])
    try:
        variants.diagnose_topk_minmax(torch.tensor([0., 1., 2.]), torch.tensor([1., .5, 0.]), 1, torch)
    except ValueError:
        checks.append("true_topk_reversal_rejected")
    else:
        raise AssertionError("true_topk_reversal_rejected")
    try:
        variants.diagnose_topk_minmax(rounding_case, rounding_weights, 5, torch)
    except ValueError:
        checks.append("invalid_K_rejected")
    else:
        raise AssertionError("invalid_K_rejected")
    flat, info = variants.nonnegative_minmax(torch.full((9,), -3.))
    check("flat_negative_uniform_positive", torch.equal(flat, torch.ones(9)) and info["flat_uniform_fallback"])
    try:
        variants.nonnegative_minmax(torch.tensor([1., float("nan")]))
    except ValueError:
        checks.append("nonfinite_scores_rejected")
    else:
        raise AssertionError("nonfinite_scores_rejected")
    try:
        variants.nonnegative_minmax(torch.tensor([-3e38, 3e38]))
    except ValueError:
        checks.append("nonfinite_normalized_weights_rejected")
    else:
        raise AssertionError("nonfinite_normalized_weights_rejected")

    spec = importlib.util.spec_from_file_location("hawk_full_variants_alias_test", Path(variants.__file__))
    alias = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = alias
    spec.loader.exec_module(alias)
    try:
        alias.install_hooks(hawk, eadp)
    except RuntimeError:
        checks.append("different_ContextVar_owner_rejected")
    else:
        raise AssertionError("different_ContextVar_owner_rejected")
    finally:
        sys.modules.pop(spec.name)
    check("same_ContextVar_owner_reuses_hooks", variants.install_hooks(hawk, eadp) is metadata)
    json.dumps({key: value for key, value in metadata.items() if key != "original_functions"})
    checks.append("hook_metadata_has_no_ContextVar_JSON_object")

    # Independent scalar objective verifies what the original greedy optimizes.
    similarity = eadp._sim_visual_impl(visual)
    actual, _ = eadp._greed_select_impl(mapped.unsqueeze(0), similarity, 4)
    selected = []
    sim, importance = similarity[0].tolist(), mapped.tolist()
    for iteration in range(4):
        gains = []
        for candidate in range(9):
            if candidate in selected:
                gains.append(-math.inf)
            else:
                gain = sum(importance[j] * max(0., sim[candidate][j] - max([sim[i][j] for i in selected] or [0.])) for j in range(9))
                gains.append(gain)
        selected.append(max(range(9), key=lambda i: gains[i]))
    check("FL_independent_scalar_objective", actual.tolist() == [selected])
    for p in source_paths:
        check("frozen_source_unchanged_" + p.name, hashlib.sha256(p.read_bytes()).hexdigest() == hashes[str(p)])
    engine = importlib.import_module("engine")
    check("engine_import_does_not_initialize_cuda", not torch.cuda.is_initialized())
    check("engine_default_keep20", inspect.signature(engine.Engine.answer).parameters["keep_ratio"].default == .2)
    check("same_weights_reference_interface", callable(engine.Engine.answer_reference))
    print(json.dumps({"status": "PASS", "cuda_initialized": torch.cuda.is_initialized(),
        "checks": checks, "check_count": len(checks), "source_hashes": hashes,
        "score_AST_source_sha256": metadata["author_score_source_sha256"],
        "pre_quality_v2_policy": "FP32 minmax defines FL; exact mapped-boundary ties diagnostic, actual reversals/nonfinite weights/invalid K fatal; duplicate ACTIVE owners rejected",
        "v3_timing_scope": metadata["stage_timing_scope"],
        "test_scope": "actual author pruning/score functions and original EADP helpers on tiny CPU tensors; no checkpoint/Transformers forward/GPU"}, indent=2))


if __name__ == "__main__":
    main()
