"""Author Glance-ETD operators on a frozen Qwen2.5-VL tower with native M-RoPE.

The original Qwen3.5 scorer/MLLM checkpoints are unavailable. The cosine arm
uses the paper's Appendix D.2 question-similarity proxy. The fitted arm uses a
separate local TextOCR-supervised scorer. Both retain the author's two-pass
global attention, including at layers normally windowed on Qwen2.5.
"""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import importlib
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from scripts.rres_shallow_dense.runtime import replace_method


REVISION = "2bca81342daa3145db2b5848dcd156a1a598b198"
SCORER_NAME = "glance_textocr_scorer.pt"


def load_author(assets):
    package = (Path(assets) / "Glance-ETD").resolve()
    expected = package / "glance_etd" / "glance.py"
    if not expected.is_file():
        raise FileNotFoundError(expected)
    if str(package) not in sys.path:
        sys.path.insert(0, str(package))
    reference = importlib.import_module("glance_etd.glance")
    if Path(reference.__file__).resolve() != expected:
        raise RuntimeError("Conflicting Glance-ETD checkout in sys.modules")
    return reference, importlib.import_module("glance_etd.etd"), importlib.import_module("glance_etd.scorer")


class Qwen25Tower:
    """Qwen2.5 has native rotary patch positions and no learned absolute table."""

    def __init__(self, tower):
        self.spatial_merge_size = tower.spatial_merge_size
        self.patch_embed = tower.patch_embed
        self.merger = tower.merger
        self.blocks = tower.blocks
        self.rot_pos_emb = tower.rot_pos_emb

    def fast_pos_embed_interpolate(self, grid):
        # The author indexes by native patch position, then adds these offsets.
        # A one-channel zero broadcasts to every hidden dimension.
        return self.patch_embed.proj.weight.new_zeros((int(grid.prod()), 1))


def array_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def zscored_cosine(tokens, question_embeddings):
    similarities = F.cosine_similarity(tokens.float(), question_embeddings.float().mean(dim=0), dim=-1)
    return (similarities - similarities.mean()) / similarities.std(unbiased=False).clamp_min(1e-6)


class GlanceAdapter:
    """Use Engine's original prompt, preprocessing, decoding, cache updates and timings."""

    def __init__(self, engine, assets, mode="cosine", scorer_path=None):
        if mode not in {"cosine", "fitted", "diversity", "identity"}:
            raise ValueError(f"Unknown Glance mode: {mode}")
        self.engine = engine
        self.mode = mode
        self.glance, self.etd, scorer_lib = load_author(assets)
        self.scorer = None
        self.scorer_hash = None
        if mode == "fitted":
            path = Path(scorer_path or Path(assets) / SCORER_NAME)
            self.scorer = scorer_lib.EvidenceScorer.load(path, device=engine.device)
            self.scorer.requires_grad_(False)
            self.scorer_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if self.scorer.v[0].normalized_shape[0] != engine.model.get_input_embeddings().weight.shape[1]:
                raise ValueError("Scorer feature width disagrees with frozen Qwen input embeddings")

    def _relevance(self, tokens, question, rows, cols, height, width):
        if self.scorer is None:
            return zscored_cosine(tokens, question)
        return self.scorer(tokens, question, rows, cols, height, width)[0].float()

    def answer(self, image_path, prompt, *, question, keep_tokens=None, **generation):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Expected the input question")
        if keep_tokens is not None and int(keep_tokens) < 1:
            raise ValueError("Token budget must be positive")
        if any(key in generation for key in ("keep_ratio", "variant", "downsample_ratio", "hawk_enabled")):
            raise ValueError("The Glance adapter owns the native image and pruning path")

        import hawk.pruning as hawk

        engine = self.engine
        visual = engine.model.model.visual
        tower = Qwen25Tower(visual)
        native_encode = visual.forward
        audit = {"mode": self.mode, "author_revision": REVISION, "learned_scorer_sha256": self.scorer_hash,
                 "encoder": "frozen_qwen2.5_vl", "global_attention_on_both_sparse_passes": True,
                 "paper_distillation": False, "budget": "strict_5pct" if keep_tokens is None else "requested_K"}
        emitted = {}

        def pick(tokens, rows, cols, gh, gw, count):
            if self.mode == "diversity":
                chosen = self.glance.diversity_picker(tokens, rows, cols, gh, gw, count)
            else:
                rel = self._relevance(tokens, emitted["question"], rows, cols, gh, gw)
                chosen = torch.argsort(rel, descending=True)[:count]
            emitted["chosen_cells"] = (rows[chosen] * gw + cols[chosen]).sort().values
            return chosen

        def encode(hidden_states, grid_thw):
            if "features" in emitted:
                raise RuntimeError("Repeated visual encoding in one request")
            if grid_thw.shape != (1, 3) or int(grid_thw[0, 0]) != 1:
                raise ValueError("Glance adapter expects one still image")
            _, h, w = grid_thw[0].tolist()
            if h * w != hidden_states.size(0):
                raise ValueError("Native flattened processor input mismatch")
            # This lookup, both encoder passes and selection are within Engine's request clock.
            ids = engine.processor.tokenizer(question, return_tensors="pt", add_special_tokens=False).input_ids[0]
            emitted["question"] = engine.model.get_input_embeddings()(ids.to(hidden_states.device))
            observed = []
            def record_patches(_module, args):
                observed.append(int(args[0].shape[0]))
            hook = visual.patch_embed.register_forward_pre_hook(record_patches)
            try:
                if h * w >= self.glance.MIN_PATCHES and self.mode != "identity":
                    features, expected = self.glance.glance_encode_one(tower, hidden_states, h, w, picker=pick)
                    if observed != [expected["pass1_patches"], expected["pass2_patches"]]:
                        raise RuntimeError(f"Unexpected physical patch projection counts: {observed} vs {expected}")
                    audit.update(expected)
                    audit["vision_path"] = "coarse_and_selected_native"
                    if observed[1] >= h * w:
                        raise ValueError("Second pass did not reduce native patch count")
                else:
                    features = native_encode(hidden_states, grid_thw)
                    if observed != [h * w]:
                        raise RuntimeError(f"Unexpected dense patch projection counts: {observed}")
                    audit.update(vision_path="native_dense", pass1_patches=h * w, pass2_patches=0, zoom_cells=0)
            finally:
                hook.remove()
            emitted["features"] = features
            emitted["hw"] = (h // 2, w // 2)
            audit.update(native_patches=h * w, actual_patch_embed_counts=observed, full_grid_tokens=features.size(0))
            return features

        def prune(model, inputs_embeds, input_ids, attention_mask, position_ids, cache_position, config):
            row = input_ids[0]
            slots = torch.where(row == model.config.image_token_id)[0]
            features = emitted["features"]
            if row.size(0) != inputs_embeds.size(1) or slots.numel() != features.size(0):
                raise RuntimeError("Mismatch between visual positions and reconstructed native feature grid")
            n = slots.numel()
            k = self.etd.strict_budget(n) if keep_tokens is None else int(keep_tokens)
            if not 1 <= k <= n:
                raise ValueError(f"Invalid retained token count {k} for native grid {n}")
            height, width = emitted["hw"]
            if self.mode == "identity":
                relative = torch.arange(n, device=row.device)
            elif self.mode == "diversity":
                relative = self.etd.divprune_select(features, k)
            else:
                indices = torch.arange(n, device=features.device)
                rel = self._relevance(features, emitted["question"], indices // width, indices % width, height, width)
                relative = self.etd.etd_select(features, rel, k, gamma=self.etd.GAMMA)
            selected = slots.index_select(0, relative)
            mask = row.ne(model.config.image_token_id)
            mask[selected] = True
            keep = torch.where(mask)[0]
            k = relative.numel()
            stats = hawk.PruningStats(
                applied=k < n, original_total_tokens=row.numel(), kept_total_tokens=keep.numel(),
                original_visual_tokens=n, kept_visual_tokens=k, removed_visual_tokens=n-k,
                keep_ratio_requested=k/n, keep_ratio_actual=k/n,
                query_tokens=emitted["question"].size(0), score_normalization="glance_" + self.mode)
            hawk._store_state(model, keep, stats)
            emitted["selected"] = relative
            return hawk.PrunedPrefill(
                inputs_embeds.index_select(1, keep),
                attention_mask.index_select(1, keep) if attention_mask is not None else None,
                position_ids.index_select(2, keep),
                cache_position[:keep.numel()] if cache_position is not None else None,
                keep, stats)

        with ExitStack() as changes:
            changes.enter_context(replace_method(visual, "forward", encode))
            changes.enter_context(replace_method(hawk, "prune_qwen_prefill", prune))
            result = engine.answer(image_path, prompt, variant="full", **generation)
        if result["status"] == "complete":
            expected = (result["initial_visual_tokens"] if self.mode == "identity" else
                        self.etd.strict_budget(result["initial_visual_tokens"]) if keep_tokens is None else
                        int(keep_tokens))
            # Engine's fixed-variant check hardcodes ceil(1*N) for the native-pixel input.
            # Preserve all cache, raw slicing, grid, attention and length checks it performed.
            result["runtime_integrity"].pop("actual_K_matches_ceil")
            result["runtime_integrity"]["actual_K_matches_glance_budget"] = result["actual_keep_tokens"] == expected
            selected = emitted["selected"]
            result["runtime_integrity"]["selected_positions_unique_ordered"] = bool((selected[1:] > selected[:-1]).all())
            audit["selected_native_visual_sha256"] = array_digest(selected)
            audit["actual_llm_K"] = selected.numel()
            if "chosen_cells" in emitted:
                audit["chosen_coarse_cells_sha256"] = array_digest(emitted["chosen_cells"])
            if generation.get("gate_mode"):
                audit["selected_native_visual_indices"] = selected.tolist()
                audit["chosen_coarse_cells"] = emitted.get("chosen_cells", torch.empty(0, dtype=torch.long)).tolist()
        result.update(variant="glance_" + self.mode, glance=audit, keep_ratio=audit.get("actual_llm_K", 0) /
                      max(1, result.get("initial_visual_tokens") or 1))
        return result
