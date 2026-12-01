"""One-shot output-head transplant on native Qwen2.5-VL language forwards."""

from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
from time import perf_counter

from scripts.rres_uniform18_same_pixel.worker import grid_wh, image_hash, observe_view


def shared_branch(native_ids, teacher_ids):
    """Compare generated token IDs, including a real terminal EOS."""
    for step, (native, teacher) in enumerate(zip(native_ids, teacher_ids)):
        if native != teacher:
            return tuple(native_ids[:step]), native, teacher
    if len(native_ids) != len(teacher_ids):
        raise ValueError("Strict token-prefix termination without a shared EOS or cap")
    return tuple(native_ids), None, None


def tensor_hash(tensor, torch):
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def budget(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise TimeoutError("Head transplant post-load budget expired")


@dataclass
class Pair:
    item: dict
    native: dict
    teacher: dict
    prefix: tuple
    native_token: int | None
    teacher_token: int | None
    branch: dict
    native_vectors: tuple = ()
    teacher_vectors: tuple = ()
    native_residuals: tuple = ()
    native_logits: object = None
    position_ids: object = None
    cache_position: object = None
    past: tuple = ()

    @property
    def divergent(self):
        return self.native_token is not None


class PrefixCache:
    """Read-only KV prefix shared across replay rows, excluding the query."""

    def __init__(self, past, torch):
        self.past = past
        self.torch = torch

    def update(self, keys, values, layer_idx, cache_kwargs):
        del cache_kwargs
        old_keys, old_values = self.past[layer_idx]
        return (
            self.torch.cat((old_keys.expand(keys.size(0), -1, -1, -1), keys), dim=-2),
            self.torch.cat((old_values.expand(values.size(0), -1, -1, -1), values), dim=-2),
        )


class Transplant:
    def __init__(self, engine, cap=64):
        self.engine = engine
        self.torch = engine.torch
        self.language = engine.model.model.language_model
        self.layers = self.language.layers
        self.num_layers = len(self.layers)
        self.num_heads = int(self.language.config.num_attention_heads)
        self.head_dim = int(self.layers[0].self_attn.head_dim)
        self.width = self.num_heads * self.head_dim
        self.cap = cap

    def _answer(self, item, arm, deadline):
        budget(deadline)
        reference_arm = "A" if arm == "A" else "C"
        pixels = item[f"{reference_arm}_pixels"]
        options = ({"variant": "rres20"} if arm == "A" else
                   {"variant": "full", "min_pixels": pixels, "max_pixels": pixels})
        with observe_view(self.engine, item, arm) as view:
            answer = self.engine.answer(item["image_path"], item["prompt"], **options,
                                        max_new_tokens=self.cap, deadline=deadline)
        low = view["source"]
        delivered = view["delivered"]
        grid = item[f"{reference_arm}_grid"]
        k = grid[1] * grid[2] // 4
        low_hash = image_hash(low)
        rgb_hash = image_hash(delivered)
        expected = item.get("expected_rgb_sha256", {})
        if not (answer["status"] == "complete" and not answer["deadline_exceeded_on_return"]
                and all(answer["runtime_integrity"].values()) and answer["generated_tokens"]
                and answer["image_grid_thw"] == [grid] and answer["pixel_values_shape"][0] == k * 4
                and answer["actual_keep_tokens"] == answer["initial_visual_tokens"] == k
                and answer["kept_prompt_tokens"] == answer["original_prompt_tokens"]
                and answer["min_pixels"] == answer["max_pixels"] == pixels
                and answer["source_image_size"] == item["source_wh"]
                and delivered.size == grid_wh(grid) and low_hash == expected.get("A", low_hash)
                and rgb_hash == expected.get(arm, rgb_hash)
                and (answer["truncated"] or answer["stopped_on_eos"])):
            raise ValueError(f"Native raster, budget, generation or cache mismatch for {item['id']}/{arm}")
        answer.update(rgb_sha256=rgb_hash, low_rgb_sha256=low_hash, rgb_size=list(delivered.size))
        return answer

    def _capture(self, item, arm, deadline, *, for_scan, for_logits):
        torch = self.torch
        positions, masks, logits = [], [], []
        vectors = [[] for _ in self.layers]
        residuals = [[] for _ in self.layers] if for_scan else []
        final_cache = None

        def language_pre(_module, _args, kwargs):
            positions.append((kwargs["position_ids"][..., -1:].clone(), kwargs["cache_position"][-1:].clone()))
            masks.append(kwargs.get("attention_mask"))

        def language_post(_module, _args, output):
            nonlocal final_cache
            final_cache = output.past_key_values

        def capture_output_head(values, _module, args):
            (projection_input,) = args
            if projection_input.shape[0] != 1 or projection_input.shape[-1] != self.width:
                raise ValueError("Expected Qwen attention outputs concatenated in query-head order")
            values.append(projection_input[0, -1].reshape(self.num_heads, self.head_dim).clone())

        def capture_residual(values, _module, args):
            values.append(args[0][0, -1].clone())

        def capture_logits(_module, _args, output):
            logits.append(output[0, -1].clone())

        with ExitStack() as stack, torch.inference_mode():
            stack.enter_context(self.language.register_forward_pre_hook(language_pre, with_kwargs=True))
            if for_scan:
                stack.enter_context(self.language.register_forward_hook(language_post))
            if for_logits:
                stack.enter_context(self.engine.model.lm_head.register_forward_hook(capture_logits))
            for index, layer in enumerate(self.layers):
                stack.enter_context(layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda module, args, values=vectors[index]: capture_output_head(values, module, args)))
                if for_scan:
                    stack.enter_context(layer.register_forward_pre_hook(
                        lambda module, args, values=residuals[index]: capture_residual(values, module, args)))
            answer = self._answer(item, arm, deadline)
        calls = len(answer["output_token_ids"])
        if len(positions) != calls or any(len(values) != calls for values in (*vectors, *residuals)):
            raise ValueError("Attention, position and generated token traces do not align")
        if for_logits and len(logits) != calls:
            raise ValueError("Language head did not produce one last-query logit vector per step")
        if for_scan and (len(final_cache) != self.num_layers or
                         final_cache.get_seq_length() != answer["runtime"]["cache_sequence_length"]):
            raise ValueError("Terminal capture cache does not align with generation")
        return answer, positions, masks, vectors, residuals, logits, final_cache

    def prepare(self, item, deadline, *, for_scan=None):
        """Run both intact views and capture the query they share before splitting."""
        if for_scan is None:
            for_scan = item.get("role") != "confirmation"
        native, native_pos, native_mask, native_vectors, residuals, logits, cache = self._capture(
            item, "A", deadline, for_scan=for_scan, for_logits=True)
        teacher, teacher_pos, teacher_mask, teacher_vectors, _, _, _ = self._capture(
            item, "B", deadline, for_scan=False, for_logits=False)
        if native["low_rgb_sha256"] != teacher["low_rgb_sha256"] or native["rendered_prompt"] != teacher["rendered_prompt"]:
            raise ValueError("Counterfactual teacher changed base pixels or rendered question")
        prefix, native_token, teacher_token = shared_branch(native["output_token_ids"], teacher["output_token_ids"])
        pair = Pair(item, native, teacher, prefix, native_token, teacher_token, {
            "query_forward_index": len(prefix) if native_token is not None else None,
            "prefix_ids": list(prefix), "native_token": native_token, "teacher_token": teacher_token,
            "native_token_is_eos": native_token in native["eos_token_ids"],
            "teacher_token_is_eos": teacher_token in teacher["eos_token_ids"],
        })
        if not pair.divergent:
            return pair
        for name, result, positions, masks in (("native", native, native_pos, native_mask),
                                                 ("teacher", teacher, teacher_pos, teacher_mask)):
            pos, cache_pos = positions[len(prefix)]
            pos_values = pos.flatten().tolist()
            slot = int(cache_pos.item())
            expected = result["kept_prompt_tokens"] + len(prefix) - 1
            mask = masks[len(prefix)]
            if not (slot == expected and pos.shape == (3, 1, 1) and len(set(pos_values)) == 1
                    and (mask is None or mask.shape == (1, slot + 1) and bool(mask.all()))):
                raise ValueError(f"{name} branch is not an unpadded native text query")
            pair.branch.update({f"{name}_cache_slot": slot, f"{name}_text_mrope": pos_values})
        pair.position_ids, pair.cache_position = native_pos[len(prefix)]
        pair.native_vectors = tuple(layer[len(prefix)] for layer in native_vectors)
        pair.teacher_vectors = tuple(layer[len(prefix)] for layer in teacher_vectors)
        pair.native_logits = logits[len(prefix)]
        pair.branch["stock_native_logits"] = self._logits_summary(pair.native_logits, pair)
        if for_scan:
            pair.native_residuals = tuple(layer[len(prefix)] for layer in residuals)
            slot = pair.branch["native_cache_slot"]
            pair.past = tuple((key[..., :slot, :], value[..., :slot, :]) for key, value in cache)
        return pair

    def _logits_summary(self, logits, pair):
        native, teacher = (float(value) for value in logits[[pair.native_token, pair.teacher_token]].tolist())
        return {"native_logit": native, "teacher_logit": teacher, "margin": teacher - native,
                "winner_token": int(logits.argmax().item())}

    def _replay(self, pair, layer_index, projection_inputs):
        """Start at the exact native attention readout, then replay the causal suffix."""
        layer = self.layers[layer_index]
        projection_inputs = projection_inputs.reshape(-1, 1, self.width)
        hidden = pair.native_residuals[layer_index].reshape(1, 1, -1) + layer.self_attn.o_proj(projection_inputs)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        cache = PrefixCache(pair.past, self.torch)
        position_ids = pair.position_ids.expand(3, hidden.size(0), 1)
        position_embeddings = self.language.rotary_emb(hidden, position_ids)
        for tail_layer in self.layers[layer_index + 1:]:
            hidden = tail_layer(hidden, position_ids=position_ids, past_key_value=cache,
                                use_cache=True, cache_position=pair.cache_position,
                                position_embeddings=position_embeddings)[0]
        return self.engine.model.lm_head(self.language.norm(hidden))[:, 0]

    def scan(self, pair, deadline):
        """Screen all individual coordinates using one batch per target layer."""
        if not pair.divergent:
            return {"baseline_margin": None, "heads": [], "by_layer": {}}
        if not pair.past or not pair.native_residuals:
            raise ValueError("Discovery scan requires capture of residuals and native KV")
        torch = self.torch
        start = perf_counter()
        base = self._logits_summary(pair.native_logits, pair)
        audit, rows = {}, []
        with torch.inference_mode():
            for layer in range(self.num_layers):
                budget(deadline)
                native = pair.native_vectors[layer]
                teacher = pair.teacher_vectors[layer]
                # The final packed row is a matched numerical identity control.
                edited = native.unsqueeze(0).repeat(self.num_heads + 1, 1, 1)
                coordinate = torch.arange(self.num_heads, device=edited.device)
                edited[coordinate, coordinate] = teacher
                packed = self._replay(pair, layer, edited)
                scalar = self._replay(pair, layer, native[None])[0]
                packed_base = self._logits_summary(packed[-1], pair)
                scalar_base = self._logits_summary(scalar, pair)
                audit[str(layer)] = {
                    "packed_native": packed_base, "scalar_native": scalar_base,
                    "packed_vs_scalar_max_abs": float((packed[-1].float() - scalar.float()).abs().max().item()),
                    "packed_vs_stock_max_abs": float((packed[-1].float() - pair.native_logits.float()).abs().max().item()),
                }
                values = packed[:-1, [pair.native_token, pair.teacher_token]].float().tolist()
                winners = packed[:-1].argmax(dim=-1).tolist()
                for head, ((native_logit, teacher_logit), winner) in enumerate(zip(values, winners)):
                    margin = teacher_logit - native_logit
                    rows.append({"layer": layer, "head": head, "native_logit": native_logit,
                                 "teacher_logit": teacher_logit, "margin": margin, "winner_token": winner,
                                 "delta_margin": margin - packed_base["margin"]})
        budget(deadline)
        return {"baseline_margin": base["margin"], "stock_native": base, "heads": rows,
                "by_layer": audit, "elapsed_seconds": perf_counter() - start}

    def patch(self, pair, heads, deadline, *, source="teacher"):
        """Regenerate natively, editing one last-query position in one or more heads."""
        coordinates = tuple(sorted(heads))
        if (not coordinates or len(set(coordinates)) != len(coordinates)
                or any(not 0 <= layer < self.num_layers or not 0 <= head < self.num_heads
                       for layer, head in coordinates)):
            raise ValueError("Invalid head coordinates")
        if source not in {"native", "teacher"}:
            raise ValueError("Unknown transplant source")
        metadata = {"source": source, "heads": [list(coord) for coord in coordinates],
                    "query_forward_index": pair.branch["query_forward_index"], "applied": False,
                    "layers": {}, "inherited_native": not pair.divergent}
        if not pair.divergent:
            return {**pair.native, "patch": metadata}
        torch = self.torch
        step = len(pair.prefix)
        call_index = -1
        branch_logits = None
        projected = {}
        source_vectors = pair.teacher_vectors if source == "teacher" else pair.native_vectors
        by_layer = {}
        for layer, head in coordinates:
            by_layer.setdefault(layer, []).append(head)

        def language_pre(_module, _args, kwargs):
            nonlocal call_index
            call_index += 1
            if call_index == step:
                if not (torch.equal(pair.position_ids, kwargs["position_ids"][..., -1:])
                        and torch.equal(pair.cache_position, kwargs["cache_position"][-1:])):
                    raise ValueError("Branch did not reach the original native query coordinates")

        def inject(layer, _module, args):
            if call_index != step:
                return
            if layer in projected:
                raise ValueError("The selected head output projection ran twice at the branch")
            (before,) = args
            after = before.clone()
            old = before[0, -1].reshape(self.num_heads, self.head_dim)
            updated = after[0, -1].reshape(self.num_heads, self.head_dim)
            heads = by_layer[layer]
            selected = source_vectors[layer][heads]
            original = old[heads]
            untouched = [head for head in range(self.num_heads) if head not in heads]
            updated[heads] = selected
            projected[layer] = (tuple(before.shape), original, selected, updated[heads],
                                torch.equal(after[:, :-1], before[:, :-1])
                                and torch.equal(updated[untouched], old[untouched]),
                                torch.equal(original, pair.native_vectors[layer][heads]))
            return (after,)

        def logits_hook(_module, _args, output):
            nonlocal branch_logits
            if call_index == step:
                branch_logits = output[0, -1].clone()

        with ExitStack() as stack, torch.inference_mode():
            stack.enter_context(self.language.register_forward_pre_hook(language_pre, with_kwargs=True))
            stack.enter_context(self.engine.model.lm_head.register_forward_hook(logits_hook))
            for layer in by_layer:
                stack.enter_context(self.layers[layer].self_attn.o_proj.register_forward_pre_hook(
                    lambda module, args, index=layer: inject(index, module, args)))
            answer = self._answer(pair.item, "A", deadline)
        if (set(projected) != set(by_layer) or branch_logits is None
                or tuple(answer["output_token_ids"][:step]) != pair.prefix
                or any(answer[key] != pair.native[key] for key in
                       ("input_ids_sha256", "rgb_sha256", "image_grid_thw", "actual_keep_tokens", "original_prompt_tokens"))):
            raise ValueError("Native patch did not fire on the shared prefix and preserve the input interface")
        for layer, (shape, original, selected, updated, unchanged, original_matches) in projected.items():
            # A lower patched layer can legitimately change a later layer's branch-query state.
            if not unchanged or not torch.equal(selected, updated) or (layer == min(by_layer) and not original_matches):
                raise ValueError("Transplant did not replace exactly the selected head slices")
            metadata["layers"][str(layer)] = {
                "projection_input_shape": list(shape), "selected_shape": list(selected.shape),
                "source_sha256": tensor_hash(selected, torch), "actual_sha256": tensor_hash(updated, torch),
                "original_sha256": tensor_hash(original, torch), "other_positions_and_heads_unchanged": unchanged,
                "original_matches_native_trace": original_matches,
            }
        metadata.update(applied=True, prediction=self._logits_summary(branch_logits, pair),
                        branch_logits_equal_native=bool(torch.equal(branch_logits, pair.native_logits)),
                        branch_logits_sha256=tensor_hash(branch_logits, torch))
        if source == "native" and (not metadata["branch_logits_equal_native"] or
                                   answer["output_token_ids"] != pair.native["output_token_ids"]):
            raise ValueError("Native-vector intervention changed stock logits or generated tokens")
        answer["patch"] = metadata
        return answer
