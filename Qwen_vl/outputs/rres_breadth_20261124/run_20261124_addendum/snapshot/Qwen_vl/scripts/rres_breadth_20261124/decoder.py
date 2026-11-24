"""Scoped Qwen2.5-VL decoder interventions with native R-res inputs and cache."""

from contextlib import ExitStack, contextmanager
from math import log
import random


DECODER_BLOCKS = {
    'decoder_block_early': tuple(range(0, 7)),
    'decoder_block_middle': tuple(range(10, 17)),
    'decoder_block_late': tuple(range(21, 28)),
}
DECODER_ARMS = (
    *DECODER_BLOCKS,
    'decoder_head_ablate_target', 'decoder_head_ablate_random',
    'decoder_visual_gain_target', 'decoder_visual_gain_random',
)
DECODER_IDENTITY = 'decoder_identity'

HEADS = 28
KEY_VALUE_HEADS = 4
HEADS_PER_GROUP = HEADS // KEY_VALUE_HEADS
VISUAL_ODDS_GAIN = 2.0
# 2026-11-19 frozen TRAIN-only R-res vs full sensitivity ranking. Keep these
# fixed before new evaluation and do not use that run's trained parameters.
TARGET_GROUPS = {10: (2,), 16: (1, 3), 18: (3,), 19: (0,), 21: (0, 2), 23: (1,)}
RANDOM_SEED = 20261124


def random_groups(target_groups):
    rng = random.Random(RANDOM_SEED)
    return {index: tuple(sorted(rng.sample(
        tuple(group for group in range(KEY_VALUE_HEADS) if group not in targets), len(targets),
    ))) for index, targets in sorted(target_groups.items())}


def query_heads(groups):
    return tuple(head for group in groups
                 for head in range(group * HEADS_PER_GROUP, (group + 1) * HEADS_PER_GROUP))


def native_prefix(ids, config):
    """Return the native image span and the first text slot after vision_end."""
    if ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError('Decoder intervention requires one native single-image prompt')
    tokens = ids[0].detach().cpu().tolist()
    image = [i for i, token in enumerate(tokens) if token == config.image_token_id]
    if not image:
        raise ValueError('Native prompt contains no image tokens')
    first, end = image[0], image[-1] + 1
    if (image != list(range(first, end)) or first == 0 or end + 1 >= len(tokens)
            or tokens[first - 1] != config.vision_start_token_id
            or tokens[end] != config.vision_end_token_id):
        raise ValueError('Expected one contiguous native image span with text after it')
    return first, end, end + 1


def native_additive_mask(torch, hidden, native, cached, keys):
    """Match pinned SDPA's implicit cause or preserve its explicit mask."""
    queries = hidden.shape[1]
    if native is not None:
        if (native.ndim != 4 or native.shape[0] != 1 or native.shape[1] != 1
                or native.shape[-2] not in (1, queries) or native.shape[-1] < keys):
            raise ValueError('Unexpected native Qwen SDPA attention mask shape')
        native = native[..., :keys].expand(1, 1, queries, keys)
        if native.dtype == torch.bool:
            return hidden.new_zeros(native.shape).masked_fill_(~native, -torch.inf)
        if not native.dtype.is_floating_point:
            raise ValueError('Native SDPA mask must be floating point or bool')
        return native
    if cached and queries != 1:
        raise ValueError('The bounded greedy/sampling diagnostic expects one decode token per call')
    mask = hidden.new_zeros((1, 1, queries, keys))
    if queries > 1:
        future = torch.ones((queries, keys), device=hidden.device, dtype=torch.bool).triu(1)
        mask.masked_fill_(future, -torch.inf)
    return mask


def change_visual_edges(mask, first_text_query, image, heads=(), bias=None):
    """Block visual edges for all heads, or multiply their odds for selected heads."""
    first, end = image
    if bias is None:
        changed = mask.clone()
        changed[..., first_text_query:, first:end] = float('-inf')
    else:
        changed = mask.expand(1, HEADS, -1, -1).contiguous()
        changed[:, list(heads), first_text_query:, first:end] += bias
    return changed


def change_head_output(flat, first_text_query, heads, factor):
    """Scale individual Q head outputs before o_proj, including under GQA."""
    if flat.ndim != 3 or flat.shape[0] != 1 or flat.shape[-1] % HEADS:
        raise ValueError('Unexpected pre-o_proj Qwen head layout')
    output = flat.clone().view(*flat.shape[:2], HEADS, -1)
    if factor == 0.0:
        output[:, first_text_query:, list(heads)] = 0
    else:
        output[:, first_text_query:, list(heads)] *= factor
    return output.view_as(flat)


@contextmanager
def decoder_context(engine, arm, gate=False):
    """Use with one call to the stock Engine.answer(..., variant='rres20')."""
    if arm not in (*DECODER_ARMS, DECODER_IDENTITY):
        raise ValueError(f'Unknown decoder intervention: {arm}')
    torch = engine.torch
    model = engine.model.model
    layers = model.language_model.layers
    if len(layers) != 28 or model.training or model.config._attn_implementation != 'sdpa':
        raise ValueError('Decoder diagnostic requires frozen Qwen2.5-VL-7B with 28 native SDPA layers')

    block = arm in DECODER_BLOCKS
    gain = arm.startswith('decoder_visual_gain')
    identity = arm == DECODER_IDENTITY
    groups = TARGET_GROUPS if not block else {}
    if arm.endswith('_random'):
        groups = random_groups(groups)
    selection = {index: query_heads(group) for index, group in groups.items()}
    indices = DECODER_BLOCKS[arm] if block else tuple(selection)
    audit = {
        'arm': arm, 'layers': list(indices), 'query_heads': selection, 'kv_groups': groups,
        'gain_visual_odds_factor': VISUAL_ODDS_GAIN if gain else None,
        'image_prefix_calls': 0, 'prefill_calls': {index: 0 for index in indices},
        'decode_calls': {index: 0 for index in indices},
        'image_tokens': None, 'prompt_tokens': None, 'first_post_image_text': None,
    }
    geometry = {}

    def observe_input(_module, _args, kwargs):
        if kwargs.get('pixel_values') is None:
            return
        if geometry:
            raise RuntimeError('Decoder intervention observed repeated image-prefill inputs')
        ids = kwargs['input_ids']
        first, end, text_start = native_prefix(ids, model.config)
        geometry.update(image=(first, end), text_start=text_start, length=ids.shape[1])
        audit.update(image_prefix_calls=1, image_tokens=end - first,
                     prompt_tokens=ids.shape[1], first_post_image_text=text_start)

    def query_start(index, query_length):
        if not geometry:
            raise RuntimeError('Decoder hook ran before native image-prefill observation')
        if query_length == geometry['length']:
            if audit['prefill_calls'][index] != 0:
                raise RuntimeError('Decoder layer received a second prefill')
            audit['prefill_calls'][index] += 1
            return geometry['text_start']
        if query_length != 1 or audit['prefill_calls'][index] != 1:
            raise RuntimeError('Expected native single-token decode after one complete prefill')
        audit['decode_calls'][index] += 1
        return 0

    def inspect_changes(before, after, first_text, heads=None):
        # Gate-only structural check. Inputs are not modified by an intervention.
        checks = audit.setdefault('operator_checks', {'calls': 0, 'only_intended_entries_change': True,
                                                        'intended_replacement_matches': True})
        checks['calls'] += 1
        if heads is None or gain:
            before = before.expand_as(after)
            first, end = geometry['image']
            selected = torch.zeros_like(after, dtype=torch.bool)
            selected[:, list(heads) if gain else slice(None), first_text:, first:end] = True
            expected = before[selected] + log(VISUAL_ODDS_GAIN) if gain else torch.full_like(before[selected], -torch.inf)
        else:
            selected = torch.zeros_like(after, dtype=torch.bool).view(*after.shape[:2], HEADS, -1)
            selected[:, first_text:, list(heads)] = True
            selected = selected.view_as(after)
            expected = before[selected] if identity else torch.zeros_like(before[selected])
        checks['only_intended_entries_change'] &= bool(torch.equal(before[~selected], after[~selected]))
        checks['intended_replacement_matches'] &= bool(torch.equal(expected, after[selected]))

    def mask_hook(index):
        def apply(_module, _args, kwargs):
            hidden = kwargs['hidden_states']
            text = query_start(index, hidden.shape[1])
            past = kwargs.get('past_key_value')
            cached = 0 if past is None else past.get_seq_length(index)
            keys = cached + hidden.shape[1]
            mask = native_additive_mask(torch, hidden, kwargs.get('attention_mask'), cached, keys)
            heads = selection.get(index)
            changed = change_visual_edges(mask, text, geometry['image'], heads or (),
                                          log(VISUAL_ODDS_GAIN) if gain else None)
            if gate:
                inspect_changes(mask, changed, text, heads)
            return _args, dict(kwargs, attention_mask=changed)
        return apply

    def output_hook(index):
        def apply(_module, args):
            flat, = args
            text = query_start(index, flat.shape[1])
            heads = selection[index]
            changed = change_head_output(flat, text, heads, 1.0 if identity else 0.0)
            if gate:
                inspect_changes(flat, changed, text, heads)
            return (changed,)
        return apply

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(observe_input, with_kwargs=True).remove)
        for index in indices:
            attention = layers[index].self_attn
            if attention.num_heads != HEADS or attention.num_key_value_heads != KEY_VALUE_HEADS:
                raise ValueError('Decoder intervention disagrees with native GQA geometry')
            if block or gain:
                stack.callback(attention.register_forward_pre_hook(mask_hook(index), with_kwargs=True).remove)
            else:
                stack.callback(attention.o_proj.register_forward_pre_hook(output_hook(index)).remove)
        yield audit

    if audit['image_prefix_calls'] != 1 or any(calls != 1 for calls in audit['prefill_calls'].values()):
        raise RuntimeError('Decoder diagnostic did not observe all registered prefill interventions')
    if len(set(audit['decode_calls'].values())) != 1:
        raise RuntimeError('Decoder diagnostic layers observed inconsistent decode counts')
    if gate:
        checks = audit['operator_checks']
        calls = len(indices) + sum(audit['decode_calls'].values())
        if checks['calls'] != calls or not (checks['only_intended_entries_change'] and
                                            checks['intended_replacement_matches']):
            raise RuntimeError('Decoder diagnostic disagrees with its registered attention or head intervention')
