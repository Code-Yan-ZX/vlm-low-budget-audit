"""Transfer published Qwen2.5-VL visual retrieval head IDs to native QA."""

from contextlib import ExitStack, contextmanager
import random

from .decoder import HEADS, KEY_VALUE_HEADS, change_head_output, native_prefix


VRH_ARMS = ('vrh_ablate_target', 'vrh_ablate_random')
VRH_IDENTITY = 'vrh_identity'
VRH_SOURCE = 'https://arxiv.org/html/2608.27417'
# Park et al., Appendix D.1, Table A2. Preserve the author ranking and zero-based IDs.
VRH_REFCOCO_TOP20 = (
    (19, 17), (16, 0), (18, 16), (16, 20), (19, 22), (19, 20), (16, 1), (19, 23),
    (19, 15), (17, 18), (16, 7), (14, 11), (14, 16), (16, 6), (16, 17), (19, 26),
    (19, 19), (14, 23), (17, 14), (18, 15),
)
VRH_CONTROL_SEED = 20261124


def vrh_heads(arm):
    if arm not in (*VRH_ARMS, VRH_IDENTITY):
        raise ValueError(f'Unknown visual retrieval head arm: {arm}')
    by_layer = {}
    for index, head in VRH_REFCOCO_TOP20:
        by_layer.setdefault(index, []).append(head)
    rng = random.Random(VRH_CONTROL_SEED)
    if arm == 'vrh_ablate_random':
        return {layer: tuple(sorted(rng.sample(
            [head for head in range(HEADS) if head not in selected], len(selected),
        ))) for layer, selected in sorted(by_layer.items())}
    return {layer: tuple(sorted(heads)) for layer, heads in sorted(by_layer.items())}


@contextmanager
def vrh_context(engine, arm, gate=False):
    """Mask selected head contributions at every token, using native SDPA."""
    torch = engine.torch
    model = engine.model.model
    layers = model.language_model.layers
    if len(layers) != 28 or model.training or model.config._attn_implementation != 'sdpa':
        raise ValueError('VRH intervention requires frozen Qwen2.5-VL-7B with native SDPA')
    selection = vrh_heads(arm)
    identity = arm == VRH_IDENTITY
    audit = {
        'arm': arm, 'head_source': VRH_SOURCE, 'source_table': 'Appendix D.1, Table A2, RefCOCO',
        'scope': 'all query positions across prefill and decode, individual head output before o_proj',
        'layers': list(selection), 'query_heads': selection,
        'image_prefix_calls': 0, 'image_tokens': None, 'prompt_tokens': None,
        'prefill_calls': {layer: 0 for layer in selection},
        'decode_calls': {layer: 0 for layer in selection},
    }

    def observe_input(_module, _args, kwargs):
        if kwargs.get('pixel_values') is None:
            return
        if audit['image_prefix_calls']:
            raise RuntimeError('VRH intervention observed repeated image-prefill inputs')
        ids = kwargs['input_ids']
        first, end, _ = native_prefix(ids, model.config)
        audit.update(image_prefix_calls=1, image_tokens=end - first, prompt_tokens=ids.shape[1])

    def output_hook(layer):
        heads = list(selection[layer])

        def apply(_module, args):
            flat, = args
            prefill = flat.shape[1] == audit['prompt_tokens']
            if prefill and not audit['prefill_calls'][layer]:
                audit['prefill_calls'][layer] += 1
            elif flat.shape[1] == 1 and audit['prefill_calls'][layer] == 1:
                audit['decode_calls'][layer] += 1
            else:
                raise RuntimeError('VRH intervention expected one native prefill and single-token decode')
            changed = change_head_output(flat, 0, heads, 1.0 if identity else 0.0)
            if gate:
                checks = audit.setdefault('operator_checks', {'calls': 0, 'only_intended_entries_change': True,
                                                               'intended_replacement_matches': True})
                checks['calls'] += 1
                before = flat.view(*flat.shape[:2], HEADS, -1)
                after = changed.view_as(before)
                unchanged = [head for head in range(HEADS) if head not in heads]
                expected = before[:, :, heads] if identity else torch.zeros_like(before[:, :, heads])
                checks['only_intended_entries_change'] &= torch.equal(before[:, :, unchanged], after[:, :, unchanged])
                checks['intended_replacement_matches'] &= torch.equal(expected, after[:, :, heads])
            return (changed,)

        return apply

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(observe_input, with_kwargs=True).remove)
        for layer in selection:
            attention = layers[layer].self_attn
            if attention.num_heads != HEADS or attention.num_key_value_heads != KEY_VALUE_HEADS:
                raise ValueError('VRH head IDs do not match native Qwen grouped-query attention')
            stack.callback(attention.o_proj.register_forward_pre_hook(output_hook(layer)).remove)
        yield audit

    if audit['image_prefix_calls'] != 1 or set(audit['prefill_calls'].values()) != {1}:
        raise RuntimeError('VRH intervention did not reach the native prefill')
    if len(set(audit['decode_calls'].values())) != 1:
        raise RuntimeError('VRH layers observed inconsistent decode counts')
    if gate:
        checks = audit['operator_checks']
        calls = len(selection) + sum(audit['decode_calls'].values())
        if checks['calls'] != calls or not (checks['only_intended_entries_change'] and
                                            checks['intended_replacement_matches']):
            raise RuntimeError('VRH output differs from the registered head intervention')
