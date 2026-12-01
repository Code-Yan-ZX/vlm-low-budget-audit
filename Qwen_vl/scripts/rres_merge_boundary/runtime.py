"""Run the frozen native model while intervening only at the patch merger."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .phase import Layout, choose_phase


def tensor_sha(tensor):
    import torch

    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@dataclass
class CachedVision:
    grid: tuple[int, ...] | None = None
    layout: Layout | None = None
    features: object | None = None
    rgb_policy: str | None = None
    rgb_costs: dict | None = None
    vision_calls: int = 0
    source_sha: str | None = None
    processor_sha: str | None = None


def request(engine, item, arm, deadline, *, cap, fixed, cache=None, gate=False):
    torch = engine.torch
    visual = engine.model.model.visual
    process = engine.process_vision_info
    hooks = []
    cached = cache is not None and cache.features is not None
    active = cache if cache is not None else CachedVision()
    selected = {'arm': None if arm == 'cheap' else arm}
    trace = dict(blocks=0, merger_calls=0, selected=None)

    def choose(messages):
        images, videos = process(messages)
        if len(images) != 1 or videos:
            raise ValueError('Boundary probe requires exactly one static image')
        if active.rgb_policy is None:
            active.rgb_policy, active.rgb_costs = choose_phase(images[0])
        if selected['arm'] is None:
            selected['arm'] = active.rgb_policy
        return images, videos

    def capture_grid(module, args, kwargs):
        del args
        if arm == 'cheap' and selected['arm'] == 'native':
            return
        grid = kwargs['grid_thw'].detach().cpu()
        if grid.shape != (1, 3):
            raise ValueError('Boundary probe requires one native grid')
        grid_values = tuple(map(int, grid[0].tolist()))
        if grid_values[0] != 1 or module.spatial_merge_size != 2:
            raise ValueError('Expected a static image and stock 2x2 patch merger')
        window, _ = module.get_window_index(grid)
        active.grid = grid_values
        active.layout = Layout(*grid_values[1:], tuple(window.tolist()))
        active.vision_calls += 1

    def count_blocks(module, args, output):
        del module, args, output
        trace['blocks'] += 1

    def before_merger(module, args):
        del module
        trace['merger_calls'] += 1
        features, = args
        if cache is not None:
            if active.features is not None:
                raise ValueError('Encoder ran twice for one cached image')
            active.features = features
        if selected['arm'] == 'untouched' or (arm == 'cheap' and selected['arm'] == 'native'):
            return None
        index = torch.as_tensor(active.layout.patch_order(selected['arm']), device=features.device)
        return (features.index_select(0, index),)

    def from_cache(hidden_states, grid_thw):
        if tuple(map(int, grid_thw[0].tolist())) != active.grid:
            raise ValueError('Cached image grid differs from the fresh native prompt')
        if gate and tensor_sha(hidden_states) != active.processor_sha:
            raise ValueError('Fresh input image tensor does not match the original encoder input')
        index = torch.as_tensor(active.layout.patch_order(selected['arm']), device=active.features.device)
        out = visual.merger(active.features.index_select(0, index))
        reverse = torch.as_tensor(sorted(range(active.layout.tokens), key=active.layout.window.__getitem__),
                                  device=out.device)
        trace['merger_calls'] += 1
        return out.index_select(0, reverse)

    def capture_pixels(module, args, kwargs):
        del module, kwargs
        active.processor_sha = tensor_sha(args[0])

    def capture_output(module, args, kwargs, output):
        del module, args, kwargs
        trace['vision_output_sha256'] = tensor_sha(output)

    if arm == 'cheap' or (cache is not None and not cached):
        engine.process_vision_info = choose
    try:
        if cached:
            visual.forward = from_cache
        elif arm != 'untouched' or cache is not None:
            # Skip all additional hooks in the actual stock timing path.
            if gate:
                hooks.append(visual.register_forward_pre_hook(capture_pixels, with_kwargs=True))
            hooks.append(visual.register_forward_pre_hook(capture_grid, with_kwargs=True))
            hooks.append(visual.merger.register_forward_pre_hook(before_merger))
        if gate:
            hooks.append(visual.register_forward_hook(capture_output, with_kwargs=True))
            hooks.append(visual.blocks[-1].register_forward_hook(count_blocks))
        result = engine.answer(item['image_path'], item['prompt'], variant='rres20',
                               max_new_tokens=cap, force_length=fixed, deadline=deadline,
                               gate_mode=gate, return_first_logits=gate)
    finally:
        for hook in hooks:
            hook.remove()
        if cached:
            del visual.forward
        engine.process_vision_info = process
    # Record full feature bytes once per image, after the timed request.
    if cache is not None and cache.source_sha is None and cache.features is not None:
        cache.source_sha = tensor_sha(cache.features)
    if cache is not None:
        trace['source_patch_feature_sha256'] = cache.source_sha
        trace['vision_encodings_for_image'] = cache.vision_calls
    trace['selected'] = selected['arm']
    result['boundary'] = trace
    return result
