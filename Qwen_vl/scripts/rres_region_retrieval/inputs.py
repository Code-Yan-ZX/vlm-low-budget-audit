"""Budget matching and native two-view requests for the retrieval experiment."""

from bisect import bisect_left
from contextlib import contextmanager
import math
from pathlib import Path
import time

from PIL import Image

from scripts.rres_crop_probe.inputs import (
    GRID_STEP, PairPrompt, area_tokens, crop_from_view, digest, dimensions,
    effective_wh, observe_context,
)
from scripts.rres_repair.common import MAX_PIXELS, MIN_PIXELS


def _axis_starts(length):
    """Three overlapping windows with equal extent along this axis."""
    extent = round(0.38 * length)
    last = length - extent
    return extent, (0, last // 2, last)


def _candidate_grids(source_wh, min_tokens, max_tokens):
    """Yield grids whose logarithmic aspect distortion is at most 0.12."""
    if min_tokens > max_tokens:
        return
    aspect = source_wh[0] / source_wh[1]
    aspect_low, aspect_high = aspect * math.exp(-0.12), aspect * math.exp(0.12)
    width_min = max(1, math.ceil(math.sqrt(min_tokens * aspect_low)))
    width_max = math.floor(math.sqrt(max_tokens * aspect_high))
    for width in range(width_min, width_max + 1):
        height_min = max(1, math.ceil(max(min_tokens / width, width / aspect_high)))
        height_max = math.floor(min(max_tokens / width, width / aspect_low))
        for height in range(height_min, height_max + 1):
            distortion = abs(math.log(width / (height * aspect)))
            yield (width * GRID_STEP, height * GRID_STEP), width * height, distortion


def _uniform_options(resize, source_wh, target_tokens, preferred_request, preferred_wh):
    """Search native rounded grids around the desired actual token count."""
    radius = max(32, math.ceil(0.12 * target_tokens))
    best_by_count = {area_tokens(preferred_wh): (preferred_request, preferred_wh)}
    choices = sorted(range(max(1, target_tokens - radius), target_tokens + radius + 1),
                     key=lambda budget: (abs(budget - preferred_request), budget))
    for budget in choices:
        wh = effective_wh(resize, source_wh, budget)
        best_by_count.setdefault(area_tokens(wh), (budget, wh))
    return best_by_count


def _closest(sorted_values, target):
    index = bisect_left(sorted_values, target)
    return sorted_values[max(0, index - 1):index + 1]


def prepare_geometry(item, smart_resize):
    """Select near-matched native grids using source geometry alone."""
    source_wh = tuple(item['source_wh'])
    native_h, native_w = smart_resize(source_wh[1], source_wh[0], factor=GRID_STEP,
                                    min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    native_tokens = area_tokens((native_w, native_h))
    baseline_requested = math.ceil(native_tokens * .2)
    baseline_wh = effective_wh(smart_resize, source_wh, baseline_requested)
    baseline_tokens = area_tokens(baseline_wh)
    uniform = _uniform_options(smart_resize, source_wh, baseline_tokens, baseline_requested, baseline_wh)
    uniform_counts = sorted(uniform)

    crop_min = math.ceil(0.18 * baseline_tokens)
    crop_max = math.floor(0.34 * baseline_tokens)
    context_min = math.ceil(0.70 * baseline_tokens)
    context_max = math.floor(0.82 * baseline_tokens)
    tolerance = max(8, baseline_tokens * 0.03)
    best = None
    for context_wh, context_tokens, context_aspect in _candidate_grids(source_wh, context_min, context_max):
        box_width, x_starts = _axis_starts(context_wh[0])
        box_height, y_starts = _axis_starts(context_wh[1])
        crop_by_count = {}
        for crop_wh, crop_tokens, crop_aspect in _candidate_grids((box_width, box_height), crop_min, crop_max):
            candidate = (crop_aspect, crop_wh)
            old = crop_by_count.get(crop_tokens)
            if old is None or candidate < old:
                crop_by_count[crop_tokens] = candidate
        for crop_tokens in _closest(sorted(crop_by_count), baseline_tokens - context_tokens):
            pair_tokens = context_tokens + crop_tokens
            pair_delta = abs(pair_tokens - baseline_tokens)
            uniform_tokens = min(_closest(uniform_counts, pair_tokens),
                                 key=lambda tokens: (abs(tokens - pair_tokens), tokens))
            uniform_delta = abs(uniform_tokens - pair_tokens)
            if pair_delta > tolerance or uniform_delta > max(8, pair_tokens * 0.03):
                continue
            crop_aspect, crop_wh = crop_by_count[crop_tokens]
            local_sampling = (crop_tokens / baseline_tokens) / (
                box_width * box_height / (context_wh[0] * context_wh[1]))
            if local_sampling < 1.15:
                continue
            rank = (pair_delta, uniform_delta,
                    abs(context_tokens / baseline_tokens - 0.75) + 0.25 * (context_aspect + crop_aspect),
                    context_wh, crop_wh)
            if best is None or rank < best[0]:
                boxes = [[x, y, x + box_width, y + box_height] for y in y_starts for x in x_starts]
                best = (rank, context_wh, crop_wh, boxes, pair_tokens, uniform_tokens, local_sampling)
    if best is None:
        raise ValueError(f'No matched context/crop grid for {item["id"]}')

    _, context_wh, crop_wh, boxes, pair_tokens, uniform_tokens, local_sampling = best
    box_wh = (boxes[0][2], boxes[0][3])
    fractions = [box / size for box, size in zip(box_wh, context_wh)]
    original_box_wh = [fraction * size for fraction, size in zip(fractions, source_wh)]
    baseline_box_wh = [fraction * size for fraction, size in zip(fractions, baseline_wh)]
    available_crop = math.prod(min(output, source) for output, source in zip(crop_wh, original_box_wh))
    available_context = math.prod(min(output, source) for output, source in zip(box_wh, original_box_wh))
    available_baseline = math.prod(min(output, source) for output, source in zip(baseline_box_wh, original_box_wh))
    uniform_requested, uniform_wh = uniform[uniform_tokens]
    plus_target = math.ceil(1.25 * baseline_tokens)
    plus_default_wh = effective_wh(smart_resize, source_wh, plus_target)
    plus_options = _uniform_options(smart_resize, source_wh, plus_target, plus_target,
                                    plus_default_wh)
    uniform_plus_tokens = min(plus_options, key=lambda tokens: (abs(tokens - plus_target), tokens))
    uniform_plus_requested, uniform_plus_wh = plus_options[uniform_plus_tokens]
    return {
        'baseline_wh': list(baseline_wh), 'baseline_tokens': baseline_tokens,
        'baseline_requested_pixels': baseline_requested * GRID_STEP**2,
        'context_wh': list(context_wh), 'crop_wh': list(crop_wh), 'boxes': boxes,
        'pair_tokens': pair_tokens, 'context_tokens': area_tokens(context_wh),
        'crop_tokens': area_tokens(crop_wh), 'local_sampling_vs_baseline': local_sampling,
        'local_linear_sampling_vs_baseline': math.sqrt(local_sampling),
        'source_limited_sampling_vs_baseline': available_crop / available_baseline,
        'source_limited_sampling_vs_context': available_crop / available_context,
        'uniform_wh': list(uniform_wh), 'uniform_tokens': uniform_tokens,
        'uniform_requested_pixels': uniform_requested * GRID_STEP**2,
        'uniform_plus_wh': list(uniform_plus_wh), 'uniform_plus_tokens': uniform_plus_tokens,
        'uniform_plus_requested_pixels': uniform_plus_requested * GRID_STEP**2,
    }


def open_views(item, geometry):
    """Use the pixel conversion and default RGB resize of the stock loader."""
    from qwen_vl_utils.vision_process import to_rgb

    with Image.open(Path(item['image_path'])) as raw:
        if list(raw.size) != list(item['source_wh']):
            raise ValueError(f'Frozen source dimensions changed for {item["id"]}')
        source = to_rgb(raw)
    return source, source.resize(tuple(geometry['context_wh']))


@contextmanager
def pair_request(engine, item, geometry, candidate, mode, capture, views=None):
    """Add the second standard Qwen image slot for this one request."""
    if not (isinstance(candidate, int) and 0 <= candidate < len(geometry['boxes'])):
        raise ValueError('Crop candidate must index the frozen region bank')
    process, processor = engine.process_vision_info, engine.processor
    prompt = PairPrompt(processor, capture)
    captures = {}
    crop_geometry = {'context_box': geometry['boxes'][candidate], 'crop_wh': geometry['crop_wh']}

    def read_images(batch):
        started = time.perf_counter()
        if [el['type'] for el in batch[0][0]['content']] != ['image', 'image', 'text']:
            raise ValueError('Unexpected matched-resolution request structure')
        source, context = views if views is not None else open_views(item, geometry)
        if (source.size != tuple(item['source_wh']) or context.size != tuple(geometry['context_wh'])
                or context.mode != 'RGB' or source.mode != 'RGB'):
            raise ValueError('The supplied source or overview differs from the frozen RGB grid')
        crop = crop_from_view(source, context, crop_geometry, mode == 'hr')
        captures['crop_preprocess_seconds'] = time.perf_counter() - started
        if capture:
            captures.update(context=context, crop=crop)
        return [context, crop], None

    engine.processor, engine.process_vision_info = prompt, read_images
    try:
        yield captures, prompt
    finally:
        engine.processor, engine.process_vision_info = processor, process


def answer(engine, item, geometry, mode, candidate, cap, forced, deadline, gate=False, views=None):
    """Generate using the qualified stock full-keep interface."""
    options = dict(max_new_tokens=cap, force_length=forced, deadline=deadline,
                   gate_mode=gate, return_first_logits=gate, keep_ratio=1.)
    if mode in ('hr', 'lr'):
        with pair_request(engine, item, geometry, candidate, mode, gate, views) as (captures, prompt):
            result = engine.answer(item['image_path'], item['prompt'], variant='full',
                                   min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, **options)
        if gate and prompt.patch_boundary is not None:
            captures['context_patch_sha256'] = digest(prompt.patch_boundary.contiguous().numpy().tobytes())
        expected = [geometry['context_wh'], geometry['crop_wh']]
    elif mode in ('uniform', 'uniform_plus'):
        budget = geometry[f'{mode}_requested_pixels']
        result = engine.answer(item['image_path'], item['prompt'], variant='full',
                               min_pixels=budget, max_pixels=budget, **options)
        expected, captures = [geometry[f'{mode}_wh']], {}
    elif mode == 'rres':
        with observe_context(engine, gate) as captures:
            result = engine.answer(item['image_path'], item['prompt'], variant='rres20', **options)
        expected = [geometry['baseline_wh']]
    else:
        raise ValueError('Unregistered retrieval input mode: ' + mode)
    result['expected_image_wh'] = expected
    result['expected_visual_tokens'] = sum(area_tokens(wh) for wh in expected)
    result['geometry_matches'] = [list(dimensions(g)) for g in result['image_grid_thw'] or []] == expected
    result['crop_candidate'] = candidate
    result['crop_preprocess_seconds'] = captures.pop('crop_preprocess_seconds', None)
    if gate:
        for key, value in captures.items():
            if key in ('context', 'crop'):
                result[f'{key}_rgb_sha256'] = digest(value.tobytes())
            else:
                result[key] = value
    return result
