"""Reuse the frozen Engine request with native one- or two-image prompts."""

from contextlib import contextmanager
import hashlib
from pathlib import Path


GRID_STEP = 28
CROP_TARGET = 64


def dimensions(grid):
    t, height, width = grid
    if t != 1 or height % 2 or width % 2:
        raise ValueError('Expected one static image on a merged 28px patch grid')
    return width * 14, height * 14


def area_tokens(wh):
    w, h = wh
    if min(wh) < GRID_STEP or w % GRID_STEP or h % GRID_STEP:
        raise ValueError('Invalid image pixel grid')
    return w * h // GRID_STEP**2


def crop_box(roi, wh):
    """Align both views to the same integer rectangle on the context grid."""
    w, h = wh
    x0, y0, x1, y1 = roi
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f'Invalid normalized rectangle: {roi}')
    box = (round(w*x0), round(h*y0), round(w*x1), round(h*y1))
    if box[2]-box[0] < 2 or box[3]-box[1] < 2:
        raise ValueError(f'Rectangle has fewer than two low-resolution pixels: {box}')
    return box


def effective_wh(resize, wh, budget):
    w, h = wh
    height, width = resize(h, w, factor=GRID_STEP,
                           min_pixels=budget*GRID_STEP**2, max_pixels=budget*GRID_STEP**2)
    return width, height


def plan_geometry(item, resize):
    """Match the uniform arm to actual geometry, using no answers or model calls."""
    context = tuple(item['context_wh'])
    box = crop_box(item['roi'], context)
    box_wh = (box[2]-box[0], box[3]-box[1])
    budgets = sorted(range(CROP_TARGET-16, CROP_TARGET+17), key=lambda n: (abs(n-CROP_TARGET), n))
    for crop_budget in budgets:
        crop = effective_wh(resize, box_wh, crop_budget)
        total = area_tokens(context) + area_tokens(crop)
        candidates = []
        for requested in range(max(1, total - 48), total + 49):
            uniform = effective_wh(resize, item['source_wh'], requested)
            candidates.append((abs(area_tokens(uniform)-total), abs(requested-total), requested, uniform))
        mismatch, _, requested, uniform = min(candidates)
        if mismatch <= max(8, total * .03):
            break
    else:
        raise ValueError('No close token-matched uniform size for ' + item['id'])
    return {'context_wh': list(context), 'context_box': list(box), 'crop_wh': list(crop),
            'crop_requested_tokens': crop_budget,
            'uniform_wh': list(uniform), 'uniform_requested_pixels': requested * GRID_STEP**2,
            'crop_pair_tokens': total, 'uniform_tokens': area_tokens(uniform),
            'uniform_token_delta': area_tokens(uniform) - total}


def crop_from_view(source, context, geometry, from_original):
    box = geometry['context_box']
    if from_original:
        box = tuple(value * source.size[i % 2] / context.size[i % 2] for i, value in enumerate(box))
    pixels = source if from_original else context
    return pixels.resize(tuple(geometry['crop_wh']), resample=3, box=box)  # PIL BICUBIC


class PairPrompt:
    """Extend only the one active request's public processor calls."""

    def __init__(self, processor, capture):
        self.processor = processor
        self.capture = capture
        self.patch_boundary = None

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def apply_chat_template(self, batch, **kwargs):
        content = batch[0][0]['content']
        if len(batch) != 1 or len(batch[0]) != 1 or [x['type'] for x in content] != ['image', 'text']:
            raise ValueError('Unexpected native request structure')
        content.insert(1, {'type': 'image', '_crop_probe': True})
        return self.processor.apply_chat_template(batch, **kwargs)

    def __call__(self, **kwargs):
        batch = self.processor(**kwargs)
        if self.capture:
            n = int(batch.image_grid_thw[0].prod())
            self.patch_boundary = batch.pixel_values[:n]
        return batch


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def observe_context(engine, capture):
    """Read context pixels without changing the native one-image request."""
    process = engine.process_vision_info
    captured = {}

    def read_context(batch):
        images, videos = process(batch)
        captured['context'] = images[0]
        return images, videos

    if capture:
        engine.process_vision_info = read_context
    try:
        yield captured
    finally:
        engine.process_vision_info = process


@contextmanager
def pair_request(engine, item, original, capture):
    from qwen_vl_utils.vision_process import to_rgb

    process = engine.process_vision_info
    processor = engine.processor
    pair = PairPrompt(processor, capture)
    captured = {}

    def read_images(batch):
        message = batch[0][0]
        context_el, crop_el, text_el = message['content']
        if not crop_el.get('_crop_probe'):
            raise ValueError('Second image placeholder was not present')
        with engine.Image.open(Path(item['image_path'])) as raw:
            source = to_rgb(raw)
        source_el = {**context_el, 'image': source}
        images, videos = process([[{**message, 'content': [source_el, text_el]}]])
        context = images[0]
        if videos or len(images) != 1 or list(context.size) != item['geometry']['context_wh']:
            raise ValueError('Context processor output differs from the frozen R-res grid')
        crop = crop_from_view(source, context, item['geometry'], original)
        if capture:
            captured.update(context=context, crop=crop)
        return [context, crop], None

    engine.processor = pair
    engine.process_vision_info = read_images
    try:
        yield captured, pair
    finally:
        engine.process_vision_info = process
        engine.processor = processor


def answer(engine, item, arm, cap, forced, deadline, gate=False):
    geometry = item['geometry']
    options = dict(max_new_tokens=cap, force_length=forced, deadline=deadline, gate_mode=gate,
                   return_first_logits=gate, keep_ratio=1.)
    if arm in ('crop_lr', 'crop_hr'):
        with pair_request(engine, item, arm == 'crop_hr', gate) as (captured, pair):
            result = engine.answer(item['image_path'], item['prompt'], variant='rres20', **options)
        if gate:
            captured['context_patch_sha256'] = digest(pair.patch_boundary.contiguous().numpy().tobytes())
        expected = [geometry['context_wh'], geometry['crop_wh']]
    elif arm == 'uniform':
        budget = geometry['uniform_requested_pixels']
        result = engine.answer(item['image_path'], item['prompt'], variant='full',
                               min_pixels=budget, max_pixels=budget, **options)
        expected, captured = [geometry['uniform_wh']], {}
    elif arm == 'rres':
        with observe_context(engine, gate) as captured:
            result = engine.answer(item['image_path'], item['prompt'], variant='rres20', **options)
        expected = [geometry['context_wh']]
    else:
        raise ValueError('Unregistered crop probe arm: ' + arm)
    result['expected_image_wh'] = expected
    result['expected_visual_tokens'] = sum(area_tokens(wh) for wh in expected)
    result['geometry_matches'] = [list(dimensions(g)) for g in (result['image_grid_thw'] or [])] == expected
    if gate:
        for field, value in captured.items():
            field = field + '_rgb_sha256' if field in ('context', 'crop') else field
            result[field] = digest(value.tobytes()) if hasattr(value, 'tobytes') else value
    return result
