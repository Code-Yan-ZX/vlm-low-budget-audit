"""Single-image keep-all runtime with individually scoped interventions."""

from contextlib import ExitStack, contextmanager
import hashlib
import math
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, ImageFilter

from scripts.rres_repair.common import MODEL, UPSTREAM

from .fused import fused_kernel, projection_gate, use_fused_projection
from .positions import position_probe
from .strokes import render


UNIFORM_FACTOR = {'uniform106': 1.06, 'uniform112': 1.12}


def image_hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def image_size(image):
    return list(image.size) if isinstance(image, Image.Image) else [image.shape[1], image.shape[0]]


def array_up2(image, torch):
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float()
    result = torch.nn.functional.interpolate(pixels, scale_factor=2., mode='bicubic', align_corners=False)
    return result[0].permute(1, 2, 0).contiguous().numpy()


class Runtime:
    def __init__(self):
        from scripts.hawk_full.engine import Engine

        self.engine = Engine(MODEL, upstream_path=UPSTREAM)
        from qwen_vl_utils.vision_process import to_rgb

        self.model = self.engine.model
        self.torch = self.engine.torch
        self.to_rgb = to_rgb
        self.module = self.model.model.visual.patch_embed
        self.kernel = fused_kernel(self.module.proj.weight)

    @contextmanager
    def view(self, arm):
        engine = self.engine
        processor = engine.processor.image_processor
        initial = engine.process_vision_info
        initial_resize = processor.do_resize
        state = {'vision_calls': 0}

        def process(batch):
            message, = batch[0]
            image, question = message['content']
            if arm in UNIFORM_FACTOR:
                pixels = math.ceil((image['min_pixels'] // 784) * UNIFORM_FACTOR[arm]) * 784
                image = image | {'min_pixels': pixels, 'max_pixels': pixels}
                state['uniform_budget_pixels'] = pixels
            source = None
            if arm in ('strokes', 'stroke_control'):
                location = urlparse(image['image'])
                if location.scheme != 'file' or location.netloc:
                    raise ValueError('Stroke rendering expects a local source image')
                with Image.open(Path(unquote(location.path))) as file:
                    source = self.to_rgb(file)
                image = image | {'image': source}
            images, videos = initial([[message | {'content': [image, question]}]])
            if images is None or len(images) != 1 or videos:
                raise ValueError('Expected a single stock still image')
            low = images[0]
            delivered = low
            if arm == 'up2':
                delivered = array_up2(low, self.torch)
            elif arm == 'sharp':
                delivered = low.filter(ImageFilter.UnsharpMask(radius=1., percent=100, threshold=2))
            elif source is not None:
                delivered, diagnostics = render(source, low, arm)
                state['stroke'] = diagnostics
            state['low'] = low
            state['delivered'] = delivered
            return [delivered], videos

        def visual_hook(_module, _args):
            state['vision_calls'] += 1

        hook = self.model.model.visual.register_forward_pre_hook(visual_hook)
        engine.process_vision_info = process
        if arm == 'up2':
            # The extended float raster is already divisible by the native processor factor.
            # Skipping its no-op PIL resize preserves the actual float values, including overshoot.
            processor.do_resize = False
        try:
            yield state
        finally:
            engine.process_vision_info = initial
            processor.do_resize = initial_resize
            hook.remove()

    def answer(self, item, arm, cap, *, forced=False, identity=False, deadline=None):
        with ExitStack() as stack:
            view = stack.enter_context(self.view(arm))
            change = None
            if arm == 'fused':
                change = stack.enter_context(use_fused_projection(self.engine, self.kernel, capture=identity))
            elif arm.startswith('pos_'):
                change = stack.enter_context(position_probe(self.engine, arm))
            result = self.engine.answer(item['image_path'], item['prompt'], variant='rres20',
                                        max_new_tokens=cap, force_length=forced, gate_mode=identity,
                                        return_first_logits=identity, deadline=deadline)
        low, delivered = view.pop('low'), view.pop('delivered')
        view.update(low_rgb_sha256=image_hash(low), delivered_sha256=image_hash(delivered),
                    low_size=image_size(low), delivered_size=image_size(delivered),
                    delivered_type='float32_rgb' if isinstance(delivered, np.ndarray) else 'uint8_rgb')
        if identity and arm == 'fused':
            view['projection_gate'] = projection_gate(self.module.proj.weight, change.pop('patches'),
                                                     change['grid'], self.kernel)
        if change is not None:
            view['operator'] = change
        width, height = view['delivered_size']
        if result['image_grid_thw'] != [[1, height // 14, width // 14]]:
            raise ValueError(f'GPU grid did not match the actual delivered image: {item["id"]}/{arm}')
        return result, view
