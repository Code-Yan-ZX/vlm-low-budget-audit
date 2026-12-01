"""Real pinned processor and equal-raster gates before the GPU launch."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from scripts.rres_repair.common import MODEL, UPSTREAM, save

from .fused import unpack_native
from .protocol import RUN, read_roster
from .runtime import array_up2, image_hash
from .strokes import render


def verify(run):
    runtime = (UPSTREAM / '.runtime/python').resolve()
    sys.path.insert(0, str(runtime))
    import qwen_vl_utils
    from qwen_vl_utils.vision_process import smart_resize, to_rgb
    import transformers

    if any(not Path(mod.__file__).resolve().is_relative_to(runtime) for mod in (qwen_vl_utils, transformers)):
        raise ValueError('CPU gate loaded a different processor revision')
    processor = transformers.AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    manifest, _ = read_roster(run)
    results = []
    for item in (manifest['text'][0], manifest['chart'][0], manifest['mechanism'][0]):
        path = item['image_path']
        with Image.open(path) as image:
            source = to_rgb(image)
        h, w = smart_resize(source.height, source.width, factor=28, min_pixels=1280*784, max_pixels=16384*784)
        budget = ((h*w//784 + 4)//5)*784
        element = {'type': 'image', 'image': 'file://' + path, 'min_pixels': budget, 'max_pixels': budget}
        message = [{'role': 'user', 'content': [element, {'type': 'text', 'text': item['prompt']}]}]
        low, _ = qwen_vl_utils.process_vision_info([message])
        from_source, _ = qwen_vl_utils.process_vision_info([[message[0] | {'content': [element | {'image': source}, message[0]['content'][1]]}]])
        if image_hash(low[0]) != image_hash(from_source[0]):
            raise ValueError('Source image reuse changed the stock low pixels')
        text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        stock = processor(text=text, images=low, return_tensors='pt')
        up = array_up2(low[0], torch)
        processor.image_processor.do_resize = False
        try:
            high = processor(text=text, images=[up], return_tensors='pt')
        finally:
            processor.image_processor.do_resize = True
        _, low_h, low_w = stock.image_grid_thw.tolist()[0]
        _, high_h, high_w = high.image_grid_thw.tolist()[0]
        dummy_weight = torch.empty((1, 3, 2, 14, 14))
        low_packed = unpack_native(stock.pixel_values, (low_h, low_w), dummy_weight)
        high_packed = unpack_native(high.pixel_values, (high_h, high_w), dummy_weight)
        equivalent = torch.nn.functional.interpolate(low_packed, scale_factor=2., mode='bicubic', align_corners=False)
        error = float((high_packed - equivalent).abs().max())
        if (high_h, high_w) != (2 * low_h, 2 * low_w) or error >= 1e-5:
            raise ValueError(f'High processor did not preserve the float same-pixel raster: max error {error}')
        candidates = [np.array(render(source, low[0], tag)[0], dtype=np.int16)
                      for tag in ('strokes', 'stroke_control')]
        rgb = np.array(low[0], dtype=np.int16)
        if not np.array_equal(np.abs(candidates[0] - rgb), np.abs(candidates[1] - rgb)):
            raise ValueError('Numeric stroke control differs in pixel dose')
        results.append({'id': item['id'], 'stock_grid': stock.image_grid_thw.tolist(),
                        'high_grid': high.image_grid_thw.tolist(), 'float_up_max_error': error,
                        'stock_rgb_reuse_exact': True, 'stroke_per_pixel_dose_exact': True})
    if torch.cuda.is_initialized():
        raise AssertionError('CPU gate initialized CUDA')
    save(run / 'cpu_gates.json', {'passed': True, 'items': results})
    print('Real processor, exact stock reuse, floating 2×, and stroke control passed for 3 items', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    verify(parser.parse_args().run.resolve())
