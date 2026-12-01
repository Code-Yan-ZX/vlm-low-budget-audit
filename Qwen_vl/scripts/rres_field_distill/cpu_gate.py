"""Check materialized field edits and both real processor paths without model weights."""

from argparse import ArgumentParser
from pathlib import Path
import sys

from scripts.rres_repair.common import MODEL, UPSTREAM, save

from .protocol import RUN, VARIANTS, VIEWS, load_manifest
from .runtime import capture_rgb, stock_geometry, view_audit


def checked(run):
    frozen_runtime = (UPSTREAM / '.runtime/python').resolve()
    sys.path.insert(0, str(frozen_runtime))
    import numpy as np
    from PIL import Image
    import torch
    import transformers
    import qwen_vl_utils
    from qwen_vl_utils.vision_process import smart_resize

    if torch.cuda.is_initialized() or any(not Path(m.__file__).resolve().is_relative_to(frozen_runtime)
                                         for m in (transformers, qwen_vl_utils)):
        raise ValueError('CPU qualification loaded an unexpected runtime')
    processor = transformers.AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    manifest, _ = load_manifest(run)
    samples = manifest['gate'][:2] + [item for item in manifest['train'] if item.get('variants')][:2]
    sample_ids = {item['id'] for item in samples}
    results = []
    for item in manifest['gate'] + [item for item in manifest['train'] if item.get('variants')]:
        variants = item['variants']
        shapes = {}
        signatures = {}
        for variant in VARIANTS:
            variant_item = variants[variant]
            with Image.open(variant_item['image_path']) as f:
                shapes[variant] = np.asarray(f.convert('RGB'))
            path = str(Path(variant_item['image_path']).resolve())
            height, width = shapes[variant].shape[:2]
            geometry = stock_geometry(smart_resize, width, height)
            image = {'type': 'image', 'image': 'file://' + path,
                     'min_pixels': geometry['low_pixels'], 'max_pixels': geometry['low_pixels']}
            messages = [{'role': 'user', 'content': [image, {'type': 'text', 'text': item['prompt']}]}]
            signatures[variant] = {}
            for view in VIEWS:
                if view == 'up' and item['id'] not in sample_ids:
                    continue
                (images, videos), pixels = capture_rgb(qwen_vl_utils.process_vision_info, [messages], view,
                                                       geometry, Image.Resampling.BICUBIC)
                signatures[variant][view] = view_audit(pixels, view)
                if item['id'] in sample_ids:
                    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    generation = processor(text=rendered, images=images, videos=videos, padding=True, return_tensors='pt')
                    unchanged = processor.image_processor(images=images, do_resize=False, return_tensors='pt')
                    if not torch.equal(generation.image_grid_thw, unchanged.image_grid_thw) or not torch.equal(
                            generation.pixel_values, unchanged.pixel_values):
                        raise ValueError(f'Processor resampled the captured raster at {item["id"]}/{variant}/{view}')
                    signatures[variant][view]['processor_grid'] = generation.image_grid_thw.tolist()
            pair = signatures[variant]
            if 'up' in pair and pair['native']['delivered_rgb_sha256'] != pair['up']['low_rgb_sha256']:
                raise ValueError('Processor input lost the native RGB ancestor')
        for variant in VARIANTS[1:]:
            delta = np.any(shapes[variant] != shapes['base'], axis=-1)
            x0, y0, x1, y1 = variants[variant]['edited_box_xyxy']
            if delta.sum() != variants[variant]['source_pixels_changed'] or delta.sum() != delta[y0:y1, x0:x1].sum():
                raise ValueError(f'Image alteration falls outside the declared field at {item["id"]}/{variant}')
        base_hash = signatures['base']['native']['delivered_rgb_sha256']
        results.append({'id': item['id'], 'role': item['role'], 'signatures': signatures,
                        'target_collision_native': base_hash == signatures['target_edit']['native']['delivered_rgb_sha256'],
                        'distractor_collision_native': base_hash == signatures['distractor_edit']['native']['delivered_rgb_sha256']})
    if torch.cuda.is_initialized():
        raise AssertionError('CPU qualification unexpectedly initialized CUDA')
    save(run / 'cpu_gates.json', {'passed': True, 'family_count': len(results),
                                  'processor_family_count': len(samples), 'items': results,
                                  'target_collisions_native': sum(r['target_collision_native'] for r in results),
                                  'distractor_collisions_native': sum(r['distractor_collision_native'] for r in results)})
    print(f'CPU qualification passed, {len(results)} field families, {len(samples)} full processor audits', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    checked(parser.parse_args().run.resolve())
