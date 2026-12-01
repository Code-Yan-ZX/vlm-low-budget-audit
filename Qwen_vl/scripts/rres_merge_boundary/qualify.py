"""Qualify real packets and the frozen small vision tower on CPU."""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
import sys
from types import SimpleNamespace

from scripts.rres_repair.common import read, save, sha

from .common import DEFAULT_RUN, MAX_PIXELS, MIN_PIXELS, MODEL, UPSTREAM
from .phase import ARMS, Layout, choose_phase
from .runtime import CachedVision, request, tensor_sha


def imports():
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    from transformers import AutoProcessor
    from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

    return AutoProcessor, Qwen2_5_VLVisionConfig, Qwen2_5_VisionTransformerPretrainedModel


def small_tower(tower_class, config_class):
    import torch

    torch.manual_seed(20261120)
    config = config_class(depth=2, hidden_size=32, intermediate_size=64, out_hidden_size=24,
                          num_heads=4, fullatt_block_indexes=[1], window_size=56)
    config._attn_implementation = 'sdpa'
    tower = tower_class(config).eval()
    grid = torch.tensor([[1, 8, 12]])
    pixels = torch.randn(96, 3 * 2 * 14 * 14)
    patch_order, _ = tower.get_window_index(grid)
    layout = Layout(8, 12, tuple(patch_order.tolist()))
    reverse = patch_order.argsort()
    captured = []

    def capture(module, args):
        del module
        captured.append(args[0])

    with torch.inference_mode():
        hook = tower.merger.register_forward_pre_hook(capture)
        try:
            direct = tower(pixels, grid)
        finally:
            hook.remove()
        assert len(captured) == 1
        results = {}
        for arm in ARMS:
            permutation = layout.patch_order(arm)
            assert sorted(permutation.tolist()) == list(range(96)), arm
            out = tower.merger(captured[0][torch.tensor(permutation)])[reverse]
            assert out.shape == (24, 24)
            assert torch.equal(out, direct) == (arm == 'native'), arm
            results[arm] = tensor_sha(out)
        from PIL import Image

        engine = SimpleNamespace(torch=torch, model=SimpleNamespace(model=SimpleNamespace(visual=tower)))
        process = lambda messages: ([Image.new('RGB', (12 * 14, 8 * 14))], None)
        engine.process_vision_info = process

        def answer(image_path, prompt, *, variant, **kwargs):
            assert variant == 'rres20'
            engine.process_vision_info(None)
            return {'image_embeddings': tensor_sha(tower(pixels, grid_thw=grid))}

        engine.answer = answer
        item = {'image_path': 'mock', 'prompt': 'mock'}
        cache = CachedVision()
        options = dict(deadline=None, cap=16, fixed=True, gate=True)
        stock = request(engine, item, 'untouched', **options)
        first = request(engine, item, 'native', cache=cache, **options)
        reuse = request(engine, item, 'native', cache=cache, **options)
        for outcome in (stock, first, reuse):
            assert outcome['image_embeddings'] == results['native']
        for arm in ARMS[1:]:
            fresh = request(engine, item, arm, **options)
            reuse = request(engine, item, arm, cache=cache, **options)
            assert fresh['image_embeddings'] == reuse['image_embeddings'] == results[arm]
            assert fresh['boundary']['blocks'] == 1 and reuse['boundary']['blocks'] == 0
        routed = request(engine, item, 'cheap', **options)
        assert routed['boundary']['selected'] == 'native' and routed['image_embeddings'] == results['native']
        assert cache.vision_calls == 1 and engine.process_vision_info is process and 'forward' not in tower.__dict__
    return {'grid': grid.tolist(), 'shared_features': tensor_sha(captured[0]), 'outputs': results,
            'wrapped_native_and_cached_calls': True}


def qualify(run=DEFAULT_RUN):
    import torch

    torch.set_num_threads(4)
    processor_class, config_class, tower_class = imports()
    from PIL import Image, ImageChops
    from qwen_vl_utils import process_vision_info, smart_resize

    mini = small_tower(tower_class, config_class)
    processor = processor_class.from_pretrained(str(MODEL), local_files_only=True)
    items = read(run / 'data/manifest.json')
    cpu = {}
    numeric = defaultdict(list)
    proofs = {row['parent']: row for row in read(run / 'data/geometry_private.json')['numeric']}
    for item in items:
        uid = item['id']
        assert sha(item['image_path']) == item['image_sha256']
        with Image.open(item['image_path']) as image:
            h, w = smart_resize(image.height, image.width, factor=28, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        pixels = math.ceil(.2 * h * w / 784) * 784
        messages = [{'role': 'user', 'content': [
            {'type': 'image', 'image': 'file://' + item['image_path'], 'min_pixels': pixels, 'max_pixels': pixels},
            {'type': 'text', 'text': item['prompt']},
        ]}]
        prompt = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info([messages])
        packet = processor(text=prompt, images=images, videos=videos, padding=True, return_tensors='pt')
        grid = packet.image_grid_thw[0].tolist()
        assert len(images) == 1 and videos is None and grid == [1, images[0].height // 14, images[0].width // 14]
        assert packet.pixel_values.shape[0] == grid[1] * grid[2]
        tokens = grid[1] * grid[2] // 4
        assert int((packet.input_ids == processor.image_token_id).sum()) == tokens
        chosen, costs = choose_phase(images[0])
        layout = Layout(grid[1], grid[2], tuple(range(tokens)))
        for arm in ARMS:
            assert sorted(layout.patch_order(arm).tolist()) == list(range(grid[1] * grid[2]))
        cpu[uid] = {'grid': grid, 'tokens': tokens, 'processor_patch_sha256': tensor_sha(packet.pixel_values),
                    'vision_input_bf16_sha256': tensor_sha(packet.pixel_values.to(torch.bfloat16)),
                    'input_ids_sha256': tensor_sha(packet.input_ids), 'phase': chosen, 'scan_cost': costs}
        if item['panel'] == 'numeric':
            assert images[0].size == (448, 448)
            numeric[item['parent']].append((uid, cpu[uid], images[0]))
    resized_proofs = {}
    for parent, (left, right) in numeric.items():
        _, first, image1 = left
        _, second, image2 = right
        assert first['input_ids_sha256'] == second['input_ids_sha256'], parent
        assert first['processor_patch_sha256'] != second['processor_patch_sha256'], parent
        xyxy = ImageChops.difference(image1, image2).getbbox()
        assert xyxy and min(xyxy[:2]) >= 28 and max(xyxy[2:]) < 420, parent
        layout = Layout(32, 32, tuple(range(256)))
        proof = proofs[parent]
        within = layout.crossing(xyxy, proof['within'])
        across = layout.crossing(xyxy, proof['across'])
        assert not any(within) and across[int(proof['changed_axis'] == 'up')], (parent, xyxy, within, across)
        resized_proofs[parent] = {'bbox_rres_after_resize': xyxy, 'crosses_in': proof['across'],
                                  'within_in': proof['within']}
    result = {'complete': True, 'tiny_tower': mini, 'items': cpu, 'numeric_resized': resized_proofs}
    save(run / 'cpu_gates.json', result)
    print(f'Qualified {len(cpu)} processor packets, {len(numeric)} edits and the native tiny CPU tower', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=type(DEFAULT_RUN), default=DEFAULT_RUN)
    qualify(parser.parse_args().run)
