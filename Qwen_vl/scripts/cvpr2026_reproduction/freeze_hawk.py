"""CPU-only geometry qualification and immutable dependency manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118'
UP = RUN / 'upstream/HAWK'
MODEL = Path('/home/dell/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise FileExistsError(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def main():
    for path in [UP / '.runtime/python', UP / 'src']:
        sys.path.insert(0, str(path))
    import torch
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info, smart_resize
    assert not torch.cuda.is_initialized(), 'CPU preparation must not initialize CUDA'
    tests = RUN / 'hawk_setup/cpu_tests_status.json'
    assert json.loads(tests.read_text())['exit_code'] == 0
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    rows = json.loads((RUN / 'data/manifest.json').read_text())['items']
    geometry = []
    for row in rows:
        variants = {}
        for name in ['native', 'rres20']:
            lo, hi = 1280 * 784, 16384 * 784
            if name == 'rres20':
                from PIL import Image
                import math
                with Image.open(row['image_path']) as im:
                    h, w = smart_resize(im.height, im.width, factor=28, min_pixels=lo, max_pixels=hi)
                lo = hi = max(1, math.ceil(h * w / 784 * .2)) * 784
            messages = [{'role': 'user', 'content': [
                {'type': 'image', 'image': 'file://' + row['image_path'], 'min_pixels': lo, 'max_pixels': hi},
                {'type': 'text', 'text': row['prompt']}]}]
            text = processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
            images, videos = process_vision_info([messages])
            inputs = processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
            n = int((inputs.image_grid_thw.prod(dim=1) // 4).sum())
            assert int((inputs.input_ids == 151655).sum()) == n
            variants[name] = {'visual_tokens': n, 'grid': inputs.image_grid_thw.tolist(),
                              'input_tokens': int(inputs.input_ids.shape[1]),
                              'input_ids_sha256': hashlib.sha256(inputs.input_ids.numpy().tobytes()).hexdigest(),
                              'min_pixels': lo, 'max_pixels': hi}
            del inputs, images, videos
        geometry.append({'id': row['id'], 'dataset': row['dataset'],
                         'native_visual_tokens': variants['native']['visual_tokens'], **variants})
    assert len(geometry) == 96 and not torch.cuda.is_initialized()
    save(RUN / 'data/geometry.json', {'items': geometry, 'cuda_initialized': False})
    print('CPU geometry qualified', {d: [min(x['native_visual_tokens'] for x in geometry if x['dataset'] == d),
                                       max(x['native_visual_tokens'] for x in geometry if x['dataset'] == d)]
                                      for d in sorted({x['dataset'] for x in geometry})}, flush=True)
    snapshot = RUN / 'snapshot_hawk_v1'
    navigation = snapshot / 'navigation'
    navigation.mkdir(parents=True, exist_ok=True)
    nav_paths = ['AGENTS.md', 'docs/RESEARCH_CURRENT.md', 'docs/project_handoff.md',
                 'docs/cvpr2026_reproduction_prereg_20261118.md']
    for relative in nav_paths:
        destination = navigation / relative.replace('/', '__')
        if not destination.exists():
            shutil.copyfile(ROOT / relative, destination)
        assert sha(destination) == sha(ROOT / relative)
    files = list(Path(__file__).parent.glob('*.py'))
    tracked = subprocess.check_output(['git', '-C', str(UP), 'ls-files'], text=True).splitlines()
    assert subprocess.check_output(['git', '-C', str(UP), 'rev-parse', 'HEAD'], text=True).strip() == '3af20714738cb339f687fd9d110a39b257418104'
    assert not subprocess.check_output(['git', '-C', str(UP), 'status', '--porcelain'], text=True).strip()
    files += [UP / p for p in tracked]
    runtime = UP / '.runtime/python'
    for relative in ['hawk-patch-manifest.json', 'transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py',
                     'transformers/models/qwen2_5_vl/configuration_qwen2_5_vl.py',
                     'transformers/models/qwen2_5_vl/processing_qwen2_5_vl.py',
                     'transformers/models/qwen2_vl/image_processing_qwen2_vl.py',
                     'transformers/generation/utils.py', 'transformers/cache_utils.py',
                     'qwen_vl_utils/vision_process.py']:
        files.append(runtime / relative)
    files += list((RUN / 'data').glob('*.json'))
    files += list((RUN / 'data/source_images').glob('*'))
    files += list(navigation.glob('*'))
    files += [p for p in MODEL.iterdir() if p.is_file()]
    records = []
    for path in sorted(set(p.absolute() for p in files)):
        records.append({'path': str(path), 'size': path.stat().st_size, 'sha256': sha(path)})
        if path.suffix in ('.py', '.sh', '.json', '.md', '.toml', '.txt') and not path.is_relative_to(MODEL):
            destination = snapshot / 'sources' / path.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(path, destination)
            assert sha(destination) == records[-1]['sha256']
    save(RUN / 'freeze_hawk_v1.json', {'schema': 1, 'files': records,
          'weight_hash_policy': 'All local checkpoint files, including every safetensors shard, hashed byte for byte',
          'navigation': 'Copied snapshot only; live navigation is not an inference dependency',
          'environment': {'python': sys.executable, 'torch': torch.__version__,
                          'runtime': str(runtime), 'source_commit': '3af20714738cb339f687fd9d110a39b257418104'}})
    print('frozen', len(records), 'files', flush=True)


if __name__ == '__main__':
    main()
