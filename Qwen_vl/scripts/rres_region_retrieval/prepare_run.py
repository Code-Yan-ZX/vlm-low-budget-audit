"""Freeze the exact bounded comparison, input identities and local runtime."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil

from scripts.rres_crop_probe.common import DEFAULT_RUN as CROP_RUN, PRIOR_RUN, ROOT, UPSTREAM, verify_runtime
from scripts.rres_repair.common import read, save, sha
from .inputs import dimensions, open_views, pair_request, prepare_geometry
from .selector import selector_dependency_files
from .study import ARMS, FIT_BOXES, TIMING_REPEATS, fit_candidates, order


DEFAULT_RUN = ROOT / 'Qwen_vl/outputs/rres_region_retrieval/run_20261120'


def qualify(items):
    from types import SimpleNamespace

    from PIL import Image
    from qwen_vl_utils import process_vision_info
    import torch
    from transformers import AutoConfig, AutoProcessor
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

    from scripts.rres_repair.common import MODEL

    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    engine = SimpleNamespace(processor=processor, Image=Image, process_vision_info=process_vision_info)
    outcomes = {}
    for item in items:
        geometry = item['geometry']
        views = open_views(item, geometry)
        outputs = []
        for mode in ('lr', 'hr'):
            messages = [{'role': 'user', 'content': [
                {'type': 'image', 'image': 'file://' + item['image_path']},
                {'type': 'text', 'text': item['prompt']},
            ]}]
            with pair_request(engine, item, geometry, 4, mode, True, views):
                text = engine.processor.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)
                images, videos = engine.process_vision_info([messages])
                batch = engine.processor(text=text, images=images, videos=videos, padding=True, return_tensors='pt')
                position = Qwen2_5_VLModel.get_rope_index(
                    SimpleNamespace(config=config), input_ids=batch.input_ids, image_grid_thw=batch.image_grid_thw,
                    attention_mask=batch.attention_mask)
            outputs.append((text, batch, position))
        lr, hr = outputs
        assert lr[0] == hr[0]
        assert all(torch.equal(lr[1][k], hr[1][k]) for k in ('input_ids', 'attention_mask', 'image_grid_thw'))
        assert all(torch.equal(a, b) for a, b in zip(lr[2], hr[2]))
        assert [list(dimensions(grid)) for grid in lr[1].image_grid_thw.tolist()] == [
            geometry['context_wh'], geometry['crop_wh']]
        boundary = int(lr[1].image_grid_thw[0].prod())
        assert torch.equal(lr[1].pixel_values[:boundary], hr[1].pixel_values[:boundary])
        outcomes[item['id']] = {'native_tokens': geometry['pair_tokens'], 'same_native_grid_and_positions': True,
                                'same_context_patches': True, 'roi_pixels_changed': not torch.equal(
                                    lr[1].pixel_values[boundary:], hr[1].pixel_values[boundary:])}
    assert not torch.cuda.is_initialized() and any(x['roi_pixels_changed'] for x in outcomes.values())
    return outcomes


def prepare(run):
    run = run.resolve()
    if (run / 'freeze.json').exists() or (run / 'launch.json').exists():
        raise FileExistsError('Existing frozen run')
    items = read(run / 'data/manifest.json')
    wanted = Counter({('TextVQA_TRAIN', 'fit'): 64, ('TextVQA_TRAIN', 'confirm'): 160,
                      ('ChartQA_TEST', 'transfer'): 64, ('RealWorldQA', 'transfer'): 64})
    assert Counter((x['dataset'], x['role']) for x in items) == wanted
    assert len({x['id'] for x in items}) == len({x['parent'] for x in items}) == len(items)
    assert all(set(x) == {'id', 'parent', 'dataset', 'image_path', 'source_wh', 'prompt',
                          'question', 'role'} for x in items)
    import sys
    sys.path.insert(0, str(UPSTREAM / '.runtime/python'))
    from qwen_vl_utils import smart_resize
    for item in items:
        item['geometry'] = prepare_geometry(item, smart_resize)
        assert len(item['geometry']['boxes']) == 9
        assert len(fit_candidates(item, item['geometry'])) == FIT_BOXES
    gate, timing = [], []
    for dataset in sorted({x['dataset'] for x in items}):
        eval_ids = [x['id'] for x in items if x['dataset'] == dataset and x['role'] != 'fit']
        gates = [x['id'] for x in items if x['dataset'] == dataset and x['role'] != 'confirm']
        gate.extend(order(dataset, gates, 'gate')[:1])
        timing.extend(order(dataset, eval_ids, 'timing')[:4])
    expected = {'gate': len(gate) * 4 + 1, 'fit': 64 * (1 + 2 * FIT_BOXES), 'qa': 288 * len(ARMS),
                'timing': len(timing) * len(ARMS) * TIMING_REPEATS, 'warmup': len(ARMS)}
    save(run / 'cpu_gates.json', qualify([item for item in items if item['id'] in gate]))
    save(run / 'panel.json', dict(items=items, gate_ids=gate, timing_ids=timing, expected=expected,
                                  timing_repeats=TIMING_REPEATS, arms=list(ARMS)))
    save(run / 'runtime_config.json', {'queue_seconds': 43200, 'post_load_seconds': 7200, 'hard_seconds': 8400})
    source = ROOT / 'Qwen_vl/scripts/rres_region_retrieval'
    copied = []
    for path in sorted(source.glob('*.py')):
        dest = run / 'snapshot' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        copied.append(dest)
    for name in ('rres_region_retrieval_prereg_20261120.md', 'RESEARCH_CURRENT.md'):
        dest = run / 'snapshot/docs' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / 'docs' / name, dest)
        copied.append(dest)
    verified_runtime = verify_runtime()
    inherited = [CROP_RUN / 'freeze.json', PRIOR_RUN / 'freeze.json']
    inherited += list((CROP_RUN / 'snapshot/Qwen_vl/scripts/rres_crop_probe').glob('*.py'))
    files = sorted(set(copied + inherited + list((run / 'data').glob('*.json'))
                       + [run / 'panel.json', run / 'runtime_config.json', run / 'cpu_gates.json']
                       + [Path(x['image_path']) for x in items] + list(selector_dependency_files())))
    save(run / 'freeze.json', {'files': [{'path': str(path), 'sha256': sha(path)} for path in files],
                              'inherited_verified': str(PRIOR_RUN / 'freeze.json')})
    print({'files': len(files), 'freeze_sha256': sha(run / 'freeze.json'), 'expected': expected,
           'inherited_verification': verified_runtime is None})


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN)
    prepare(parser.parse_args().run)
