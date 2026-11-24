"""Prepare pinned checkpoints and run a shared panel with the two native LLaVA loaders."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, median
from subprocess import check_output
import sys
import time

from scripts.rres_repair.common import ROOT, append, read, save, sha


BREADTH = ROOT / 'Qwen_vl/outputs/rres_breadth_20261124'
REFERENCES = BREADTH / 'reference_sources'
PANEL = BREADTH / 'run_20261124/panel.json'
TARGETS = PANEL.with_name('targets_private.json')
MODELS = ROOT.parent / 'model/official_reproduction'
CLIP = Path('/home/dell/.cache/huggingface/hub/models--openai--clip-vit-large-patch14-336/snapshots')
CLIP = CLIP / 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1'
GROUP_COUNTS = {'text_val': 8, 'chart_color': 4, 'chart_general': 4, 'real': 8}
METADATA = ('config.json', 'generation_config.json', 'special_tokens_map.json', 'tokenizer.model', 'tokenizer_config.json')

SPECS = {
    'divt': {
        'repository': 'hyunlee86/llava-v1.5-7b-divt-0.65',
        'revision': 'f59c75e9a5709c880ede2540c07b36772e4dcedd',
        'name': 'llava-v1.5-7b-divt-0.65-f59c75e9',
        'source': 'DiVT',
        'source_revision': '5ebbb162d5808d8ad3efc2514cc990487ac9296a',
        'files': METADATA + ('model.safetensors.index.json',
                             *(f'model-{index:05d}-of-00003.safetensors' for index in range(1, 4))),
    },
    'dense': {
        'repository': 'liuhaotian/llava-v1.5-7b',
        'revision': '4481d270cc22fd5c4d1bb5df129622006ccd9234',
        'name': 'llava-v1.5-7b-dense-4481d270',
        'source': 'LLaVA_official',
        'source_revision': '24fa1d065bbeac8a145a796ab7218c6945a2536e',
        'files': METADATA + ('pytorch_model.bin.index.json',
                             'pytorch_model-00001-of-00002.bin', 'pytorch_model-00002-of-00002.bin'),
    },
}


def prepare_checkpoint(arm, output):
    os.environ.setdefault('HF_XET_CACHE', str(MODELS / 'hf_xet_cache'))
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '90')
    from huggingface_hub import HfApi, snapshot_download

    spec = SPECS[arm]
    target = MODELS / spec['name']
    api = HfApi()
    info = api.model_info(spec['repository'], revision=spec['revision'], files_metadata=True, token=False)
    if info.sha != spec['revision'] or info.private or info.gated:
        raise ValueError(f'Unexpected metadata for the public {arm} release')
    files = {entry.rfilename: entry for entry in info.siblings}
    expected = {name: files[name] for name in spec['files']}
    print(f'{arm} pinned files: {sum(entry.size for entry in expected.values())} bytes', flush=True)
    snapshot_download(spec['repository'], revision=spec['revision'], local_dir=target,
                      allow_patterns=list(expected), max_workers=2, token=False)
    manifest = {}
    for name, entry in expected.items():
        path = target / name
        if path.stat().st_size != entry.size:
            raise ValueError(f'Checkpoint file length changed: {path}')
        digest = sha(path)
        if entry.lfs is not None and digest != entry.lfs.sha256:
            raise ValueError(f'Checkpoint file digest changed: {path}')
        manifest[name] = {'size': entry.size, 'sha256': digest, 'verified_hub_lfs': entry.lfs is not None}
    save(output / f'{arm}_checkpoint.json', {'repository': info.id, 'revision': info.sha,
                                            'path': str(target), 'files': manifest})


def download(output, wait_status):
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if wait_status:
        while True:
            phase = read(wait_status)['stage']
            if phase in {'qa', 'analysis', 'inference_complete', 'complete', 'failed'}:
                break
            if time.monotonic() - started > 1800:
                raise TimeoutError('First breadth run did not leave timing before the download deadline')
            time.sleep(5)
        print(f'Downloading after breadth stage {phase}', flush=True)
    for arm in SPECS:
        prepare_checkpoint(arm, output)


def verify_source(arm):
    spec = SPECS[arm]
    root = REFERENCES / spec['source']
    rev = check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    changes = check_output(['git', '-C', str(root), 'status', '--porcelain'], text=True).strip()
    if rev != spec['source_revision'] or changes:
        raise ValueError(f'Source does not match the pinned clean {arm} release: {root}')
    return root


def prepare_panel(output):
    panel = read(PANEL)
    items = {row['id']: row for row in panel['items']}
    groups = {group: panel['groups'][group][:count] for group, count in GROUP_COUNTS.items()}
    if {group: len(uids) for group, uids in groups.items()} != GROUP_COUNTS:
        raise ValueError('The registered 24-question LLaVA panel cannot be materialized')
    selected = [items[uid] for uids in groups.values() for uid in uids]
    if len({item['parent'] for item in selected}) != len(selected):
        raise ValueError('Duplicate parent in common panel')
    for item in selected:
        if sha(Path(item['image_path'])) != item['image_sha256'] or any(
                key in item for key in ('answer', 'answers', 'training_answer')):
            raise ValueError(f'Unexpected input or private fields for {item["id"]}')
    timing_ids = [uid for group in ('text_val', 'real') for uid in groups[group][:2]]
    timing_ids.extend(groups['chart_color'][:1] + groups['chart_general'][:1])
    plan = {
        'panel_sha256': sha(PANEL), 'targets_sha256': sha(TARGETS),
        'items': selected, 'groups': groups, 'timing_ids': timing_ids,
        'source': 'First fixed parents from the outcome-blind breadth panel, no OCR text supplied',
        'conversation': 'vicuna_v1', 'qa_max_tokens': 128, 'timing_output_tokens': 16,
        'timing_repeats': 3, 'threshold': 0.65,
    }
    path = output / 'plan.json'
    if path.exists():
        if read(path) != plan:
            raise ValueError('The saved reference plan differs from the registered one')
    else:
        output.mkdir(parents=True, exist_ok=True)
        save(path, plan)
    return plan


def verified_checkpoint(arm, output):
    spec = SPECS[arm]
    manifest = read(output / f'{arm}_checkpoint.json')
    path = MODELS / spec['name']
    if (manifest['revision'] != spec['revision'] or manifest['repository'] != spec['repository']
            or manifest['path'] != str(path) or set(manifest['files']) != set(spec['files'])):
        raise ValueError(f'Invalid completion manifest for {arm}')
    for name, entry in manifest['files'].items():
        if (path / name).stat().st_size != entry['size']:
            raise ValueError(f'Local checkpoint file length changed: {name}')
    return path


class NativeReference:
    def __init__(self, arm, checkpoint, source):
        os.environ['HF_HUB_OFFLINE'] = '1'
        sys.path.insert(0, str(source))
        import torch
        import transformers
        from llava import constants
        from llava.conversation import conv_templates
        from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
        from llava.model import builder
        from llava.utils import disable_torch_init
        from PIL import Image

        if transformers.__version__ != '4.37.2' or not Path(builder.__file__).resolve().is_relative_to(source):
            raise RuntimeError('Expected the pinned source and Transformers 4.37.2')
        if ((CLIP.parent.parent / 'refs/main').read_text().strip() != CLIP.name
                or (CLIP / 'pytorch_model.bin').stat().st_size != 1_711_974_081):
            raise RuntimeError('The native cached CLIP checkpoint changed')
        self.arm, self.torch, self.image = arm, torch, Image
        self.constants = constants
        self.conversation = conv_templates['vicuna_v1']
        self.process_images = process_images
        self.tokenizer_image_token = tokenizer_image_token
        self.stopping_criteria = transformers.StoppingCriteriaList
        self.stopper = transformers.StoppingCriteria
        self.device = torch.device('cuda:0')
        disable_torch_init()
        started = time.perf_counter()
        self.tokenizer, self.model, self.processor, _ = builder.load_pretrained_model(
            str(checkpoint), None, get_model_name_from_path(str(checkpoint)),
        )
        self.model.eval().requires_grad_(False)
        self.sync()
        self.load_seconds = time.perf_counter() - started
        if (any(param.device != self.device for param in self.model.parameters())
                or self.model.get_input_embeddings().weight.dtype != torch.float16):
            raise RuntimeError('Expected native FP16 LLaVA on the single A40 without CPU offload')
        expected_type = 'clusterer' if arm == 'divt' else 'mlp2x_gelu'
        if (self.model.config.mm_projector_type != expected_type
                or self.model.get_vision_tower().num_patches != 576):
            raise RuntimeError('Unexpected native LLaVA projector or CLIP grid')

    def sync(self):
        self.torch.cuda.synchronize(self.device)

    def request(self, item, cap, *, forced, deadline):
        torch, model = self.torch, self.model
        projector = model.get_model().mm_projector
        first = []
        visual = []

        def record_projector(_module, _args, output):
            visual.append(output[1] if self.arm == 'divt' else output.shape[-2])

        class RecordFirstToken(self.stopper):
            def __call__(criterion, input_ids, scores, **kwargs):
                if not first:
                    self.sync()
                    first.append(time.perf_counter())
                return time.perf_counter() >= deadline

        if time.perf_counter() >= deadline:
            raise TimeoutError('The bounded reference budget ended before the next request')
        self.sync()
        torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        image_token = self.constants.DEFAULT_IMAGE_TOKEN
        if model.config.mm_use_im_start_end:
            image_token = self.constants.DEFAULT_IM_START_TOKEN + image_token + self.constants.DEFAULT_IM_END_TOKEN
        conversation = self.conversation.copy()
        conversation.append_message(conversation.roles[0], image_token + '\n' + item['prompt'])
        conversation.append_message(conversation.roles[1], None)
        rendered = conversation.get_prompt()
        with self.image.open(item['image_path']) as source:
            rgb = source.convert('RGB')
        images = self.process_images([rgb], self.processor, model.config).to(self.device, dtype=torch.float16)
        input_ids = self.tokenizer_image_token(rendered, self.tokenizer, self.constants.IMAGE_TOKEN_INDEX,
                                               return_tensors='pt').unsqueeze(0).to(self.device)
        options = {'do_sample': False, 'num_beams': 1, 'max_new_tokens': cap, 'use_cache': True,
                   'stopping_criteria': self.stopping_criteria([RecordFirstToken()])}
        if self.arm == 'divt':
            options['threshold'] = .65
        if forced:
            # Transformers 4.37 greedy search falls back to the model's EOS
            # when given None, but its minimum-length processor does not.
            options['min_new_tokens'] = cap
        hook = projector.register_forward_hook(record_projector)
        try:
            with torch.inference_mode():
                output = model.generate(input_ids, images=images, image_sizes=[rgb.size], **options)
        finally:
            hook.remove()
        text = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
        self.sync()
        elapsed = time.perf_counter() - started
        output_ids = output[0].tolist()
        # Pinned generate(inputs_embeds=...) creates one BOS as its initial input ID.
        ids = output_ids[1:]
        visual_tokens = int(visual[0]) if len(visual) == 1 else None
        return {
            'text': text, 'output_token_ids': ids, 'generated_tokens': len(ids),
            'bos_prefix': output_ids[0] == self.model.generation_config.bos_token_id,
            'rendered_prompt': rendered, 'visual_tokens': visual_tokens,
            'elapsed_ms': 1000 * elapsed, 'first_token_ms': 1000 * (first[0] - started) if first else None,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(self.device),
            'deadline_exceeded': time.perf_counter() >= deadline,
            'truncated': not forced and len(ids) >= cap and ids[-1] != self.tokenizer.eos_token_id,
        }


def run_reference(arm, output, budget):
    from scripts.hawk_full.resources import GPU, wait_clear

    source = verify_source(arm)
    checkpoint = verified_checkpoint(arm, output)
    plan = prepare_panel(output)
    with (output / 'reference_owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / f'{arm}_requests.jsonl'
        if path.exists():
            raise FileExistsError(f'Preserve the earlier attempt at {path}')
        gpu = GPU()
        wait_clear(gpu, owner=-1, deadline=time.time() + 300, minimum_free_bytes=38 * 2**30,
                   allow_ollama_unload=False)
        model = NativeReference(arm, checkpoint, source)
        deadline = time.perf_counter() + budget
        items = {item['id']: item for item in plan['items']}
        warm = plan['timing_ids'][0]
        tasks = [('warmup', warm, 0)]
        tasks += [('timing', uid, repeat) for repeat in range(plan['timing_repeats']) for uid in plan['timing_ids']]
        tasks += [('qa', uid, 0) for uid in items]
        for kind, uid, repeat in tasks:
            forced = kind != 'qa'
            before = gpu.snapshot()
            record = model.request(items[uid], 16 if forced else 128, forced=forced, deadline=deadline)
            after = gpu.snapshot()
            record.update(id=uid, arm=arm, kind=kind, repeat=repeat,
                          external_compute=GPU.external(before) + GPU.external(after))
            append(path, record)
            k = record['visual_tokens']
            expect_k = k == 576 if arm == 'dense' else k is not None and 1 <= k <= 576
            if (not expect_k or not record['bos_prefix'] or record['deadline_exceeded']
                    or (forced and record['generated_tokens'] != 16) or record['first_token_ms'] is None):
                raise RuntimeError(f'Native reference interface or timing contract failed for {kind}/{uid}')
        save(output / f'{arm}_completion.json', {'arm': arm, 'records': len(tasks),
             'model_load_seconds': model.load_seconds, 'source_revision': SPECS[arm]['source_revision'],
             'plan_sha256': sha(output / 'plan.json'), 'checkpoint_manifest_sha256': sha(output / f'{arm}_checkpoint.json'),
             'request_sha256': sha(path), 'runner_sha256': sha(Path(__file__)), 'clip_revision': CLIP.name})


def summarize(output):
    from scripts.hawk_full.analyze_full import score_prediction

    plan = read(output / 'plan.json')
    if sha(TARGETS) != plan['targets_sha256']:
        raise ValueError('The frozen answer source changed')
    targets = read(TARGETS)
    items = {item['id']: item for item in plan['items']}
    results = {'scope': 'Question-only shared 24-question panel, native FP16 LLaVA models, separately timed arms',
               'arms': {}}
    reuse_report = output / 'cross_run_reuse.json'
    if reuse_report.exists():
        results['cross_run_reuse'] = read(reuse_report)
    for arm in SPECS:
        completed = read(output / f'{arm}_completion.json')
        path = output / f'{arm}_requests.jsonl'
        if sha(path) != completed['request_sha256']:
            raise ValueError(f'Reference raw output changed for {arm}')
        with path.open(encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
        scores, timings = defaultdict(list), defaultdict(list)
        for row in rows:
            uid = row['id']
            if row['kind'] == 'qa':
                item = items[uid]
                score = score_prediction(item['dataset'], row['text'], targets[uid])['raw_score']
                scores[item['dataset']].append(score)
            elif row['kind'] == 'timing' and not row['external_compute']:
                timings[uid].append(row)
        if sum(map(len, scores.values())) != len(items):
            raise ValueError(f'Incomplete natural QA for {arm}')
        qa = [row for row in rows if row['kind'] == 'qa']
        complete_timing = [group for group in timings.values() if len(group) == plan['timing_repeats']]
        results['arms'][arm] = {
            'quality': {k: {'n': len(v), 'score_percent': 100 * mean(v)} for k, v in scores.items()},
            'mean_visual_tokens': mean(row['visual_tokens'] for row in qa),
            'timing_groups_with_all_repeats': len(complete_timing),
            'timing_groups_expected': len(plan['timing_ids']),
            'fixed16_ms_parent_median': median([median(row['elapsed_ms'] for row in group)
                                               for group in complete_timing]) if complete_timing else None,
            'first_token_ms_parent_median': median([median(row['first_token_ms'] for row in group)
                                                   for group in complete_timing]) if complete_timing else None,
            'natural_truncated': sum(row['truncated'] for row in qa),
            'natural_empty': sum(not row['text'] for row in qa),
        }
    save(output / 'summary.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--wait-status', type=Path)
    parser.add_argument('--action', choices=('download', 'panel', 'run', 'summary'), default='download')
    parser.add_argument('--arm', choices=SPECS)
    parser.add_argument('--budget', type=int, default=900)
    args = parser.parse_args()
    if args.action == 'download':
        download(args.out, args.wait_status)
    elif args.action == 'panel':
        for arm in SPECS:
            verify_source(arm)
        print(prepare_panel(args.out)['groups'])
    elif args.action == 'run':
        if args.arm is None or args.budget <= 0:
            parser.error('--action run requires an arm and a positive post-load budget')
        run_reference(args.arm, args.out, args.budget)
    else:
        print(summarize(args.out))


if __name__ == '__main__':
    main()
