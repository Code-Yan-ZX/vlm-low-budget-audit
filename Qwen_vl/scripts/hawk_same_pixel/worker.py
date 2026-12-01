"""Execute and journal the bounded HAWK pixel-source experiment."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from statistics import fmean
import sys
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import MIN_PIXELS, MAX_PIXELS, MODEL, UPSTREAM, read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor
from scripts.rres_resolution_abc.worker import prepare_view

from .protocol import (
    ARMS, CALIBRATION_ARMS, CALIBRATION_SCALES, DIRECT, LATENCY_TOLERANCE,
    NATURAL_CAP, POST_LOAD_SECONDS, TIMED_ARMS, TIMING_CAP, TIMING_REPEATS,
    expected, inspect_manifest, ordered, requested_tokens,
)


def digest_pixels(image):
    return sha256(image.tobytes()).hexdigest()


def cpu_gate(run):
    """Independently reconstruct all three rasters with the previous frozen loader."""
    runtime = (UPSTREAM / '.runtime/python').resolve()
    sys.path.insert(0, str(runtime))
    import torch
    import transformers
    import qwen_vl_utils
    from PIL import Image

    if any(not Path(module.__file__).resolve().is_relative_to(runtime)
           for module in (transformers, qwen_vl_utils)) or torch.cuda.is_initialized():
        raise RuntimeError('CPU gate requires the pinned local processor and no CUDA')
    torch.set_num_threads(4)
    processor = transformers.AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    items, _, gates = inspect_manifest(run)
    cases = {}
    for uid in gates:
        item = items[uid]
        signatures = {}
        for arm in ('A', 'B', 'C'):
            limits = (item['A_pixels'],) * 2 if arm == 'A' else (MIN_PIXELS, MAX_PIXELS)
            message = [{'role': 'user', 'content': [
                {'type': 'image', 'image': 'file://' + item['image_path'],
                 'min_pixels': limits[0], 'max_pixels': limits[1]},
                {'type': 'text', 'text': item['prompt']},
            ]}]
            (images, _), views = prepare_view(qwen_vl_utils.process_vision_info, [message], item,
                                             arm, Image.Resampling.BICUBIC)
            rendered = processor.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
            packet = processor(text=rendered, images=images, padding=True, return_tensors='pt')
            no_resize = processor.image_processor(images=images, do_resize=False, return_tensors='pt')
            expected_grid = item['A_grid' if arm == 'A' else 'C_grid']
            if (packet.image_grid_thw.tolist() != [expected_grid]
                    or not torch.equal(packet.image_grid_thw, no_resize.image_grid_thw)
                    or not torch.equal(packet.pixel_values, no_resize.pixel_values)):
                raise ValueError(f'Processor mutated prepared raster or grid: {uid}/{arm}')
            signatures[arm] = {
                'delivered_rgb_sha256': digest_pixels(views['delivered']),
                'low_rgb_sha256': digest_pixels(views['low']) if views['low'] is not None else None,
                'grid': packet.image_grid_thw.tolist(),
                'input_ids_sha256': sha256(packet.input_ids.numpy().tobytes()).hexdigest(),
            }
        a, b, c = (signatures[arm] for arm in ('A', 'B', 'C'))
        if a['delivered_rgb_sha256'] != b['low_rgb_sha256'] or any(b[key] != c[key] for key in ('grid', 'input_ids_sha256')):
            raise ValueError(f'CPU paired-input contract failed: {uid}')
        cases[uid] = signatures
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU gate initialized CUDA')
    save(run / 'cpu_gates.json', {'passed': True, 'cuda_initialized': False, 'cases': cases,
                                 'processor_origin': transformers.__file__})
    print(f'CPU gate: {len(cases)} independent A/B/C geometry and input checks', flush=True)


def balanced(values, arms, label, repeat):
    rows = list(enumerate(ordered(values, label)))
    # Rotate condition order across parents. The second
    # block reverses both parent and arm order to balance drift within pairs.
    if repeat:
        rows.reverse()
    for index, uid in rows:
        offset = index % len(arms)
        arm_order = arms[offset:] + arms[:offset]
        yield uid, arm_order[::-1] if repeat else arm_order


class Study:
    def __init__(self, run, engine, gpu, monitor, journal, started):
        self.run, self.engine, self.gpu, self.monitor = run, engine, gpu, monitor
        self.journal = journal
        self.items, self.timing_ids, self.gate_ids = inspect_manifest(run)
        self.references = read(run / 'data/references.json')
        self.deadline = started + POST_LOAD_SECONDS
        self.started = started
        self.latency_confirmed = False

    def stage(self, name, **fields):
        status(self.run, name, count=self.journal.counts(),
               expected=expected(latency_confirmed=self.latency_confirmed),
               post_load_seconds=time.perf_counter() - self.started, **fields)

    def request(self, uid, kind, arm, *, repeat=0, cap=NATURAL_CAP, forced=False, scale=None):
        item = self.items[uid]
        key = Journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            raise ValueError(f'Duplicate request: {key}')
        engine_arm = 'scaled' if scale is not None else arm
        tokens = requested_tokens(item, scale) if scale is not None else None
        for _ in range(3 if forced else 1):
            before = self.monitor.sample()
            if GPU.external(before):
                wait_clear(self.gpu, owner=os.getpid(),
                           deadline=time.time() + self.deadline - time.perf_counter(),
                           allow_ollama_unload=False)
                before = self.monitor.sample()
            if time.perf_counter() >= self.deadline:
                raise TimeoutError('Post-load budget expired')
            attempt = self.journal.begin(key)
            try:
                payload = self.engine.answer(item, engine_arm, cap=cap, forced=forced, gate=kind == 'gate',
                                             deadline=self.deadline, requested_tokens=tokens)
                after = self.monitor.sample()
                logits = payload.pop('first_logits_cpu', None)
                if logits is not None:
                    payload['first_logits_sha256'] = sha256(logits.contiguous().view(self.engine.torch.uint8).numpy().tobytes()).hexdigest()
                    payload['first_logits_finite'] = bool(self.engine.torch.isfinite(logits).all())
                payload.update(id=uid, dataset=item['dataset'], parent=item['parent'], group=item['group'],
                               resource=self.monitor.competition(before['unix'], after['unix']))
            except BaseException as error:
                self.journal.finish(attempt, key, item, {'error': repr(error), 'traceback': traceback.format_exc()},
                                    'request_exception', False)
                raise
            self.journal.finish(attempt, key, item, payload, 'returned_unvalidated', False)
            if not self.valid_request(payload, item, engine_arm, cap, forced):
                self.journal.mark_unqualified(attempt, 'native_invalid')
                raise RuntimeError(f'Invalid returned request: {key}')
            if arm == 'hawk_up' and item['group'] == 'historical':
                prior = self.references[uid].get('dense_up') or {}
                rgb_sha = prior.get('resized_input_rgb_sha256')
                if rgb_sha is not None and rgb_sha != payload['same_pixel_view']['delivered_rgb_sha256']:
                    self.journal.mark_unqualified(attempt, 'historical_replay_rgb_mismatch')
                    raise ValueError(f'Historical A-to-B raster differs from recorded dense replay: {uid}')
            if forced and payload['resource']['resource_competed']:
                self.journal.mark_unqualified(attempt, 'external_resource')
                continue
            self.journal.qualify(attempt, key, item)
            return payload
        raise RuntimeError(f'Three fixed-length attempts encountered other compute: {key}')

    @staticmethod
    def valid_request(payload, item, arm, cap, forced):
        if payload['status'] != 'complete' or payload['deadline_exceeded_on_return']:
            return False
        view = payload['same_pixel_view']
        grid = view['expected_grid']
        fixed_grid = item['A_grid'] if arm == DIRECT else item['C_grid']
        pruned = payload['pruning']
        return (
            bool(payload['runtime_integrity']) and all(payload['runtime_integrity'].values())
            and 0 < payload['generated_tokens'] <= cap and (not forced or payload['generated_tokens'] == cap)
            and payload['image_grid_thw'] == [grid] and (arm == 'scaled' or grid == fixed_grid)
            and payload['actual_keep_tokens'] == view['expected_keep_tokens']
            and view['vision_calls'] == 1 and view['delivered_size'] == [grid[2] * 14, grid[1] * 14]
            and payload['source_image_size'] == item['source_wh'] and payload['prompt'] == item['prompt']
            and payload['elapsed_ms'] > 0 and payload['first_token_seconds'] > 0
            and (not arm.startswith('uniform_') or (pruned['score_normalization'] == 'spatial_uniform' and pruned['query_tokens'] == 0))
            and (not arm.startswith('hawk_') or (pruned['applied'] and pruned['query_tokens'] > 0))
        )

    @staticmethod
    def paired(results):
        high = [results[arm] for arm in ARMS]
        anchor = high[0]
        view = {arm: result['same_pixel_view'] for arm, result in results.items()}
        checks = {
            'matched_grid_input_and_K': all(all(result[key] == anchor[key] for key in (
                'image_grid_thw', 'input_ids_sha256', 'actual_keep_tokens', 'initial_visual_tokens', 'kept_prompt_tokens',
            )) for result in high),
            'identical_uniform_mask': results['uniform_hd']['keep_indices_sha256'] == results['uniform_up']['keep_indices_sha256'],
            'identical_rasters_within_source': all(view[f'hawk_{label}']['delivered_rgb_sha256'] ==
                                                   view[f'uniform_{label}']['delivered_rgb_sha256']
                                                   for label in ('hd', 'up')),
            'same_pixels_as_106': view['hawk_up']['low_rgb_sha256'] == view['uniform_up']['low_rgb_sha256'],
        }
        if DIRECT in view:
            checks['same_pixels_as_106'] &= view['hawk_up']['low_rgb_sha256'] == view[DIRECT]['delivered_rgb_sha256']
        return checks

    def gate_structure(self, dense, result):
        torch = self.engine.torch
        keep = result['keep_indices']
        prefill = result['runtime']['prefill']
        original_positions = torch.tensor(dense['runtime']['prefill']['position_ids']['values'])
        kept_positions = torch.tensor(prefill['position_ids']['values'])
        prefix = dense['raw_generated_ids'][:dense['original_prompt_tokens']]
        expected_positions = original_positions.index_select(-1, torch.tensor(keep))
        vision_id = self.engine.model.config.image_token_id
        expected_text = [index for index, token in enumerate(prefix) if token != vision_id]
        cache_slots = list(range(result['kept_prompt_tokens']))
        delta = result['runtime']['rope_deltas']['values'][0][0]
        decoding = True
        for step, decode in enumerate(result['runtime']['decode']):
            slot = len(cache_slots) + step
            decoding &= (decode['cache_position']['values'] == [slot] and decode['cache_length_before'] == slot
                         and bool((torch.tensor(decode['position_ids']['values']) == slot + delta).all()))
        return (keep == sorted(set(keep)) and set(expected_text).issubset(keep)
                and bool(torch.equal(kept_positions, expected_positions))
                and result['raw_generated_ids'][:len(keep)] == [prefix[index] for index in keep]
                and prefill['cache_position']['values'] == cache_slots and decoding)

    def gpu_gates(self):
        cpu = read(self.run / 'cpu_gates.json')
        if not cpu['passed'] or set(cpu['cases']) != set(self.gate_ids):
            raise ValueError('CPU gate roster differs from the GPU contract')
        cases = []
        for uid in self.gate_ids:
            results = {arm: self.request(uid, 'gate', arm) for arm in (*ARMS, DIRECT)}
            dense = self.request(uid, 'gate', 'dense_hd', cap=1)
            checks = self.paired(results)
            checks['mrope_positions_prefix_and_cache'] = all(self.gate_structure(dense, results[arm]) for arm in ARMS)
            checks['first_logits_finite'] = all(result['first_logits_finite'] for result in (*results.values(), dense))
            checks['encoder_input_identical_within_same_source'] = all(
                results[f'hawk_{source}']['same_pixel_view']['visual_input_sha256']
                == results[f'uniform_{source}']['same_pixel_view']['visual_input_sha256']
                for source in ('hd', 'up')
            ) and dense['same_pixel_view']['visual_input_sha256'] == results['hawk_hd']['same_pixel_view']['visual_input_sha256']
            for arm, result in results.items():
                expected_cpu = cpu['cases'][uid]['A' if arm == DIRECT else 'B' if arm.endswith('_up') else 'C']
                checks[f'{arm}_matches_cpu_input'] = (
                    result['same_pixel_view']['delivered_rgb_sha256'] == expected_cpu['delivered_rgb_sha256']
                    and result['input_ids_sha256'] == expected_cpu['input_ids_sha256']
                )
            if self.items[uid]['group'] == 'historical':
                for arm in ('hawk_hd', DIRECT):
                    ref = self.references[uid][arm]
                    fields = ('output_token_ids', 'input_ids_sha256', 'keep_indices_sha256')
                    checks[f'{arm}_historical_identity'] = all(
                        results[arm][key] == ref[key] for key in fields if ref.get(key) is not None
                    ) and ref.get('output_token_ids') is not None
            cases.append({'id': uid, 'checks': checks})
            passed = all(checks.values())
            save(self.run / 'gpu_gates.json', {'passed': passed and len(cases) == len(self.gate_ids), 'cases': cases})
            if not passed:
                raise ValueError(f'GPU prerequisite failed: {uid}/{checks}')

    def natural(self, group, arms, scale=None):
        block = [uid for uid, item in self.items.items() if item['group'] == group]
        for count, (uid, order) in enumerate(balanced(block, arms, f'qa/{group}', 0), 1):
            results = {arm: self.request(uid, 'qa', arm, scale=scale if arm == 'scaled' else None) for arm in order}
            if len(arms) >= len(ARMS) and not all(self.paired(results).values()):
                raise ValueError(f'QA paired interfaces drifted: {uid}')
            if count % 8 == 0 or count == len(block):
                self.stage(f'qa_{group}', processed_questions=count, total_questions=len(block))

    def measure(self, group, uids, arms, scales):
        rows = {arm: [] for arm in arms}
        for repeat in range(TIMING_REPEATS):
            for uid, arm_order in balanced(uids, arms, group, repeat):
                results = {}
                for arm in arm_order:
                    result = self.request(uid, group, arm, repeat=repeat, cap=TIMING_CAP, forced=True,
                                          scale=scales.get(arm))
                    results[arm] = result
                    rows[arm].append(result['elapsed_ms'])
                if set(ARMS).issubset(results) and not all(self.paired(results).values()):
                    raise ValueError(f'Timing paired interfaces drifted: {uid}')
                self.stage(group, repeat=repeat)
        return {arm: fmean(values) for arm, values in rows.items()}

    def run_stages(self):
        self.stage('gpu_gates')
        self.gpu_gates()
        self.stage('qa_historical')
        self.natural('historical', ('hawk_up',))
        self.stage('warmup')
        for arm in TIMED_ARMS:
            self.request(self.gate_ids[-1], 'warmup', arm, cap=TIMING_CAP, forced=True,
                         scale=90 if arm == 'scaled' else None)
        calibration_ids = [uid for uid, item in self.items.items() if item['group'] == 'calibration']
        self.stage('calibration')
        calibration = self.measure('calibration', calibration_ids, CALIBRATION_ARMS, CALIBRATION_SCALES)
        candidate = min(CALIBRATION_SCALES, key=lambda arm: (abs(calibration[arm] / calibration['hawk_hd'] - 1), arm))
        scale = CALIBRATION_SCALES[candidate]
        choice = {'candidate_calibration': candidate, 'multiplier': scale / 100, 'scale_percent': scale,
                  'calibration_ms': calibration, 'heldout_ratio': None, 'confirmed': False,
                  'match_absolute_ratio_tolerance': LATENCY_TOLERANCE}
        save(self.run / 'data/latency_choice.json', choice)
        self.stage('timing')
        timing = self.measure('timing', self.timing_ids, TIMED_ARMS, {'scaled': scale})
        ratio = timing['scaled'] / timing['hawk_hd']
        self.latency_confirmed = abs(ratio - 1) <= LATENCY_TOLERANCE
        choice.update(heldout_ms=timing, heldout_ratio=ratio, confirmed=self.latency_confirmed)
        save(self.run / 'data/latency_choice.json', choice)
        qa_arms = TIMED_ARMS if self.latency_confirmed else (*ARMS, DIRECT)
        self.stage('qa_fresh', latency_confirmed=self.latency_confirmed)
        self.natural('fresh', qa_arms, scale)
        self.stage('qa_edit')
        self.natural('edit', ARMS)
        if self.journal.counts() != expected(latency_confirmed=self.latency_confirmed):
            raise ValueError(f'Incomplete output roster: {self.journal.counts()}')
        self.stage('complete', latency_confirmed=self.latency_confirmed, exit_code=0)


def execute(run):
    from .engine import SamePixelEngine

    journal = monitor = None
    try:
        freeze = verify_freeze(run)
        journal = Journal(run / 'requests.sqlite')
        if journal.attempt_count():
            raise ValueError('Use a fresh attempt directory to preserve earlier outputs')
        journal.put('freeze_sha256', freeze, immutable=True)
        gpu = GPU()
        monitor = Monitor(gpu, run / 'resource.jsonl', os.getpid())
        monitor.thread.start()
        status(run, 'model_loading', freeze_sha256=freeze, expected=expected())
        engine = SamePixelEngine(model_path=MODEL, upstream_path=UPSTREAM)
        started = time.perf_counter()
        save(run / 'runtime.json', engine.metadata)
        Study(run, engine, gpu, monitor, journal, started).run_stages()
    except BaseException as error:
        status(run, 'failed', error=repr(error), traceback=traceback.format_exc(),
               count=journal.counts() if journal is not None else {}, exit_code=1)
        raise
    finally:
        if monitor is not None:
            monitor.close()
        if journal is not None:
            journal.close()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--cpu-gate', action='store_true')
    args = parser.parse_args()
    (cpu_gate if args.cpu_gate else execute)(args.run.resolve())
