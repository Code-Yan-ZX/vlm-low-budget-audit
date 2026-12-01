"""Single-owner bounded inference of the frozen official HAWK implementation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

from hawk_engine import Engine

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118'
MODEL = Path('/home/dell/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots/cc594898137f460bfe9f0759e9844b3ce807cfb5')
ARMS = ['full', 'hawk20', 'rres20']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def write(path, record):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def verify_freeze():
    freeze = json.loads((RUN / 'freeze_hawk_v2.json').read_text())
    for row in freeze['files']:
        if row.get('verified_weight_stat'):
            stat = Path(row['path']).stat()
            if stat.st_size != row['size'] or stat.st_mtime_ns != row['mtime_ns']:
                raise ValueError('Previously byte-hashed checkpoint shard changed: ' + row['path'])
            continue
        if sha(row['path']) != row['sha256']:
            raise ValueError('Frozen dependency changed: ' + row['path'])
    return freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gates-only', action='store_true')
    args = parser.parse_args()
    out = RUN / 'hawk_attempt1'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'owner.json').exists():
        raise FileExistsError('Attempt already exists; do not silently rerun generated requests')
    verify_freeze()
    write(out / 'owner.json', {'pid': os.getpid(), 'started_unix': time.time(),
                             'argv': sys.argv, 'mode': 'gates-only' if args.gates_only else 'bounded panel'})
    items = json.loads((RUN / 'data/manifest.json').read_text())['items']
    geometry = json.loads((RUN / 'data/geometry.json').read_text())['items']
    selected = {x['id']: x for x in items}
    geometry = sorted(geometry, key=lambda x: (-x['native_visual_tokens'], x['id']))
    geometry_by_id = {x['id']: x for x in geometry}
    gate_items = [selected[geometry[0]['id']]]
    gate_items.append(next(x for x in items if x['dataset'] != gate_items[0]['dataset']))
    for item in items:
        if sha(item['image_path']) != item['image_sha256']:
            raise ValueError('Image changed')
    count = {'gate': 0, 'warmup': 0, 'timing': 0, 'qa': 0}
    started = None
    status = {'stage': 'loading', 'count': count, 'budget_seconds': 3600}
    write(out / 'status.json', status)
    try:
        engine = Engine(MODEL)
        write(out / 'environment.json', engine.metadata)
        started = time.perf_counter()
        deadline = started + 3600

        def call(item, arm, kind, cap, *, force=False, first=False, enabled=True, repeat=0):
            if time.perf_counter() >= deadline:
                raise TimeoutError('Cumulative post-load budget exhausted')
            limits = {'gate': 16, 'warmup': 3, 'qa': 288, 'timing': 216}
            if count[kind] >= limits[kind]:
                raise RuntimeError('Registered call limit reached')
            begin = time.perf_counter()
            answer = engine.answer(
                item['image_path'], item['prompt'],
                keep_ratio=.2 if arm == 'hawk20' else 1.,
                downsample_ratio=.2 if arm == 'rres20' else None,
                max_new_tokens=cap, force_length=force, deadline=deadline,
                return_first_logits=first, hawk_enabled=enabled,
                seed=20261118,
            )
            logits = answer.pop('first_logits_cpu', None)
            if logits is not None:
                answer['first_logits_finite'] = bool(engine.torch.isfinite(logits).all())
                tensor_path = out / 'gate_logits' / f'{count[kind]:02d}_{arm}_{int(enabled)}.pt'
                tensor_path.parent.mkdir(parents=True, exist_ok=True)
                engine.torch.save(logits, tensor_path)
                answer['first_logits_path'] = str(tensor_path)
            record = {'kind': kind, 'id': item['id'], 'dataset': item['dataset'],
                      'parent': item['parent'], 'arm': arm, 'repeat': repeat,
                      'cap': cap, 'ordinal': count[kind],
                      'outer_wall_seconds': time.perf_counter() - begin,
                      **answer}
            append(out / f'{kind}.jsonl', record)
            count[kind] += 1
            write(out / 'status.json', {'stage': kind, 'count': count,
                 'post_load_seconds': time.perf_counter() - started,
                 'budget_seconds': 3600, 'last_id': item['id'], 'last_arm': arm})
            if time.perf_counter() >= deadline:
                raise TimeoutError('Cumulative deadline exceeded after request audit/persistence')
            if answer['budget_interrupted'] or answer['deadline_exceeded_on_return']:
                raise TimeoutError('Request interrupted/exceeded cumulative deadline')
            reference = geometry_by_id[item['id']]['rres20' if arm == 'rres20' else 'native']
            if (answer['initial_visual_tokens'] != reference['visual_tokens']
                    or answer['image_grid_thw'] != reference['grid']
                    or answer['input_ids_sha256'] != reference['input_ids_sha256']):
                raise ValueError('Actual GPU request differs from frozen CPU geometry/input IDs')
            expected = math.ceil(answer['initial_visual_tokens'] * (.2 if arm == 'hawk20' else 1.))
            if answer['actual_keep_tokens'] != expected:
                raise ValueError('Actual N/K does not match author ceil policy')
            if force and answer['generated_tokens'] != cap:
                raise ValueError('Forced timing length differs from cap')
            if not force and answer['generated_tokens'] > cap:
                raise ValueError('Author generation cap violated')
            cache = answer['runtime']
            if cache['prefill_cache_length'] != answer['kept_prompt_tokens']:
                raise ValueError('Prefill cache does not match compacted prompt')
            if cache['cache_sequence_length'] != answer['kept_prompt_tokens'] + answer['generated_tokens'] - 1:
                raise ValueError('Final cache/generation length mismatch')
            delta = cache['rope_deltas']['values'][0][0]
            for step, decode in enumerate(cache['decode']):
                slot = answer['kept_prompt_tokens'] + step
                if decode['cache_position']['values'] != [slot] or decode['cache_length_before'] != slot:
                    raise ValueError('Decode cache slot is not consecutive after compaction')
                positions = engine.torch.tensor(decode['position_ids']['values'])
                if not bool((positions == slot + delta).all()):
                    raise ValueError('Decode position does not follow corrected native rope delta')
            return record, logits

        # Resource gate includes the largest actual native input in the panel.
        gate_checks = []
        for item in gate_items:
            a, la = call(item, 'full', 'gate', 8, first=True, enabled=False)
            b, lb = call(item, 'full', 'gate', 8, first=True)
            same_logits = bool(engine.torch.equal(la, lb))
            same_output = a['output_token_ids'] == b['output_token_ids']
            same_input = a['input_ids_sha256'] == b['input_ids_sha256']
            check = {'id': item['id'], 'stock_keep1_logits_exact': same_logits,
                     'stock_keep1_output_exact': same_output, 'input_exact': same_input,
                     'max_abs_logit_difference': float((la.float() - lb.float()).abs().max())}
            append(out / 'gate_checks.jsonl', check)
            assert same_logits and same_output and same_input
            assert a['first_logits_finite'] and b['first_logits_finite']
            c, lc = call(item, 'hawk20', 'gate', 8, first=True)
            d, ld = call(item, 'hawk20', 'gate', 8, first=True, repeat=1)
            full_positions = engine.torch.tensor(b['runtime']['prefill']['position_ids']['values'])
            pruned_positions = engine.torch.tensor(c['runtime']['prefill']['position_ids']['values'])
            expected_positions = full_positions.index_select(-1, engine.torch.tensor(c['keep_indices']))
            compact_cache = c['runtime']['prefill']['cache_position']['values']
            full_prefix = b['raw_generated_ids'][:b['original_prompt_tokens']]
            expected_prefix = [full_prefix[i] for i in c['keep_indices']]
            check2 = {'id': item['id'], 'pruning_repeat_logits_exact': bool(engine.torch.equal(lc, ld)),
                      'pruning_repeat_output_exact': c['output_token_ids'] == d['output_token_ids'],
                      'pruning_repeat_selection_exact': c['keep_indices'] == d['keep_indices'],
                      'pruning_finite': c['first_logits_finite'] and d['first_logits_finite'],
                      'original_mrope_positions_preserved': bool(engine.torch.equal(pruned_positions, expected_positions)),
                      'compacted_generated_prefix_exact': c['raw_generated_ids'][:c['kept_prompt_tokens']] == expected_prefix,
                      'compacted_cache_positions': compact_cache == list(range(c['kept_prompt_tokens']))}
            append(out / 'gate_checks.jsonl', check2)
            assert all(v for k, v in check2.items() if k != 'id')
            gate_checks.extend([check, check2])
        for cap in (1, 16):
            for arm in ARMS:
                call(gate_items[0], arm, 'gate', cap, force=True)
        write(out / 'GATES_PASS.json', {'checks': gate_checks, 'calls': count['gate'],
              'largest_native_tokens': geometry[0]['native_visual_tokens'],
              'post_load_seconds': time.perf_counter() - started})
        if args.gates_only:
            status.update(stage='gates_complete', count=count)
        else:
            for arm in ARMS:
                call(items[0], arm, 'warmup', 1, force=True)
            timing_items = []
            for dataset in sorted({x['dataset'] for x in items}):
                timing_items += [x for x in items if x['dataset'] == dataset][:4]
            for repeat in range(3):
                for item in timing_items:
                    offset = int(hashlib.sha256((item['id'] + str(repeat)).encode()).hexdigest(), 16) % 3
                    arms = ARMS[offset:] + ARMS[:offset]
                    for cap in (1, 16):
                        for arm in arms:
                            call(item, arm, 'timing', cap, force=True, repeat=repeat)
            for item in items:
                offset = int(hashlib.sha256(item['id'].encode()).hexdigest(), 16) % 3
                for arm in ARMS[offset:] + ARMS[:offset]:
                    call(item, arm, 'qa', 2048)
            status.update(stage='complete', count=count)
            assert count == {'gate': 14, 'warmup': 3, 'timing': 216, 'qa': 288}
        if time.perf_counter() >= deadline:
            raise TimeoutError('Cumulative deadline exceeded before completion')
        status.update(post_load_seconds=time.perf_counter() - started, finished_unix=time.time())
        write(out / 'status.json', status)
    except BaseException as exc:
        failure = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(),
                   'count': count, 'post_load_seconds': None if started is None else time.perf_counter() - started,
                   'finished_unix': time.time()}
        append(out / 'events.jsonl', failure)
        write(out / 'status.json', dict(failure, stage='failed'))
        raise


if __name__ == '__main__':
    main()
