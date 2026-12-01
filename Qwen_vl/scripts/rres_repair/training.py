"""Fixed, answer-supervised TRAIN-only calibration and four matched jobs."""
from __future__ import annotations

import os
from pathlib import Path
import random
import time

from .common import SEED, TRAINED, append, read, save, sha, status
from .runtime import seed_everything


def tensor_save(torch, path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def answer_for(targets, item):
    answer = targets[item['id']]['training_answer']
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError('Missing original TRAIN answer')
    return answer


def choose_units(runtime, run, splits, targets, check):
    path = run / 'training/head_selection.json'
    if path.exists():
        return read(path)
    from .qk_adapter import HeadSaliencyCollector, matched_random_units, select_top_units
    torch = runtime.torch
    runtime.clear_adapter()
    runtime.training_mode(True)
    aggregates = {'low': {}, 'high': {}}
    rows = []
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for ordinal, item in enumerate(splits['calibration']):
                check()
                record = {'id': item['id']}
                for label, high in [('low', False), ('high', True)]:
                    prepared = runtime.prepare(item, answer_for(targets, item), high=high)
                    mask = prepared['inputs'].input_ids.eq(runtime.model.config.image_token_id)
                    with HeadSaliencyCollector(runtime.model, token_mask=mask) as collector:
                        loss = runtime.loss(prepared)
                        loss.backward()
                        scores = collector.group_scores()
                    total = sum(scores.values())
                    if not total > 0:
                        raise AssertionError('Calibration produced no saliency')
                    normalized = {unit: value / total for unit, value in scores.items()}
                    for unit, value in normalized.items():
                        aggregates[label][unit] = aggregates[label].get(unit, 0.) + value
                    record[label] = {'loss': float(loss.detach()), 'total_saliency': total,
                                     'units': [[*unit, value] for unit, value in normalized.items()]}
                    runtime.model.zero_grad(set_to_none=True)
                    del prepared, loss, collector
                rows.append(record)
                append(run / 'training/calibration.jsonl', record)
                status(run, 'calibration', completed=ordinal + 1, expected=len(splits['calibration']))
    finally:
        runtime.training_mode(False)
    scores = {unit: (aggregates['low'][unit] - aggregates['high'][unit]) / len(rows)
              for unit in aggregates['low']}
    selected = select_top_units(scores, 8)
    random_units = matched_random_units(runtime.model, selected, SEED)
    result = {'schema': 1, 'targeted': [list(u) for u in selected],
              'random': [list(u) for u in random_units], 'seed': SEED,
              'calibration_ids': [item['id'] for item in splits['calibration']],
              'calibration_reuses_fit': True,
              'scores': [[*unit, value] for unit, value in sorted(scores.items())],
              'criterion': 'mean normalized absolute activation-times-gradient saliency, low minus high',
              'scope': 'offline answer-supervised TRAIN saliency; not causal head ablation or a paper replication'}
    save(path, result)
    return result


def validation(runtime, items, targets, check):
    torch = runtime.torch
    runtime.model.eval()
    merged_here = runtime.bank is not None and not runtime.bank.merged
    if merged_here:
        runtime.bank.merge()
    rows = []
    try:
        with torch.no_grad():
            for item in items:
                check()
                prepared = runtime.prepare(item, answer_for(targets, item))
                with runtime.context(item, prepared):
                    value = runtime.loss(prepared)
                rows.append({'id': item['id'], 'loss': float(value),
                             'answer_tokens': int(prepared['targets'].numel())})
                del value, prepared
    finally:
        if merged_here:
            runtime.bank.unmerge()
        runtime.model.train()
    return sum(row['loss'] for row in rows) / len(rows), rows


def train_one(runtime, run, arm, splits, targets, selection, check):
    torch = runtime.torch
    directory = run / 'training' / arm
    summary_path = directory / 'summary.json'
    if summary_path.exists():
        result = read(summary_path)
        if sha(result['checkpoint']) != result['checkpoint_sha256']:
            raise ValueError('Completed training checkpoint changed')
        return result
    seed_everything(torch)
    units = selection['targeted' if arm == 'qk_targeted' else 'random'] if arm.startswith('qk_') else None
    base_versions = [(p, p._version) for p in runtime.model.parameters()]
    parameters = runtime.install_arm(arm, units=units)
    mergeable_weights = {id(wrapper.base.weight) for wrapper in runtime.bank.wrappers.values()} if runtime.bank is not None else set()
    merge_backup = {key: wrapper.base.weight.detach().clone()
                    for key, wrapper in runtime.bank.wrappers.items()} if runtime.bank is not None else {}
    if not parameters or any(not p.requires_grad for p in parameters):
        raise AssertionError('No trainable experiment adapter')
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0.)
    protocol = read(run / 'data/protocol.json')
    steps = 3 * len(splits['fit'])
    schedule, rng = [], random.Random(SEED)
    for _ in range(3):
        order = list(range(len(splits['fit'])))
        rng.shuffle(order)
        schedule.extend(order)
    schedule_path = run / 'training/schedule.json'
    schedule_value = {'seed': SEED, 'epochs': 3,
                      'item_ids': [splits['fit'][i]['id'] for i in schedule]}
    if schedule_path.exists() and read(schedule_path) != schedule_value:
        raise ValueError('Frozen training exposure schedule changed')
    save(schedule_path, schedule_value)
    latest = directory / 'latest.pt'
    start, best_loss, best_path = 0, float('inf'), None
    if latest.exists():
        payload = torch.load(latest, map_location=runtime.base.device, weights_only=False)
        if payload['arm'] != arm or payload['steps'] != steps or payload['seed'] != SEED:
            raise ValueError('Training resume contract mismatch')
        if runtime.bank is not None:
            runtime.bank.load_adapter_state_dict(payload['adapter'])
        else:
            runtime.frequency.load_state_dict(payload['adapter'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        start, best_loss, best_path = payload['step'], payload['best_loss'], payload['best_path']
        if 'cpu_rng' in payload:
            torch.set_rng_state(payload['cpu_rng'].cpu())
            torch.cuda.set_rng_state_all([x.cpu() for x in payload['cuda_rng']])
    runtime.training_mode(True)
    begun = time.perf_counter()
    if (directory / 'validation_initial.json').exists():
        initial_loss = read(directory / 'validation_initial.json')['loss']
    else:
        initial_loss, initial_rows = validation(runtime, splits['val'], targets, check)
        save(directory / 'validation_initial.json', {'loss': initial_loss, 'items': initial_rows})
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for step in range(start, steps):
                check()
                item = splits['fit'][schedule[step]]
                prepared = runtime.prepare(item, answer_for(targets, item))
                optimizer.zero_grad(set_to_none=True)
                with runtime.context(item, prepared):
                    loss = runtime.loss(prepared)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite native answer CE')
                    loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                if not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in parameters):
                    raise AssertionError('Real adapter training has no nonzero gradient')
                optimizer.step()
                append(directory / 'updates.jsonl', {'step': step + 1, 'id': item['id'],
                       'loss': float(loss.detach()), 'gradient_norm': float(norm),
                       'wall_seconds': time.perf_counter() - begun})
                del prepared, loss
                if (step + 1) % 256 == 0 or step + 1 == steps:
                    val_loss, rows = validation(runtime, splits['val'], targets, check)
                    path = directory / f'checkpoint_{step + 1:06d}.pt'
                    tensor_save(torch, path, {'arm': arm, 'step': step + 1, 'adapter': runtime.adapter_state(),
                                             'units': units, 'seed': SEED, 'val_loss': val_loss})
                    save(directory / f'validation_{step + 1:06d}.json', {'loss': val_loss, 'items': rows,
                                                'deployment_merged_qk': runtime.bank is not None})
                    if val_loss < best_loss:
                        best_loss, best_path = val_loss, str(path)
                if (step + 1) % 64 == 0 or step + 1 == steps:
                    tensor_save(torch, latest, {'arm': arm, 'step': step + 1, 'steps': steps, 'seed': SEED,
                                'adapter': runtime.adapter_state(), 'optimizer': optimizer.state_dict(),
                                'best_loss': best_loss, 'best_path': best_path,
                                'cpu_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()})
                status(run, 'training', arm=arm, completed=step + 1, expected=steps,
                       best_validation_loss=None if best_path is None else best_loss)
    finally:
        runtime.training_mode(False)
    if any(p.grad is not None or p.requires_grad for p, version in base_versions):
        raise AssertionError('Frozen base received optimizer gradients')
    if any(p._version != version and id(p) not in mergeable_weights for p, version in base_versions):
        raise AssertionError('Unselected frozen base weight changed during training')
    if runtime.bank is not None and any(not torch.equal(runtime.bank.wrappers[key].base.weight, value)
                                       for key, value in merge_backup.items()):
        raise AssertionError('QK deployment validation did not restore base weights bitwise')
    if best_path is None:
        raise AssertionError('No validation-selected trained checkpoint')
    metadata = runtime.bank.metadata if runtime.bank is not None else {'parameters': sum(p.numel() for p in parameters)}
    result = {'status': 'complete', 'arm': arm, 'optimizer_updates': steps,
              'checkpoint': best_path, 'checkpoint_sha256': sha(best_path),
              'selection': 'minimum held-out TRAIN-val mean answer CE, evaluated with merged QK',
              'seed': SEED, 'validation_loss': best_loss, 'initial_validation_loss': initial_loss,
              'adapter_metadata': metadata, 'elapsed_seconds': time.perf_counter() - begun,
              'frozen_base_gradients_none': True, 'unselected_base_versions_unchanged': True,
              'qk_merge_restore_bitwise': runtime.bank is not None,
              'test_used_for_training_or_selection': False, 'single_seed_exploratory': True}
    save(summary_path, result)
    runtime.clear_adapter()
    return result


def train_all(runtime, run, check):
    manifest = read(run / 'data/train_manifest.json')
    splits = manifest['splits']
    targets = read(run / 'data/train_targets_private.json')['targets']
    gate_path = run / 'training/native_loss_identity.json'
    if not gate_path.exists():
        torch = runtime.torch
        runtime.clear_adapter()
        item = splits['fit'][0]
        prepared = runtime.prepare(item, answer_for(targets, item))
        with torch.no_grad():
            exact = runtime.loss(prepared)
            labels = torch.full_like(prepared['inputs'].input_ids, -100)
            labels[:, prepared['prompt_length']:] = prepared['targets']
            runtime.reset_hawk()
            native = runtime.model(**prepared['inputs'], labels=labels, use_cache=False).loss
        if not torch.allclose(exact, native, rtol=1e-6, atol=1e-6):
            raise AssertionError('Answer-only native loss differs from original model labels loss')
        save(gate_path, {'id': item['id'], 'selected_answer_ce': float(exact),
                         'original_native_labels_ce': float(native), 'passed': True})
        del prepared, exact, native, labels
    selection = choose_units(runtime, run, splits, targets, check)
    results = {}
    for arm in TRAINED:
        check()
        results[arm] = train_one(runtime, run, arm, splits, targets, selection, check)
    save(run / 'training/trained_freeze.json', results)
    return results
