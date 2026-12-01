"""Matched projector updates with offline answer-distribution supervision."""

from collections import defaultdict
import hashlib
import random
import time

from scripts.rres_repair.common import append, read, save, sha, status
from scripts.rres_repair.training import tensor_save

from .protocol import ARMS, CONFIG


def rank(key):
    return hashlib.sha256(f'{CONFIG["seed"]}/{key}'.encode()).digest()


def choose_teachers(families):
    """Match KD counts within original native-correctness strata."""
    pools = defaultdict(list)
    screened = defaultdict(list)
    for uid, family in families.items():
        if family['up']['base']:
            stratum = family['native']['base']
            pools[stratum].append(uid)
            if all(family['up'].values()):
                screened[stratum].append(uid)
    direct = set()
    for stratum, pool in pools.items():
        selected = sorted(pool, key=lambda uid: rank(f'direct/{uid}'))[:len(screened[stratum])]
        direct.update(selected)
    accepted = {uid for ids in screened.values() for uid in ids}
    return {
        'direct': sorted(direct), 'screened': sorted(accepted),
        'eligible': sorted(uid for ids in pools.values() for uid in ids),
        'screened_original_native_wrong': len(screened[False]),
        'screened_original_native_correct': len(screened[True]),
        'direct_overlap': len(direct & accepted),
    }


def coarsened_log_probs(logits, indices, torch):
    """Keep the named token probabilities and the exact complement mass."""
    normalizer = torch.logsumexp(logits, dim=-1, keepdim=True)
    retained = logits.gather(-1, indices)
    dropped = logits.scatter(-1, indices, float('-inf'))
    tail = torch.logsumexp(dropped, dim=-1, keepdim=True)
    return torch.cat((retained, tail), dim=-1) - normalizer


def compressed_target(logits, labels, top_k, torch):
    k = min(top_k, logits.shape[-1] - 1)
    ids = logits.topk(k, dim=-1).indices
    add_gold = (ids != labels).all(dim=-1)
    ids = ids.clone()
    ids[add_gold, -1] = labels[add_gold, 0]
    return ids.cpu(), coarsened_log_probs(logits, ids, torch).cpu()


def get_teacher_targets(runtime, run, items, selection, check):
    torch = runtime.torch
    path = run / 'training/teacher.pt'
    metadata = path.with_suffix('.json')
    ids = sorted(set(selection['direct']) | set(selection['screened']))
    if path.exists() and metadata.exists():
        audit = read(metadata)
        if audit['ids'] != ids or audit['sha256'] != sha(path):
            raise ValueError('Frozen offline teacher cache changed')
        return torch.load(path, map_location='cpu', weights_only=True)
    payload, rows = {}, []
    with torch.inference_mode():
        for index, uid in enumerate(ids):
            check()
            item = items[uid]
            prepared = runtime.prepare(item, view='up', answer=item['training_answer'])
            logits = runtime.answer_logits(prepared)
            labels = prepared['targets'].reshape(-1, 1)
            support, log_probs = compressed_target(logits, labels, CONFIG['kd_top_k'], torch)
            payload[uid] = {'ids': support, 'log_probs': log_probs, 'labels': labels.cpu()}
            rows.append({'id': uid, 'view': prepared['audit'], 'answer_tokens': len(labels)})
            status(run, 'teacher_targets', completed=index + 1, expected=len(ids))
    tensor_save(torch, path, payload)
    save(metadata, {'ids': ids, 'sha256': sha(path), 'view': 'up', 'top_k': CONFIG['kd_top_k'], 'rows': rows})
    return payload


def validation(runtime, items, check):
    with runtime.torch.no_grad():
        values = []
        for item in items:
            check()
            prepared = runtime.prepare(item, answer=item['training_answer'])
            values.append(float(runtime.loss(prepared)))
    return sum(values) / len(values)


def train_arm(runtime, run, arm, schedule, manifest, ids, teacher, selection, check):
    torch = runtime.torch
    functional = torch.nn.functional
    folder = run / 'training' / arm
    summary = folder / 'summary.json'
    if summary.exists():
        record = read(summary)
        if record['optimizer_updates'] != len(schedule) or sha(record['checkpoint']) != record['checkpoint_sha256']:
            raise ValueError('Completed projector checkpoint changed')
        return record
    runtime.restore_projection()
    torch.manual_seed(CONFIG['seed'])
    init_val = validation(runtime, manifest['validation'], check)
    selected = set(selection.get(arm, []))
    kd_weight = CONFIG['kd_weight'] * len(manifest['train']) / max(1, len(selected))
    params = runtime.start_projection_training()
    optimizer = torch.optim.AdamW(params, lr=CONFIG['learning_rate'], weight_decay=0.)
    checkpoint = folder / 'progress.pt'
    start = 0
    if checkpoint.exists():
        progress = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if progress['arm'] != arm or progress['total_steps'] != len(schedule):
            raise ValueError('Projector resume contract changed')
        runtime.load_projection(progress['projection'])
        optimizer.load_state_dict(progress['optimizer'])
        start = progress['step']
    begun = time.perf_counter()
    try:
        with torch.inference_mode(False), torch.enable_grad():
            for step, uid in enumerate(schedule[start:], start + 1):
                check()
                item = ids[uid]
                prepared = runtime.prepare(item, answer=item['training_answer'])
                optimizer.zero_grad(set_to_none=True)
                logits = runtime.answer_logits(prepared)
                labels = prepared['targets'].reshape(-1)
                ce = functional.cross_entropy(logits, labels)
                kd = None
                if uid in selected:
                    cached = teacher[uid]
                    if not torch.equal(labels.cpu(), cached['labels'].reshape(-1)):
                        raise ValueError('Mismatched answer token positions for teacher and student')
                    support = cached['ids'].to(logits.device)
                    student_log = coarsened_log_probs(logits, support, torch)
                    teacher_log = cached['log_probs'].to(logits.device)
                    kd = functional.kl_div(student_log, teacher_log, reduction='batchmean', log_target=True)
                loss = ce if kd is None else ce + kd_weight * kd
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('Non-finite projector loss')
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
                if grad <= 0.:
                    raise ArithmeticError('No projector gradient')
                runtime.assert_frozen()
                optimizer.step()
                append(folder / 'updates.jsonl', {
                    'step': step, 'id': uid, 'ce': float(ce.detach()),
                    'kd': None if kd is None else float(kd.detach()), 'loss': float(loss.detach()),
                    'gradient_norm': grad, 'elapsed_seconds': time.perf_counter() - begun,
                    'resume_from_step': start,
                })
                del prepared, logits, loss, ce, kd
                if step % CONFIG['training_checkpoint_interval'] == 0 or step == len(schedule):
                    tensor_save(torch, checkpoint, {'arm': arm, 'step': step, 'total_steps': len(schedule),
                                                   'projection': runtime.projection_state(),
                                                   'optimizer': optimizer.state_dict()})
                if step % 4 == 0 or step == len(schedule):
                    status(run, 'training', arm=arm, completed=step, expected=len(schedule))
    finally:
        runtime.end_projection_training()
    runtime.assert_frozen()
    end_val = validation(runtime, manifest['validation'], check)
    final = folder / 'projector.pt'
    tensor_save(torch, final, runtime.projection_state())
    record = {'arm': arm, 'optimizer_updates': len(schedule), 'checkpoint': str(final),
              'checkpoint_sha256': sha(final), 'final_step_only': True,
              'initial_validation_ce': init_val, 'final_validation_ce': end_val,
              'distilled_item_count': len(selected), 'distilled_exposures': len(selected) * CONFIG['epochs'],
              'seed': CONFIG['seed'], 'trainable_projection': runtime.projection_metadata,
              'elapsed_seconds': time.perf_counter() - begun}
    save(summary, record)
    runtime.restore_projection()
    return record


def train(runtime, run, manifest, ids, teacher, selection, check):
    rng = random.Random(CONFIG['seed'])
    items = [item['id'] for item in manifest['train']]
    schedule = []
    for _ in range(CONFIG['epochs']):
        epoch = items.copy()
        rng.shuffle(epoch)
        schedule.extend(epoch)
    path = run / 'training/schedule.json'
    contract = {'ids': schedule, 'seed': CONFIG['seed'], 'epochs': CONFIG['epochs']}
    if path.exists() and read(path) != contract:
        raise ValueError('Matched training schedule changed')
    save(path, contract)
    records = {arm: train_arm(runtime, run, arm, schedule, manifest, ids, teacher, selection, check)
               for arm in ARMS[1:]}
    save(run / 'training/summary.json', {'arms': records, 'schedule_sha256': sha(path)})
    return records
