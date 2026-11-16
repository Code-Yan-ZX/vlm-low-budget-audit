"""E08: answer-free, low-rank correction of the last prefill text state.

The dense model is a FIT/VAL teacher only. Deployment runs one compressed
prefill and predicts a residual from its final normalized text hidden state.
Only the initial generation logits change: prefix KV and every later hidden
state are native and unchanged. This narrow intervention is intentional.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
import traceback

import torch

from scripts.paired_pruning.artifacts import atomic_json, atomic_torch_save, sha256
from . import common
from .representations import compress_features

QWEN = Path(__file__).resolve().parents[2]
DEFAULT_INDEX = QWEN / 'outputs/idea_sweep/run_20261115/cache/index.json'
SEEDS = (11, 23, 37)
SCOPE = 'last normalized prefill text hidden only; prefix KV and subsequent decode states unchanged'
POOL = 'spatial nearest-anchor uniform pool, shared assignments across all four streams'


def uniform_pool_packet(ctx, k=256):
    """Exactly the same compressed packet is used for all E08 controls."""
    gthw = ctx['prep'].get('gthw')
    if gthw is not None:
        grid = gthw.reshape(-1, 3)
        if len(grid) != 1 or int(grid[0, 0]) != 1:
            raise ValueError('E08 currently requires one static image')
        hw = tuple(int(v) // 2 for v in grid[0, 1:])
    else:
        side = math.isqrt(len(ctx['V'])); hw = (side, side)
    compressed = compress_features(2, ctx['V'], ctx['DS'], k, hw, variant='spatial')
    return common.packet(ctx, compressed['keep'], V=compressed['V'], DS=compressed['DS'],
                         metadata=dict(pool=POOL, **compressed['metadata']))


@torch.inference_mode()
def _prefill(engine, ctx, p, *, use_cache=False):
    emb, pos, mask, ds, seq, origin = common.compact(engine, ctx, p)
    length = emb.shape[1]
    output = engine.text(inputs_embeds=emb, position_ids=pos,
        attention_mask=torch.ones((1, length), device=emb.device, dtype=torch.long),
        visual_pos_masks=mask, deepstack_visual_embeds=ds, use_cache=use_cache, return_dict=True)
    return output, pos, length, origin


def _input_roster(index_path, expected_counts=None):
    index = json.loads(Path(index_path).read_text())
    # Deliberately never traverse index['rows']: those files contain teachers.
    rows = index['input_rows']
    if not rows or any(r['role'] not in ('fit', 'val') for r in rows):
        raise ValueError('Only preexisting FIT/VAL input-only rows may train E08')
    if len({r['item_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate training item')
    fit_parents = {(r['dataset'], r['parent_id']) for r in rows if r['role'] == 'fit'}
    val_parents = {(r['dataset'], r['parent_id']) for r in rows if r['role'] == 'val'}
    if fit_parents & val_parents:
        raise ValueError('FIT/VAL parent leakage')
    counts = dict(Counter(r['role'] for r in rows))
    if expected_counts is not None and counts != expected_counts:
        raise ValueError(f'Unexpected training roster: {counts}')
    return rows


def collect_training_states(engine, run_dir, index_path=DEFAULT_INDEX, k=256,
                            expected_counts=None):
    """Resume per-row dense/compressed teacher extraction, without answers.

    run_dir is the dedicated E08 directory, not the shared experiment root.
    Existing artifacts are validated and reused; changed sources/configuration
    require a new directory. No vision encoder is run: its frozen input-only
    four-stream cache is shared and its original acquisition cost is disclosed.
    """
    from scripts.idea_sweep.features import _context

    run = Path(run_dir); (run / 'states').mkdir(parents=True, exist_ok=True)
    rows = _input_roster(index_path, expected_counts)
    source = {str(Path(__file__).resolve()): sha256(__file__),
              str(Path(common.__file__).resolve()): sha256(common.__file__),
              str(Path(__file__).with_name('representations.py')):
                  sha256(Path(__file__).with_name('representations.py'))}
    config = dict(schema=1, index_path=str(Path(index_path).resolve()),
        index_sha256=sha256(index_path), k=k, pool=POOL, scope=SCOPE,
        counts=dict(Counter(r['role'] for r in rows)), source_sha256=source,
        answer_teacher=False, screen_training=False, confirmation_training=False,
        reused_input_feature_cache=True,
        shared_cache_cost='Original vision-encoder acquisition is reused, not counted as newly executed training; source index records historical cost.',
        roster=[{key:r[key] for key in ('dataset','item_id','parent_id','role','sha256','path')} for r in rows])
    atomic_json(run/'state_collection_config.json', config, frozen=True)
    device = next(engine.text.parameters()).device
    collected = []; start = time.perf_counter(); newly_executed = 0
    try:
        for entry in rows:
            stem = hashlib.sha256(entry['item_id'].encode()).hexdigest()[:24]
            target = run/'states'/f'{stem}.pt'
            identity = {key:entry[key] for key in ('dataset','item_id','parent_id','role')}
            identity.update(source_input_sha256=entry['sha256'], k=k)
            if target.exists():
                stored = torch.load(target, map_location='cpu', weights_only=False)
                if stored['identity'] != identity:
                    raise ValueError(f'Existing state identity mismatch: {target}')
            else:
                row_start = time.perf_counter()
                if sha256(entry['path']) != entry['sha256']:
                    raise ValueError('Frozen input-only feature cache changed')
                row = torch.load(entry['path'], map_location='cpu', weights_only=False)
                if row.get('label_stage') != 'input_only_no_answer_teacher':
                    raise ValueError('Refusing a teacher-augmented feature cache')
                if any(row[key] != identity[key] for key in ('dataset','item_id','parent_id','role')):
                    raise ValueError('Feature cache metadata disagrees with FIT/VAL roster')
                ctx = _context(row, device)
                common.sync(device); loaded = time.perf_counter()
                full, _, _, _ = _prefill(engine, ctx, common.packet(ctx))
                dense = full.last_hidden_state[0, -1].float().cpu().clone()
                del full
                common.sync(device); dense_done = time.perf_counter()
                pooled = uniform_pool_packet(ctx, k)
                compressed, _, _, _ = _prefill(engine, ctx, pooled)
                hidden = compressed.last_hidden_state[0, -1].float().cpu().clone()
                del compressed
                common.sync(device); finished = time.perf_counter()
                if not bool(torch.isfinite(dense).all() and torch.isfinite(hidden).all()):
                    raise ValueError('Nonfinite teacher state')
                stored = dict(identity=identity, dense=dense, compressed=hidden,
                    feature_dtype=str(row['features'].dtype), visual_count=len(ctx['V']),
                    actual_compressed_count=len(pooled['keep']),
                    image_sha256=row['image_sha256'], answer_teacher=False, scope=SCOPE,
                    seconds=dict(load_and_transfer=loaded-row_start, dense_prefill=dense_done-loaded,
                                 pool_and_compressed_prefill=finished-dense_done, total=finished-row_start))
                atomic_torch_save(target, stored)
                del row, ctx, pooled
                newly_executed += 1
            collected.append(dict(**identity, path=str(target.resolve()), sha256=sha256(target),
                                  seconds=stored['seconds']))
            atomic_json(run/'state_collection_progress.json', dict(complete=False,
                completed=len(collected), expected=len(rows), newly_executed=newly_executed,
                elapsed_seconds=time.perf_counter()-start, last_item=entry['item_id']))
            print(json.dumps(dict(stage='E08_teacher_states', completed=len(collected),
                                  expected=len(rows), newly_executed=newly_executed)), flush=True)
        value = dict(schema=1, complete=True, rows=collected, expected=len(rows),
            counts=config['counts'], config_sha256=sha256(run/'state_collection_config.json'),
            total_recorded_teacher_seconds=sum(r['seconds']['total'] for r in collected),
            total_recorded_dense_prefill_seconds=sum(r['seconds']['dense_prefill'] for r in collected),
            total_recorded_pool_and_compressed_seconds=sum(r['seconds']['pool_and_compressed_prefill'] for r in collected))
        atomic_json(run/'states_index.json', value, frozen=True)
        atomic_json(run/'state_collection_progress.json', dict(complete=True,
            completed=len(rows), expected=len(rows), newly_executed=newly_executed,
            elapsed_seconds=time.perf_counter()-start))
        return value
    except Exception:
        atomic_json(run/f'state_collection_failure_{time.time_ns()}.json',
                    dict(completed=len(collected), traceback=traceback.format_exc()))
        raise


def _ridge(z, target, ridge_ratio):
    gram = z.T @ z
    penalty = float(ridge_ratio * gram.trace() / max(1, gram.shape[0]))
    if not penalty > 0:
        raise ValueError('Degenerate projection variance')
    weights = torch.linalg.solve(gram + torch.eye(gram.shape[0], dtype=gram.dtype)*penalty,
                                 z.T @ target)
    return weights, penalty


def _metrics(target, prediction):
    mse = float((prediction-target).square().mean())
    base = float(target.square().mean())
    return dict(mse=mse, mse_over_no_correction=mse/max(base, 1e-20),
                mean_target_norm=float(target.norm(dim=-1).mean()),
                mean_prediction_norm=float(prediction.norm(dim=-1).mean()))


def fit_transport(fit_hidden, fit_delta, val_hidden, val_delta, *, seed=11, rank=32,
                  ridge_ratio=1e-3):
    """Closed-form fitting, all feature normalization estimated on FIT only."""
    started = time.perf_counter()
    x, y, vx, vy = [t.detach().to(device='cpu', dtype=torch.float64)
                    for t in (fit_hidden, fit_delta, val_hidden, val_delta)]
    if x.ndim != 2 or x.shape != y.shape or vx.shape != vy.shape or x.shape[1] != vx.shape[1]:
        raise ValueError('Expected paired [samples, hidden] dense residual targets')
    if min(len(x),len(vx)) < 2 or not all(bool(t.isfinite().all()) for t in (x,y,vx,vy)):
        raise ValueError('Invalid training states')
    rank = min(int(rank), x.shape[1], len(x)-1)
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    projection = torch.randn(x.shape[1], rank, generator=generator, dtype=torch.float64) / math.sqrt(x.shape[1])
    center = x.mean(0)
    z = (x-center) @ projection
    scale = z.square().mean(0).sqrt().clamp_min(1e-8)
    z = z/scale
    vz = ((vx-center) @ projection)/scale
    mean = y.mean(0)
    weights, penalty = _ridge(z, y-mean, ridge_ratio)
    permutation = torch.randperm(len(x), generator=generator)
    # The control must actually destroy pairing, including for tiny test data.
    for _ in range(100):
        if bool((permutation != torch.arange(len(x))).all()): break
        permutation = torch.randperm(len(x), generator=generator)
    else:
        permutation = torch.arange(len(x)).roll(1)
    random_weights, _ = _ridge(z, y[permutation]-mean, ridge_ratio)
    metrics = {}
    for role, features, target in (('fit',z,y), ('val',vz,vy)):
        metrics[role] = {name:_metrics(target,prediction) for name,prediction in (
            ('no_correction',torch.zeros_like(target)),
            ('mean',mean.expand_as(target)),
            ('candidate',mean+features@weights),
            ('random_pair',mean+features@random_weights))}
    # Same fitted carrier, actual public hidden inputs, known learnable target.
    # This diagnoses numerical/optimization failure, not scientific validity.
    planted = torch.randn(1,8,generator=generator,dtype=torch.float64)
    positive_y = z[:, :1] @ planted
    positive_vy = vz[:, :1] @ planted
    positive_w, _ = _ridge(z, positive_y, ridge_ratio)
    positive = dict(fit=_metrics(positive_y,z@positive_w),
                    val=_metrics(positive_vy,vz@positive_w),
                    target='known linear residual from the first projected public hidden coordinate',
                    diagnostic_only=True)
    positive['passed'] = all(positive[role]['mse_over_no_correction'] < .05 for role in ('fit','val'))
    model = dict(schema=1, seed=int(seed), rank=rank, ridge_ratio=ridge_ratio,
        ridge_penalty=penalty, center=center.float(), projection=projection.float(),
        scale=scale.float(), mean_delta=mean.float(), weights=weights.float(),
        random_weights=random_weights.float(), training_pairs=len(x), val_pairs=len(vx),
        target_scope=SCOPE, answer_teacher=False,
        random_pair_permutation=permutation.tolist())
    stats = dict(seed=int(seed), rank=rank, ridge_ratio=ridge_ratio, ridge_penalty=penalty,
        metrics=metrics, positive_control=positive, seconds=time.perf_counter()-started,
        training_pairs=len(x), val_pairs=len(vx), updates='one closed-form ridge solve per method/control',
        trainable_parameters=weights.numel()+mean.numel(),
        deployment_floats=center.numel()+projection.numel()+scale.numel()+mean.numel()+weights.numel(),
        deployment_float32_bytes=4*(center.numel()+projection.numel()+scale.numel()+mean.numel()+weights.numel()),
        random_pair_permutation_sha256=hashlib.sha256(permutation.numpy().tobytes()).hexdigest(),
        scope=SCOPE, validation_used_for_hyperparameters=False)
    return model, stats


def train_transport(run_dir, seeds=SEEDS, rank=32, ridge_ratio=1e-3):
    """Fit all prespecified seeds; validation never chooses a best seed."""
    run = Path(run_dir); index_path = run/'states_index.json'
    index = json.loads(index_path.read_text())
    if not index['complete']:
        raise ValueError('Teacher-state extraction incomplete')
    config = dict(seeds=list(seeds), rank=rank, ridge_ratio=ridge_ratio,
                  states_index_sha256=sha256(index_path), source_sha256=sha256(__file__),
                  validation_used_for_hyperparameters=False, answer_teacher=False, scope=SCOPE)
    atomic_json(run/'training_config.json', config, frozen=True)
    states = {'fit':[], 'val':[]}; provenance = []
    for entry in index['rows']:
        if sha256(entry['path']) != entry['sha256']:
            raise ValueError('Teacher-state cache changed')
        row = torch.load(entry['path'], map_location='cpu', weights_only=False)
        if row['identity']['role'] not in states:
            raise ValueError('Unexpected teacher role')
        states[row['identity']['role']].append(row)
        provenance.append({k:entry[k] for k in ('dataset','item_id','parent_id','role','path','sha256')})
    fit_x = torch.stack([r['compressed'] for r in states['fit']])
    fit_y = torch.stack([r['dense']-r['compressed'] for r in states['fit']])
    val_x = torch.stack([r['compressed'] for r in states['val']])
    val_y = torch.stack([r['dense']-r['compressed'] for r in states['val']])
    reports = []
    for seed in seeds:
        checkpoint = run/f'seed_{seed}.pt'; stats_path = run/f'seed_{seed}.json'
        if checkpoint.exists() and stats_path.exists():
            stats = json.loads(stats_path.read_text())
            if sha256(checkpoint) != stats['checkpoint_sha256']:
                raise ValueError('Frozen E08 checkpoint changed')
        else:
            model, stats = fit_transport(fit_x,fit_y,val_x,val_y,seed=seed,rank=rank,ridge_ratio=ridge_ratio)
            model['training_config_sha256'] = sha256(run/'training_config.json')
            model['compression_budget'] = index['rows'][0]['k']
            atomic_torch_save(checkpoint, model)
            stats.update(checkpoint_path=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint))
            atomic_json(stats_path, stats, frozen=True)
        reports.append(stats)
        print(json.dumps(dict(stage='E08_ridge',seed=seed,positive_pass=stats['positive_control']['passed'],
                              val=stats['metrics']['val'])),flush=True)
    report = dict(schema=1, complete=True, seeds=reports, provenance=provenance,
        train_parents=len({(r['dataset'],r['parent_id']) for r in provenance if r['role']=='fit'}),
        val_parents=len({(r['dataset'],r['parent_id']) for r in provenance if r['role']=='val'}),
        all_positive_pass=all(r['positive_control']['passed'] for r in reports),
        teacher_collection_seconds=index['total_recorded_teacher_seconds'],
        total_new_ridge_seconds=sum(r['seconds'] for r in reports),
        trainable_base_model_parameters=0, labels_consumed=0, screen_training=False,
        teacher_forward_calls=len(provenance)*2, teacher_vision_forward_calls=0,
        training_config_sha256=sha256(run/'training_config.json'), scope=SCOPE)
    atomic_json(run/'training_report.json', report, frozen=True)
    return report


def load_transport(run_dir, seed=11, device='cpu'):
    path = Path(run_dir)/f'seed_{seed}.pt'
    stats = json.loads(path.with_suffix('.json').read_text())
    if sha256(path) != stats['checkpoint_sha256']:
        raise ValueError('Frozen transport checkpoint changed')
    if not stats['positive_control']['passed']:
        raise ValueError('E08 carrier failed its positive learning control')
    model = torch.load(path,map_location=device,weights_only=False)
    model['checkpoint_path'] = str(path.resolve()); model['checkpoint_sha256'] = stats['checkpoint_sha256']
    return model


def predict_delta(hidden, model, variant='candidate'):
    """No dense teacher or answer is an accepted deployment argument."""
    x = hidden.float()
    if variant in ('none','no_correction'):
        return torch.zeros_like(x)
    if variant == 'mean':
        return model['mean_delta'].expand_as(x)
    if variant not in ('candidate','random_pair'):
        raise ValueError(variant)
    z = ((x-model['center']) @ model['projection'])/model['scale']
    weights = model['weights'] if variant == 'candidate' else model['random_weights']
    return model['mean_delta'] + z @ weights


@torch.inference_mode()
def generate_transport(engine, ctx, model=None, *, variant='candidate', k=256,
                       cap=128, fixed=False, p=None):
    if variant not in ('none','no_correction') and model is None:
        raise ValueError('A fitted correction requires a frozen training checkpoint')
    if model is not None and int(model.get('compression_budget',k)) != k:
        raise ValueError('Cross-budget deployment must be explicitly implemented and reported')
    device = ctx['V'].device; common.sync(device); start = time.perf_counter()
    p = uniform_pool_packet(ctx,k) if p is None else p
    if len(p['keep']) != k:
        raise ValueError('E08 packet does not match declared budget')
    common.sync(device); pooled = time.perf_counter()
    output,pos,length,origin = _prefill(engine,ctx,p,use_cache=True)
    hidden = output.last_hidden_state[:, -1]
    common.sync(device); native_prefilled = time.perf_counter()
    # Only the readout of this state changes; no past_key_values are edited.
    delta = predict_delta(hidden,model,variant)
    corrected = hidden if variant in ('none','no_correction') else (hidden.float()+delta).to(hidden.dtype)
    if not bool(torch.isfinite(corrected).all()):
        raise ValueError('Nonfinite transported state')
    logits = engine.model.lm_head(corrected)
    cache = output.past_key_values
    common.sync(device); prefilled = time.perf_counter()
    tokens=[]
    for step in range(cap):
        tok = int(logits.argmax(-1)[0])
        if not fixed and tok in engine.eos_ids: break
        tokens.append(tok)
        if step+1 == cap: break
        output = engine.text(input_ids=torch.tensor([[tok]],device=device),
            position_ids=torch.full((3,1,1),origin+step,device=device,dtype=torch.long),
            past_key_values=cache, cache_position=torch.tensor([length+step],device=device),
            attention_mask=torch.ones((1,length+step+1),dtype=torch.long,device=device),
            use_cache=True,return_dict=True)
        logits = engine.model.lm_head(output.last_hidden_state[:,-1])
        cache = output.past_key_values
    common.sync(device); finished=time.perf_counter()
    return dict(text=engine.tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False),
        token_ids=tokens,truncated=len(tokens)>=cap,actual_visual_count=k,source_visual_count=len(ctx['V']),
        ds_lengths=[len(d) for d in p['DS']],keep_idx=p['keep'].cpu().tolist(),native_positions=True,
        positions_sha256=hashlib.sha256(pos.cpu().numpy().tobytes()).hexdigest(),
        answer_in_selection=False,fresh_kv=True,fixed_generation_length=fixed,
        cached_generation_ms=(finished-start)*1000,generation_ready_perf_counter=finished,
        stages_ms=dict(pool=(pooled-start)*1000,prefill=(native_prefilled-pooled)*1000,
                       transport_and_head=(prefilled-native_prefilled)*1000,decode=(finished-prefilled)*1000),
        execution_batch_size=1,metadata=dict(scope=SCOPE,pool=POOL,variant=variant,
            seed=None if model is None else model['seed'],
            correction_norm=float(delta.norm()),original_hidden_norm=float(hidden.float().norm()),
            checkpoint_sha256=None if model is None else model.get('checkpoint_sha256'),
            training_pairs=0 if model is None else model['training_pairs'],
            inference_dense_teacher_calls=0,prefix_kv_edited=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-dir',required=True)
    parser.add_argument('--index',default=str(DEFAULT_INDEX))
    parser.add_argument('--k',type=int,default=256)
    parser.add_argument('--fit-only',action='store_true')
    args=parser.parse_args()
    if not args.fit_only:
        from scripts.context_substitution.run import wait_gpu
        from scripts.paired_pruning.runtime import load_engine
        Path(args.run_dir).mkdir(parents=True,exist_ok=True)
        wait_gpu(Path(args.run_dir))
        engine=load_engine()
        collect_training_states(engine,args.run_dir,args.index,args.k,expected_counts={'fit':144,'val':36})
        del engine
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    train_transport(args.run_dir)


if __name__=='__main__': main()
