"""Frozen, resumable native QA and fresh timing for context substitution."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import time
import traceback

import torch
from PIL import Image

from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.paired_pruning import runtime as native
from scripts.idea_sweep import runtime as rt
from scripts.idea_sweep.storage import Store, now

QWEN = Path(__file__).resolve().parents[2]
ROOT = QWEN.parent
ARMS = ('full1024', 'rres256', 'dense_keep', 'sparse_keep', 'lr_context',
        'zero_context', 'wrong_context', 'mixed_context')
MODES = dict(sparse_keep='drop', lr_context='same', zero_context='zero',
             wrong_context='wrong', mixed_context='mixed')


def fixed_keep(prep, k=256):
    """64 regular anchors + pixel-variance ranking, before any visual layers."""
    if prep['n_vis'] != 1024 or tuple(prep['gthw'][0].tolist()) != (1, 64, 64) or k != 256:
        raise ValueError('Frozen selector requires the 1024->256 static square grid')
    # Input rows are native 2x2-group-major. Ranking uses only pixel values.
    score = prep['pv'].reshape(1024, -1).float().var(dim=1, unbiased=False)
    if not torch.isfinite(score).all():
        raise ValueError('Nonfinite source pixels')
    axis = torch.arange(2, 32, 4, device=score.device)
    anchors = (axis[:, None] * 32 + axis[None, :]).reshape(-1)
    occupied = torch.zeros(1024, dtype=torch.bool, device=score.device)
    occupied[anchors] = True
    ranked = torch.argsort(score, descending=True, stable=True)
    extra = ranked[~occupied[ranked]][:k-len(anchors)]
    return torch.cat((anchors, extra)).sort().values


def donor_map(manifest, role):
    donors = {}
    for splits in manifest['datasets'].values():
        items = splits[role]
        if len(items) < 2:
            raise ValueError('Wrong-context control requires two independent input images')
        for i, item in enumerate(items):
            donor = items[(i+1) % len(items)]
            if donor['parent_id'] == item['parent_id'] or donor['image_sha256'] == item['image_sha256']:
                raise ValueError('Wrong context reused the same parent or image')
            donors[item['item_id']] = donor
    return donors


@torch.no_grad()
def prepare_pixels(engine, public, side=1024, *, image=None):
    if set(public) != rt.PUBLIC or sha256(public['image_path']) != public['image_sha256']:
        raise ValueError('Inference requires exactly public fields and unchanged source pixels')
    message = rt.message_for(public)
    if image is None:
        with native.low_resolution(engine, side):
            prep = engine.prepare(message, rt.dataset_name(public['dataset']))
    else:
        with rt.image_processor_override(engine, [image]):
            prep = engine.prepare(message, rt.dataset_name(public['dataset']))
    if prep['n_vis'] != (side//32)**2:
        raise ValueError('Processor changed the frozen native grid')
    return prep


@torch.no_grad()
def infer(engine, public, arm, *, donor=None, cap=128, fixed=False):
    """No answers or score labels enter this function or the encoder."""
    from .encoder import encode_context
    if arm not in ARMS or set(public) != rt.PUBLIC:
        raise ValueError('Unknown arm or private inference input')
    native.sync()
    started = time.perf_counter()
    metadata = dict(answer_in_selection=False, selector='64_grid_anchors_plus_192_pixel_variance',
                    high_resolution_forward=False, selected_source_positions_preserved=True)
    if arm == 'rres256':
        prep = prepare_pixels(engine, public, 512)
        V, DS = engine.encode(prep)
        keep = torch.arange(256, device=V.device)
        metadata.update(selector='none', input_resolution=512)
    else:
        raster, geometry = rt.stock_image(engine, public, side=1024)
        prep = prepare_pixels(engine, public, image=raster)
        keep = fixed_keep(prep)
        if arm in ('full1024', 'dense_keep'):
            fullV, fullDS = engine.encode(prep)
            if arm == 'full1024':
                keep = torch.arange(1024, device=fullV.device)
            V, DS = fullV[keep], [d[keep] for d in fullDS]
            metadata.update(high_resolution_forward=True, input_resolution=1024)
        else:
            low = None
            wrong = None
            if arm != 'sparse_keep':
                low = prepare_pixels(engine, public, 256,
                    image=raster.resize((256, 256), Image.Resampling.BICUBIC))
            if arm == 'wrong_context':
                if donor is None or set(donor) != rt.PUBLIC or donor['image_sha256'] == public['image_sha256']:
                    raise ValueError('Pre-fixed independent public donor required')
                donor_raster, unused = rt.stock_image(engine, donor, side=1024)
                wrong = prepare_pixels(engine, donor, 256,
                    image=donor_raster.resize((256, 256), Image.Resampling.BICUBIC))
            encoded = encode_context(engine.inner.visual, prep, keep,
                                     low_prep=low, wrong_prep=wrong, mode=MODES[arm])
            V, DS = encoded.V, list(encoded.DS)
            if not torch.equal(encoded.keep, keep):
                raise ValueError('Context encoder changed the fixed selection')
            expected_context = 0 if arm == 'sparse_keep' else 256
            if (encoded.metadata['detail_patch_embed_rows'] != 1024 or
                    encoded.metadata['context_patch_embed_rows'] != expected_context or
                    encoded.metadata['total_mlp_patch_rows'] != 27*(1024+expected_context) or
                    encoded.metadata['complete_high_resolution_encoding']):
                raise ValueError('Actual encoder execution differs from the frozen sparse/context budget')
            metadata.update(encoded.metadata, input_geometry=geometry)
    metadata.update(selector_cost_included=True,
                    all_preprocessing_and_executed_encoding_cost_included=True)
    if V.shape[0] != len(keep) or len(DS) != 3 or any(d.shape != V.shape for d in DS):
        raise ValueError('Unaligned native V/DeepStack streams')
    if not all(torch.isfinite(x).all() for x in (V, *DS)):
        raise FloatingPointError('Nonfinite encoder output')
    state = engine.prefill(prep, None, None, keep, deepstack=True, pos='mrope3d',
                           V_sel=V, DS_sel=DS)
    ids, text = engine.decode(state, cap, ignore_eos=fixed)
    native.sync()
    ready = time.perf_counter()
    # Timing stops before GPU->CPU audit and scoring, as in the existing harness.
    seq = engine.keep_sequence(prep, keep)
    positions = engine.positions_full(prep)[0]
    if not torch.equal(state.keep_idx, keep) or not torch.equal(state.keep_seq, seq):
        raise ValueError('Retained sequence drift')
    if not torch.equal(state.positions_prefill, positions[:, :, seq]):
        raise ValueError('Native 3D mRoPE changed')
    if state.ds_lengths != [len(keep)]*3 or state.cache.get_seq_length() != state.lk+len(state.decode_positions):
        raise ValueError('DeepStack/cache alignment failed')
    if state.decode_positions and state.decode_positions[0] != int(positions.max())+1:
        raise ValueError('Native decode position drift')
    if fixed and len(ids) != cap:
        raise ValueError('Fixed-length timing terminated early')
    return dict(text=text, token_ids=ids, truncated=len(ids) >= cap, elapsed_ms=(ready-started)*1000,
                actual_visual_count=len(keep), source_visual_count=int(prep['n_vis']),
                keep_idx=keep.cpu().tolist(), ds_lengths=state.ds_lengths,
                native_positions=True, fresh_kv=True, answer_in_selection=False,
                context_metadata=metadata, fixed_generation_length=fixed)


def progress(run, **values):
    path = run/'status.json'
    state = json.loads(path.read_text()) if path.exists() else {}
    state.update(values, pid=os.getpid(), updated=now())
    atomic_json(path, state)
    print(json.dumps(values, ensure_ascii=False), flush=True)


def wait_gpu(run):
    if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '0':
        raise ValueError('This experiment supports only physical GPU0: CUDA_VISIBLE_DEVICES=0')
    started = time.monotonic()
    while True:
        memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
            '--format=csv,noheader,nounits'], text=True).splitlines()[0].split(',')
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
            '--format=csv,noheader,nounits'], text=True).strip()
        if int(memory[1]) >= 24576 and not apps:
            return
        progress(run, status='waiting_gpu', free_mib=int(memory[1]), other_compute=apps)
        if time.monotonic()-started > 86400:
            raise TimeoutError('GPU remained occupied for 24 hours; no other process was stopped')
        time.sleep(30)


def other_compute_pids():
    values = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
        '--format=csv,noheader,nounits'], text=True).splitlines()
    return [int(value.strip()) for value in values if value.strip().isdigit()
            and int(value.strip()) != os.getpid()]


def wait_loaded_exclusive(run):
    started=time.monotonic()
    while other_compute_pids():
        progress(run, status='waiting_gpu_exclusivity', other_compute=other_compute_pids())
        if time.monotonic()-started > 86400:
            raise TimeoutError('Other compute processes prevented exclusive measurement for 24 hours')
        time.sleep(30)


def freeze(run, manifest):
    path = run/'protocol.json'
    if path.exists():
        value = json.loads(path.read_text())
        verify(value)
        return value
    roots = ['scripts/context_substitution', 'scripts/idea_sweep', 'scripts/paired_pruning',
             'scripts/detail_allocation', 'scripts/student_transfer', 'scripts/multistream_oracle',
             'scripts/m13', 'scripts/discovery', 'model', 'VLMEvalKit/vlmeval/vlm/qwen3_vl']
    paths = [p for root in roots for p in (QWEN/root).rglob('*.py')]
    paths += [ROOT/'docs/context_substitution_prereg.md', run/'manifest.json']
    for name in ('data/history_audit.json', 'data/doc_history_parent_audit.json',
                 'data/historical_unresolved_coverage_audit.json',
                 'data/preparation_progress.json', 'cpu_checks.json', 'prior_evidence.json'):
        if (run/name).exists():
            paths.append(run/name)
    source_protocol = json.loads((QWEN/'outputs/paired_pruning/run_20261111/protocol.json').read_text())
    import transformers
    from PIL import __version__ as pillow_version
    value = dict(created=now(), arms=list(ARMS), sizes=manifest['sizes'],
        sizes_by_dataset=manifest.get('sizes_by_dataset'),
        source_sha256={str(p):sha256(p) for p in sorted(set(paths))},
        model_metadata_sha256=source_protocol['model_metadata_sha256'],
        model_weight_stat=source_protocol['model_weight_stat'],
        environment=dict(torch=torch.__version__, transformers=transformers.__version__, pillow=pillow_version),
        protocol='context_substitution_prereg.md', training=False, deterministic=True,
        confirm_policy='only_after_complete_frozen_screen_mechanism_and_cost_GO',
        selector='64_uniform_anchors_plus_192_remaining_pixel_variance',
        timing=dict(dev_per_domain=2, warmups=2, blocks=3, caps=[1,16],
                    scope='fresh source hash+preprocessing+selector+all encoding+prefill+fixed_decode'))
    for p in sorted(set(paths)):
        try:
            relative = p.relative_to(ROOT)
        except ValueError:
            continue
        target = run/'source_snapshot'/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    atomic_json(path, value, frozen=True)
    verify(value)
    return value


def verify(protocol):
    for path, digest in {**protocol['source_sha256'], **protocol['model_metadata_sha256']}.items():
        if sha256(path) != digest:
            raise ValueError(f'Frozen source/input changed: {path}; use a new run')
    for path, expected in protocol['model_weight_stat'].items():
        stat = Path(path).stat()
        if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != expected:
            raise ValueError(f'Frozen model weight changed: {path}')
    import transformers
    from PIL import __version__ as pillow_version
    actual = dict(torch=torch.__version__, transformers=transformers.__version__, pillow=pillow_version)
    if actual != protocol['environment']:
        raise ValueError('Frozen runtime environment changed')


def gates(engine, manifest, run):
    from .encoder import encode_context, _positions, _mapped_context_positions, _independent_low_step
    from scripts.idea_sweep.systems import encode_at_depth
    checks = []
    def check(name, passed, **detail):
        checks.append(dict(name=name, passed=bool(passed), **detail))
        atomic_json(run/'gates.json', dict(status='RUNNING', checks=checks))
        if not passed:
            raise RuntimeError('GPU gate failed: '+name)
    for dataset, splits in manifest['datasets'].items():
        public = rt.public_item(splits['dev'][0])
        raster, unused = rt.stock_image(engine, public)
        prep = prepare_pixels(engine, public, image=raster)
        fullV, fullDS = engine.encode(prep)
        fullkeep = torch.arange(1024, device=prep['pv'].device)
        rebuilt = encode_context(engine.inner.visual, prep, fullkeep, mode='drop')
        for index, (a,b) in enumerate(zip((fullV,*fullDS), (rebuilt.V,*rebuilt.DS))):
            check(dataset+f':fullkeep_stream{index}', a.shape == b.shape and
                  torch.allclose(a,b,rtol=.005,atol=.015625), max_abs=float((a.float()-b.float()).abs().max()))
        keep = fixed_keep(prep)
        reference = encode_at_depth(engine, prep, keep, 0, teacher_answer_dependent=False,
                                    selection_source='input_pixels_only')
        sparse = encode_context(engine.inner.visual, prep, keep, mode='drop')
        check(dataset+':m13_L0_sparse_identity', all(torch.allclose(a,b,rtol=.005,atol=.015625)
            for a,b in zip((reference.V,*reference.DS), (sparse.V,*sparse.DS))))
        low = prepare_pixels(engine, public, 256,
            image=raster.resize((256,256), Image.Resampling.BICUBIC))
        visual = engine.inner.visual
        absolute, native_positions = _positions(visual, low['gthw'])
        mapped = _mapped_context_positions(visual, (64,64), (16,16), low['pv'].device)
        x = visual.patch_embed(low['pv'])+absolute
        cu = torch.tensor([0,len(x)],device=x.device,dtype=torch.int32)
        low_errors=[]
        for layer,block in enumerate(visual.blocks):
            expected = block(x,cu_seqlens=cu,position_embeddings=native_positions)
            actual, unused_k, unused_v = _independent_low_step(block,x,native_positions,mapped)
            low_errors.append(float((expected.float()-actual.float()).abs().max()))
            if not torch.allclose(expected,actual,rtol=.005,atol=.015625):
                raise ValueError(f'Independent LR native state differs at layer {layer}')
            x=actual
        check(dataset+':independent_low_all_layers_native_identity', True, max_abs_per_layer=low_errors)
        del low,x,actual,expected,unused_k,unused_v
        del fullV, fullDS, rebuilt, reference, sparse, prep
        donor = rt.public_item(splits['dev'][1])
        for arm in ARMS:
            result = infer(engine, public, arm, donor=donor, cap=2, fixed=True)
            expected = 1024 if arm == 'full1024' else 256
            check(dataset+':'+arm+':native', result['actual_visual_count'] == expected and
                result['ds_lengths'] == [expected]*3 and result['native_positions'] and
                result['fresh_kv'] and not result['answer_in_selection'] and len(result['token_ids']) == 2)
    check('frozen_base', all(not p.requires_grad and p.grad is None for p in engine.model.parameters()))
    atomic_json(run/'gates.json', dict(status='PASS', checks=checks, completed=now()))


def measure(engine, manifest, store, run):
    donors = donor_map(manifest, 'dev')
    for dataset, splits in manifest['datasets'].items():
        for item in splits['dev']:
            public = rt.public_item(item)
            for cap in (1,16):
                pending = [a for a in ARMS if not all(store.has('timing', item['item_id'], a, cap,b) for b in range(3))]
                for unused in range(2):
                    for arm in pending:
                        wait_loaded_exclusive(run)
                        infer(engine, public, arm, donor=rt.public_item(donors[item['item_id']]), cap=cap, fixed=True)
                for block in range(3):
                    order = list(pending)
                    random.Random(f'{item["item_id"]}:{cap}:{block}').shuffle(order)
                    for arm in order:
                        if store.has('timing', item['item_id'], arm, cap,block):
                            continue
                        while True:
                            wait_loaded_exclusive(run)
                            result = infer(engine, public, arm, donor=rt.public_item(donors[item['item_id']]), cap=cap,fixed=True)
                            others=other_compute_pids()
                            if not others:
                                break
                            with (run/'timing_intrusions.jsonl').open('a') as stream:
                                stream.write(json.dumps(dict(item=item['item_id'],arm=arm,cap=cap,block=block,
                                    other_pids=others,discarded_elapsed_ms=result['elapsed_ms'],saved=now()))+'\n')
                        store.put('timing', item['item_id'], arm,
                            dict(result, dataset=dataset, parent_id=item['parent_id'], saved=now()),cap,block)
                        progress(run, status='running', stage='timing', calls=store.count('timing'),
                                 item=item['item_id'], arm=arm, cap=cap)


def qa(engine, manifest, store, run, role):
    donors = donor_map(manifest, role)
    for dataset, splits in manifest['datasets'].items():
        for item in splits[role]:
            wait_loaded_exclusive(run)
            order = list(ARMS)
            random.Random('context:'+item['item_id']).shuffle(order)
            for arm in order:
                if store.has(role, item['item_id'], arm):
                    continue
                result = infer(engine, rt.public_item(item), arm,
                               donor=rt.public_item(donors[item['item_id']]))
                score = rt.score_item(item, result['text'])
                store.put(role, item['item_id'], arm, dict(result, score=score, dataset=dataset,
                    parent_id=item['parent_id'], error=False, saved=now()))
                progress(run, status='running', stage=role, calls=store.count(role),
                         item=item['item_id'], arm=arm)


def report(run, manifest, store, role='screen'):
    from .analysis import build_report
    rows = store.rows(role)
    timings = store.rows('timing')
    for row in rows:
        row['item_id'] = row['item']
        paired = [r for r in timings if r['dataset'] == row['dataset'] and r['arm'] == row['arm']]
        counts = manifest.get('sizes_by_dataset', {}).get(row['dataset'], manifest['sizes'])
        if len(paired) == counts['dev']*3*2:
            row['timing'] = dict(ttft_ms=median(r['elapsed_ms'] for r in paired if r['cap']==1),
                                 total_ms=median(r['elapsed_ms'] for r in paired if r['cap']==16))
    roster = [i for splits in manifest['datasets'].values() for i in splits[role]]
    value = build_report(rows, expected_items=roster, datasets=list(manifest['datasets']),
        phase=role, expected_per_dataset=None, timing_scope='deployment')
    value.update(updated=now(), timing_panel='two development images/domain; three paired blocks; no per-QA timing replication',
        actual_sizes_by_dataset={d:{p:len(v) for p,v in splits.items()} for d,splits in manifest['datasets'].items()},
        training_started=False, current_scope='first mechanism and actual-cost screen; no SOTA or novelty claim')
    atomic_json(run/f'{role}_report.json', value)
    atomic_json(run/'report.json', value)
    lines = ['# Context substitution experiment', '', f'Phase: {role}', '',
             'First mechanism and actual-cost experiment. No trained method or SOTA claim.', '',
             '| Dataset | Arm | Score (%) | QA | Truncated |', '|---|---|---:|---:|---:|']
    for dataset in manifest['datasets']:
        for arm in ARMS:
            rr = [r for r in rows if r['dataset']==dataset and r['arm']==arm]
            if rr:
                lines.append(f'| {dataset} | {arm} | {100*sum(r["score"] for r in rr)/len(rr):.3f} | {len(rr)} | {sum(r["truncated"] for r in rr)} |')
    lines += ['', 'Decision and paired statistical evidence:', '', '```json',
              json.dumps({k:v for k,v in value.items() if k in ('decision','mechanism','deployability','next_stage')}, ensure_ascii=False,indent=2), '```', '',
              'Fixed-length timing includes preprocessing, selector, all actual encoder work and fresh prefill/decode.', '',
              '| Arm | cap1 median ms | cap16 median ms |', '|---|---:|---:|']
    for arm in ARMS:
        med = [median(r['elapsed_ms'] for r in timings if r['arm']==arm and r['cap']==cap)
               if any(r['arm']==arm and r['cap']==cap for r in timings) else None for cap in (1,16)]
        if all(x is not None for x in med):
            lines.append(f'| {arm} | {med[0]:.3f} | {med[1]:.3f} |')
    (run/'report.md').write_text('\n'.join(lines)+'\n')
    return value


def freeze_decision(run, result, rows):
    """Freeze stable screen evidence, allowing confirmation to resume later."""
    ordered = sorted(rows, key=lambda r: (r['phase'],r['item'],r['arm'],r['cap'],r['block']))
    evidence = hashlib.sha256(json.dumps(ordered, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()
    path = run/'screen_decision.json'
    if path.exists():
        value = json.loads(path.read_text())
        if value['screen_evidence_sha256'] != evidence or value['decision'] != result['decision']:
            raise ValueError('Previously frozen screen evidence or decision changed')
        return value
    value = dict(decision=result['decision'], screen_evidence_sha256=evidence,
                 mechanism=result['mechanism'], deployability=result['deployability'],
                 next_stage=result['next_stage'], frozen=now())
    atomic_json(path, value, frozen=True)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', default=str(QWEN/'outputs/context_substitution/run_20261116'))
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    run.mkdir(parents=True, exist_ok=True)
    lock = (run/'owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    store = None
    try:
        from .data import prepare
        progress(run, status='preparing', stage='data')
        manifest = prepare(run)
        protocol = freeze(run, manifest)
        if args.prepare_only:
            progress(run, status='prepared', stage='frozen')
            return
        wait_gpu(run)
        progress(run, status='running', stage='model_load')
        engine = rt.load_engine()
        store = Store(run/'results.sqlite')
        gate_path = run/'gates.json'
        if not gate_path.exists() or json.loads(gate_path.read_text()).get('status') != 'PASS':
            progress(run, status='running', stage='gpu_gates')
            gates(engine, manifest, run)
        verify(protocol)
        measure(engine, manifest, store, run)
        qa(engine, manifest, store, run, 'screen')
        verify(protocol)
        result = report(run, manifest, store)
        freeze_decision(run, result, store.rows('screen')+store.rows('timing'))
        if result.get('decision') == 'go':
            progress(run, status='running', stage='independent_confirmation')
            qa(engine, manifest, store, run, 'confirm')
            verify(protocol)
            report(run, manifest, store, 'confirm')
            progress(run, status='confirmation_completed', stage='complete',
                     next_stage='Review confirmation plus public strong-baseline/KD comparisons before training')
        else:
            progress(run, status='screen_completed', stage='complete', decision=result.get('decision'),
                     confirm='not_promoted; no confirmation inference', training='not_started')
    except Exception:
        progress(run, status='failed', error=traceback.format_exc())
        raise
    finally:
        if store is not None:
            store.close()


if __name__ == '__main__':
    main()
