"""Read-only native prefill QKV collection for a controlled causal-support audit.

This is a diagnostic, not a compressed model or a downstream method result.
Q uses the frozen native formula on the complete original hidden-state shape;
K/V and post-o_proj attention outputs are copies of native tensors.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import time
import traceback
from contextlib import contextmanager

import torch
from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, atomic_torch_save, sha256
from scripts.context_substitution.run import other_compute_pids
from scripts.research20 import common, decoder
from scripts.research20.audit_sources import dependency_paths, model_identity
from scripts.idea_sweep.storage import freeze_phase, verify_phase

LAYERS = (0, 7)
DATASETS = ('DocVQA_TRAIN', 'TextVQA_TRAIN', 'InfoVQA_TRAIN')
CAP = 16
SCHEMA = 'native_causal_support_v1'
PARENT_WORK_BUDGET_SECONDS = 120.0


class BudgetExhausted(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def query_indices(start, end, length, last=8, device='cpu'):
    if not 0 <= start < end <= length or last < 1:
        raise ValueError('Invalid visual span or text-query count')
    # Only suffix prompt text, never generated/future queries. No duplicate rows.
    return torch.cat((torch.arange(start, end, device=device),
                      torch.arange(max(end, length-last), length, device=device))).long()


def cpu_copy(tensor):
    return tensor.detach().to(device='cpu', copy=True).contiguous()


@contextmanager
def observe(engine, start, end, length, layers=LAYERS):
    """Read-only hooks. Extra full-shape Q GEMMs are charged diagnostic work."""
    captures = {li: {} for li in layers}
    counts = {li: dict(prefill=0, decode=0) for li in layers}
    handles = []

    def before(li):
        def hook(module, args, kwargs):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            if hidden is None or hidden.ndim != 3 or hidden.shape[0] != 1:
                raise ValueError('Single-example hidden states required')
            if hidden.shape[1] == 1:
                counts[li]['decode'] += 1
                return None
            counts[li]['prefill'] += 1
            if hidden.shape[1] != length or counts[li]['prefill'] != 1:
                raise ValueError('Unexpected prefill shape/count')
            rows = query_indices(start, end, length, device=hidden.device)
            cos, sin = kwargs['position_embeddings']
            # Preserve full native GEMM shape before slicing; no FP32 cast.
            q = decoder._q(module, hidden, cos, sin)
            captures[li].update(queries=cpu_copy(q[0, :, rows]), query_rows=cpu_copy(rows),
                                scaling=float(module.scaling), q_reconstruction_input_shape=list(hidden.shape))
            return None
        return hook

    def after(li):
        def hook(module, args, kwargs, output):
            hidden = kwargs.get('hidden_states', args[0] if args else None)
            if hidden.shape[1] == 1:
                return None
            if not isinstance(output, tuple) or not isinstance(output[0], torch.Tensor):
                raise ValueError('Native attention tuple output required')
            rows = captures[li]['query_rows'].to(output[0].device)
            captures[li]['native_attention_outputs'] = cpu_copy(output[0][0, rows])
            captures[li]['native_output_is_post_o_proj'] = True
            return None
        return hook
    try:
        for li in layers:
            attention = engine.text.layers[li].self_attn
            handles.append(attention.register_forward_pre_hook(before(li), with_kwargs=True))
            handles.append(attention.register_forward_hook(after(li), with_kwargs=True))
        yield captures, counts
    finally:
        for handle in handles:
            handle.remove()


def check_identity(ids, text, counts, expected, tokenizer, cap=CAP):
    expected_ids = list(expected['token_ids'][:cap])
    expected_text = tokenizer.decode(expected_ids, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
    decode_calls = max(0, len(expected_ids)-int(len(expected_ids) >= cap))
    passed = ids == expected_ids and text == expected_text and all(
        c == dict(prefill=1, decode=decode_calls) for c in counts.values())
    return dict(passed=passed, natural_token_identity=ids == expected_ids,
                natural_text_identity=text == expected_text, expected_token_ids=expected_ids,
                token_ids=ids, text=text, expected_text=expected_text,
                expected_decode_calls=decode_calls, actual_layer_calls=counts,
                cap=cap, capped=len(ids) == cap,
                note='EOS is not emitted; an emitted final non-EOS token still incurs a decode to decide EOS unless cap is reached.')


def validate_capture(row):
    q, rows, k, v, out = (row[x] for x in
        ('queries', 'query_rows', 'keys', 'values', 'native_attention_outputs'))
    start, end, length = row['visual_start'], row['visual_end'], row['sequence_length']
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape or k.shape[1] != length:
        raise ValueError('QKV/cache dimensions disagree')
    if q.shape[0] % k.shape[0] or q.shape[-1] != k.shape[-1] or q.shape[1] != len(rows):
        raise ValueError('Invalid GQA/query shape')
    if not torch.equal(rows, query_indices(start, end, length)):
        raise ValueError('Query rows differ from complete visual span plus final text probes')
    if out.shape != (len(rows), row['model_width']):
        raise ValueError('Attention output width differs from model width')
    if row['position_ids'].shape != (3, length) or row['grid'][0]*row['grid'][1] != end-start:
        raise ValueError('Position/grid identity differs')
    if not torch.equal(row['keep_sequence'], torch.arange(length)):
        raise ValueError('Expected full native sequence')
    for name in ('queries', 'keys', 'values', 'native_attention_outputs'):
        if not torch.isfinite(row[name]).all():
            raise ValueError(f'Nonfinite {name}')
    if not row['native_output_is_post_o_proj']:
        raise ValueError('Wrong attention output source')


@torch.inference_mode()
def collect(engine, public, layers=LAYERS, cap=CAP):
    """Only public fields enter inference; reference predictions checked later."""
    if set(public) != common.PUBLIC:
        raise ValueError('Private inference fields rejected')
    begun = time.perf_counter()
    ctx = common.prepare(engine, public)
    prep = ctx['prep']; start, end = int(prep['img_start']), int(prep['img_end'])
    length = int(prep['ids'].shape[1]); native.sync(); prepared = time.perf_counter()
    raw_grid = prep['gthw'].detach().cpu().tolist()
    merge = int(engine.model.config.vision_config.spatial_merge_size)
    if len(raw_grid) != 1 or raw_grid[0][0] != 1 or any(x % merge for x in raw_grid[0][1:]):
        raise ValueError('Single still-image native grid required')
    grid = [raw_grid[0][1]//merge, raw_grid[0][2]//merge]
    with observe(engine, start, end, length, layers) as (captures, counts):
        state = engine.prefill(prep, ctx['V'], ctx['DS'], None, deepstack=True)
        native.sync(); prefilled = time.perf_counter()
        if state.lk != length or state.seq_full != length or state.n_vis != end-start:
            raise ValueError('Native full prefill dimensions differ')
        if state.pos_mode != 'mrope3d' or not state.deepstack or state.ds_lengths != [end-start]*3:
            raise ValueError('Native mRoPE/DeepStack prefill required')
        for li in layers:
            cache = state.cache.layers[li]
            captures[li].update(schema=SCHEMA, layer=li, keys=cpu_copy(cache.keys[0]),
                values=cpu_copy(cache.values[0]), visual_start=start, visual_end=end,
                sequence_length=length, grid=grid, raw_image_grid_thw=raw_grid,
                spatial_merge_size=merge, position_ids=cpu_copy(state.positions_prefill[:, 0]),
                keep_sequence=cpu_copy(state.keep_seq), prefill_max_pos=state.prefill_max_pos,
                rope_delta=state.rope_delta, ds_lengths=list(state.ds_lengths),
                model_width=int(engine.text.layers[li].self_attn.o_proj.weight.shape[0]),
                input_ids=cpu_copy(prep['ids'][0]), dataset=public['dataset'],
                item_id=public['item_id'],
                image_sha256=public['image_sha256'],
                public_prompt_sha256=hashlib.sha256(ctx['message'][-1]['value'].encode()).hexdigest(),
                q_source='Frozen decoder._q, full original hidden shape and storage dtype, then row slice; reconstructed, not directly intercepted Q',
                kv_source='Native complete prefill cache: post-k_norm/post-RoPE K, original V, all text and visual rows in original order',
                answer_used_in_inference=False, future_queries_captured=False, diagnostic_only=True)
            validate_capture(captures[li])
        native.sync(); copied = time.perf_counter()
        ids, text = engine.decode(state, cap, ignore_eos=False)
        native.sync(); decoded = time.perf_counter()
    stages = dict(prepare_ms=(prepared-begun)*1000,
        prefill_with_Q_reconstruction_and_output_copy_ms=(prefilled-prepared)*1000,
        cache_copy_and_schema_validation_ms=(copied-prefilled)*1000,
        natural_decode_ms=(decoded-copied)*1000)
    return dict(captures=captures, counts=counts, token_ids=ids, text=text,
                stages_ms=stages, prepare_substages_ms=ctx['stages_ms'],
                diagnostic_inference_wall_seconds=decoded-begun,
                native_layer_calls_prefill=state.layer_calls_prefill,
                native_decode_positions=list(state.decode_positions))


def reference(db, item):
    raw = db.execute("SELECT payload FROM calls WHERE phase='screen' AND item=? AND arm='full' AND cap=128 AND block=0",
                     (item['item_id'],)).fetchone()
    if raw is None:
        raise ValueError('Original full prediction missing')
    value = json.loads(raw[0])
    prompt = hashlib.sha256(common.message_for(common.public_item(item))[-1]['value'].encode()).hexdigest()
    for field, expected in dict(status='complete', dataset=item['dataset'], item_id=item['item_id'],
        parent_id=item['parent_id'], image_sha256=item['image_sha256'], public_prompt_sha256=prompt).items():
        if value.get(field) != expected:
            raise ValueError(f'Original full prediction identity mismatch: {field}')
    # Drop labels and scores before passing any reference around the collector.
    return dict(token_ids=value['token_ids'], text=value['text'],
                payload_sha256=hashlib.sha256(raw[0].encode()).hexdigest())


def verify_files(mapping):
    for path, digest in mapping.items():
        if sha256(path) != digest:
            raise ValueError(f'Changed frozen file: {path}')


def completed(out, item):
    path = out/'parents'/item['item_id']/'complete.json'
    if not path.exists(): return None
    value = json.loads(path.read_text())
    if value.get('state') != 'complete_native_identity' or not value['identity']['passed']:
        raise ValueError('Invalid completion marker')
    verify_files(value['artifact_sha256'])
    verify_files(value['weight_artifact_sha256'])
    return value


def previous_parent_work(out):
    """Unknown interrupted work is not silently assigned zero on resume."""
    total = 0.0
    for activity in (Path(out)/'activities').glob('*'):
        resource = activity/'resource.json'
        if not resource.exists():
            if (activity/'start.json').exists():
                raise RuntimeError('Interrupted activity has unknown cost; audit before resuming: '+str(activity))
            continue
        value = json.loads(resource.read_text())
        if 'parent_work_seconds' not in value:
            raise RuntimeError('Missing cumulative parent-work accounting: '+str(resource))
        total += float(value['parent_work_seconds'])
    return total


def budget_allows_next(prior, current=0.0):
    return prior+current < PARENT_WORK_BUDGET_SECONDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-run', required=True); parser.add_argument('--output', required=True)
    args = parser.parse_args(); original = Path(args.original_run).resolve(); out = Path(args.output).resolve()
    process_started = time.perf_counter(); torch.set_num_threads(1)
    if json.loads((original/'coordination/supervisor_status.json').read_text())['state'] != 'all_planned_queues_complete_requires_analysis':
        raise RuntimeError('Original planned queue incomplete')
    original_freeze = json.loads((original/'freeze_screen.json').read_text()); verify_phase(original_freeze)
    identity = model_identity()
    if identity != original_freeze['model_identity']:
        raise ValueError('Original model/runtime identity changed')
    manifest = json.loads((original/'manifest.json').read_text())
    items = [manifest['datasets'][d]['screen'][0] for d in DATASETS]
    out.mkdir(parents=True, exist_ok=True)
    cpu_report_path = original/'audits/round2_causal_collector_20261116_v1/cpu_gates_final.json'
    cpu_report = json.loads(cpu_report_path.read_text())
    if cpu_report.get('exit_code') != 0 or cpu_report.get('gpu_visible_devices') != '':
        raise RuntimeError('Successful CPU-only fixture report required')
    for tested in (Path(__file__).resolve(), Path(__file__).with_name('test_collect_causal_support.py').resolve()):
        if cpu_report.get('source_sha256', {}).get(str(tested)) != sha256(tested):
            raise RuntimeError('CPU fixture report does not match current source: '+str(tested))
    sources = sorted(set(dependency_paths()+[Path(p) for p in original_freeze['files']]+[
        Path(__file__).resolve(), Path(__file__).with_name('test_collect_causal_support.py').resolve(),
        original/'audits/round2_causal_collector_20261116_v1/protocol.md', cpu_report_path]))
    source_hashes = {str(p): sha256(p) for p in sources}
    protocol = dict(schema=SCHEMA, layers=LAYERS, cap=CAP, dataset_order=DATASETS,
        items=[dict(item_id=i['item_id'], parent_id=i['parent_id'], dataset=i['dataset'], image_sha256=i['image_sha256']) for i in items],
        original_run=str(original), original_manifest_sha256=sha256(original/'manifest.json'),
        original_freeze_sha256=sha256(original/'freeze_screen.json'), model_identity=identity,
        source_sha256=source_hashes, cpu_gate_report_path=str(cpu_report_path),
        cpu_gate_report_sha256=sha256(cpu_report_path), scope='Three exposed exploration parents; six layer captures; diagnostic only',
        confirmation_used=False, answers_used_in_inference=False, future_queries_captured=False,
        resource_policy='Inclusive process wall; load, setup, per-parent inference and serialization separately. No deployment-cost claim.',
        cumulative_parent_work_budget_seconds=PARENT_WORK_BUDGET_SECONDS,
        budget_policy='Check before and after parent, never hard-interrupt; overruns preserve captures and mark budget_exhausted_partial_requires_review. Loading/setup/source audits are separate.',
        q_policy='Full-shape native BF16-formula reconstruction, not direct native-Q interception',
        query_rows_policy='Original physical sequence row indices; separate 3-axis mRoPE position_ids saved')
    atomic_json(out/'protocol.json', protocol, frozen=True)
    # Content-addressed snapshots preserve every source without basename collision.
    for path, digest in source_hashes.items():
        target = out/'sources'/digest/Path(path).name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
        if sha256(target) != digest: raise ValueError('Source snapshot mismatch')
    rows = [x for i in items if (x := completed(out, i)) is not None]
    prior_parent_work = previous_parent_work(out)
    if not budget_allows_next(prior_parent_work):
        atomic_json(out/'status.json', dict(state='budget_exhausted_partial_requires_review', completed=len(rows),
            captures=2*len(rows), rows=rows, cumulative_parent_work_seconds=prior_parent_work, new_model_calls=0))
        return
    if len(rows) == len(items):
        atomic_json(out/'status.json', dict(state='complete_native_identity', completed=3,
            captures=6, rows=rows, resumed_without_model=True, new_model_calls=0))
        print(json.dumps(dict(state='already_complete', completed=3, captures=6))); return
    attempt_id = str(time.time_ns()); activity = out/'activities'/attempt_id
    activity.mkdir(parents=True, exist_ok=False)
    load_started = loaded = None; db = None; new_rows = []; current_attempt = None
    attempted_model_calls = completed_model_calls = 0
    parent_work_seconds = 0.0; work_started = None
    atomic_json(activity/'start.json', dict(utc=now(), state='running', completed_before=len(rows)))
    try:
        foreign = other_compute_pids()
        if foreign: raise RuntimeError(f'Other GPU compute present: {foreign}')
        atomic_json(out/'status.json', dict(state='loading', completed=len(rows), activity=str(activity)))
        load_started = time.perf_counter(); engine = native.load_engine(); native.sync(); loaded = time.perf_counter()
        # Lazy Python sources are frozen before the first inference call.
        loaded_paths = sorted(set(sources+dependency_paths()))
        loaded_freeze = freeze_phase(out, 'loaded', loaded_paths, dict(model_identity=identity))
        verify_phase(loaded_freeze)
        for path, digest in loaded_freeze['files'].items():
            target = out/'sources'/digest/Path(path).name
            if not target.exists(): target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, target)
            if sha256(target) != digest: raise ValueError('Loaded source snapshot mismatch')
        setup_started = time.perf_counter(); weights = {}
        for li in LAYERS:
            attn = engine.text.layers[li].self_attn; target = out/f'weights_layer{li}.pt'
            value = dict(layer=li, o_proj_weight=cpu_copy(attn.o_proj.weight),
                         o_proj_bias=None if attn.o_proj.bias is None else cpu_copy(attn.o_proj.bias))
            if target.exists():
                old = torch.load(target, map_location='cpu', weights_only=True)
                if not torch.equal(old['o_proj_weight'], value['o_proj_weight']): raise ValueError('Stored output weight differs')
                if (old['o_proj_bias'] is None) != (value['o_proj_bias'] is None): raise ValueError('Stored bias differs')
                if value['o_proj_bias'] is not None and not torch.equal(old['o_proj_bias'], value['o_proj_bias']): raise ValueError('Stored bias differs')
            else: atomic_torch_save(target, value)
            weights[li] = dict(o_proj_weight_path=str(target), o_proj_weight_file_sha256=sha256(target),
                               o_proj_stored_dtype=str(value['o_proj_weight'].dtype),
                               o_proj_bias_present=value['o_proj_bias'] is not None,
                               o_proj_weight_file_bytes=target.stat().st_size)
        weight_setup_seconds = time.perf_counter()-setup_started
        db = sqlite3.connect((original/'results.sqlite').as_uri()+'?mode=ro', uri=True); db.execute('PRAGMA query_only=ON')
        for item in items:
            if completed(out, item) is not None: continue
            if not budget_allows_next(prior_parent_work, parent_work_seconds):
                raise BudgetExhausted('Cumulative parent-work budget exhausted before next parent')
            if other_compute_pids(): raise RuntimeError('Other GPU compute appeared before parent')
            current_attempt = out/'parents'/item['item_id']/'attempts'/str(time.time_ns())
            current_attempt.mkdir(parents=True, exist_ok=False)
            parent_started = work_started = time.perf_counter(); expected = reference(db, item)
            torch.cuda.reset_peak_memory_stats()
            attempted_model_calls += 1
            atomic_json(current_attempt/'call_started.json', dict(state='running', utc=now(), item_id=item['item_id'], diagnostic_only=True))
            result = collect(engine, common.public_item(item))
            completed_model_calls += 1
            check = check_identity(result['token_ids'], result['text'], result['counts'], expected, engine.tok)
            atomic_json(current_attempt/'identity.json', dict(**check, full_reference_payload_sha256=expected['payload_sha256']))
            other_compute_after = other_compute_pids()
            save_started = time.perf_counter(); layer_files = []
            for li, row in result.pop('captures').items():
                row.update(**weights[li], parent_id=item['parent_id'], natural_token_identity=check['natural_token_identity'], native_identity_passed=check['passed'],
                    reference_payload_sha256=expected['payload_sha256'], protocol_sha256=sha256(out/'protocol.json'),
                    loaded_source_freeze_sha256=sha256(out/'freeze_loaded.json'), model_identity=identity,
                    token_ids=result['token_ids'], text=result['text'], identity=check)
                path = current_attempt/f'layer_{li}.pt'; atomic_torch_save(path, row); layer_files.append(str(path))
            resources = dict(stages_ms=result['stages_ms'], prepare_substages_ms=result['prepare_substages_ms'],
                diagnostic_inference_wall_seconds=result['diagnostic_inference_wall_seconds'],
                serialization_seconds=time.perf_counter()-save_started,
                parent_inclusive_wall_seconds=time.perf_counter()-parent_started,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                prefill_calls=1, natural_decode_calls=check['expected_decode_calls'], actual_layer_calls=result['counts'], new_generation_calls=1,
                note='Preparation substages are nested in prepare_ms, not additive; observer work and CPU copies are charged diagnostic overhead.')
            parent_work_seconds += time.perf_counter()-work_started; work_started = None
            resources['other_compute_after'] = other_compute_after
            resources['cumulative_parent_work_seconds'] = prior_parent_work+parent_work_seconds
            atomic_json(current_attempt/'resource.json', resources)
            if not check['passed']: raise RuntimeError('Observed full path failed token/text/EOS-forward identity')
            if other_compute_after: raise RuntimeError('Other GPU compute appeared during parent; not complete')
            verify_phase(loaded_freeze); verify_files(source_hashes)
            record = dict(state='complete_native_identity', item_id=item['item_id'], parent_id=item['parent_id'],
                dataset=item['dataset'], attempt=str(current_attempt), layer_files=layer_files, identity=check,
                resource=resources, artifact_sha256={str(p):sha256(p) for p in current_attempt.iterdir() if p.is_file()},
                weight_artifact_sha256={x['o_proj_weight_path']:x['o_proj_weight_file_sha256'] for x in weights.values()},
                artifact_bytes={str(p):p.stat().st_size for p in current_attempt.iterdir() if p.is_file()},
                shared_weight_file_bytes={x['o_proj_weight_path']:x['o_proj_weight_file_bytes'] for x in weights.values()})
            atomic_json(out/'parents'/item['item_id']/'complete.json', record, frozen=True)
            rows.append(record); new_rows.append(record); current_attempt = None
            if not budget_allows_next(prior_parent_work, parent_work_seconds):
                raise BudgetExhausted('Parent completed but cumulative work budget was exceeded; captures retained for review')
            atomic_json(out/'status.json', dict(state='running', completed=len(rows), captures=2*len(rows), rows=rows))
        verify_phase(original_freeze); verify_phase(loaded_freeze); verify_files(source_hashes)
        if model_identity() != identity: raise ValueError('Model identity changed during collection')
        atomic_json(out/'status.json', dict(state='complete_native_identity', completed=len(rows), captures=2*len(rows), rows=rows))
    except BudgetExhausted as error:
        partial = dict(state='budget_exhausted_partial_requires_review', utc=now(), reason=str(error),
            completed=len(rows), captures=2*len(rows), rows=rows,
            cumulative_parent_work_seconds=prior_parent_work+parent_work_seconds)
        atomic_json(activity/'budget_stop.json', partial); atomic_json(out/'status.json', partial)
    except Exception:
        failure = dict(state='failed_incomplete', utc=now(), traceback=traceback.format_exc(), completed=len(rows))
        atomic_json(activity/'failure.json', failure)
        if current_attempt is not None: atomic_json(current_attempt/'failure.json', failure)
        atomic_json(out/'status.json', failure); raise
    finally:
        if db is not None: db.close()
        if work_started is not None:
            parent_work_seconds += time.perf_counter()-work_started
        atomic_json(activity/'resource.json', dict(process_inclusive_wall_seconds=time.perf_counter()-process_started,
            model_load_seconds=None if loaded is None else loaded-load_started,
            model_load_completed=loaded is not None, output_projection_copy_seconds=locals().get('weight_setup_seconds'),
            new_generation_calls=completed_model_calls, attempted_generation_calls=attempted_model_calls,
            identity_accepted_generation_calls=len(new_rows), completed_parent_ids=[r['item_id'] for r in new_rows],
            failed_or_incomplete_attempt=str(current_attempt) if current_attempt else None,
            previous_completed_parents=len(rows)-len(new_rows), diagnostic_only=True,
            parent_work_seconds=parent_work_seconds, previous_parent_work_seconds=prior_parent_work,
            cumulative_parent_work_seconds=prior_parent_work+parent_work_seconds,
            parent_work_budget_seconds=PARENT_WORK_BUDGET_SECONDS,
            resource_scope='Inclusive process wall includes source/model audits, initialization, model load, storage and successful/failed parent work; components overlap and must not be summed into it.'))


if __name__ == '__main__': main()
