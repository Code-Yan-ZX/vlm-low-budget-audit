"""A small sequence-CE learning-carrier pilot, not a proposed new method.

The four-stream residual adapter deliberately uses a familiar architecture.
This verifies full-answer gradients and measures an actual optimization step
before investing in trained compression. A one-parent fit is not validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
import traceback

import torch
from torch import nn

from scripts.paired_pruning import runtime as native
from scripts.paired_pruning.artifacts import atomic_json, atomic_torch_save, sha256
from scripts.multistream_oracle.oracle import answer_token_ids, build_gold_batch, forward_gold, frozen_decoder
from scripts.research20 import common, data, representations
from scripts.research20.audit_sources import dependency_paths, model_identity
from scripts.idea_sweep.storage import freeze_phase, verify_phase
from scripts.context_substitution.run import other_compute_pids


def now(): return datetime.now(timezone.utc).isoformat()


class FourStreamResidual(nn.Module):
    """Separate RMS-scaled, rank-limited adapters; zero initialization is exact.

    The ordinary frozen source features are inputs, never optimization leaves.
    No question, answer, target embedding or teacher state enters this module.
    """
    def __init__(self, width=4096, rank=16):
        super().__init__()
        self.up = nn.ModuleList([nn.Linear(width, rank, bias=False) for _ in range(4)])
        self.down = nn.ModuleList([nn.Linear(rank, width, bias=False) for _ in range(4)])
        for layer in self.down: nn.init.zeros_(layer.weight)

    def forward(self, streams):
        if len(streams) != 4: raise ValueError('Main plus exactly three DS streams required')
        result = []
        for x, up, down in zip(streams, self.up, self.down):
            y = x.float()
            rms = y.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            delta = down(torch.nn.functional.silu(up(y/rms))) * rms
            result.append((y + delta).to(x.dtype))
        return result


def gold_from_packet(engine, ctx, keep, streams, targets):
    """Reuse native target shifts/3D origins, then insert differentiable payloads."""
    batch = build_gold_batch(engine, ctx['prep'], ctx['V'], ctx['DS'], targets, keep)
    slots = torch.where(batch.visual_slots)[0]
    original = batch.inputs['inputs_embeds'][0].detach()
    batch.inputs['inputs_embeds'] = original.index_copy(0, slots, streams[0].to(original.dtype))[None]
    batch.inputs['deepstack_visual_embeds'] = streams[1:]
    return batch


def event(out, name, call):
    """Inclusive operation timing; snapshots/serialization occur outside timer."""
    p = out/'events'/f'{time.time_ns()}_{name}.json'
    row = dict(name=name, state='running', utc=now())
    atomic_json(p, row)
    native.sync(); start = time.perf_counter()
    try:
        value = call(); native.sync()
        row.update(state='complete', elapsed_ms=(time.perf_counter()-start)*1000)
        atomic_json(p, row)
        return value, row
    except Exception:
        native.sync()
        row.update(state='failed', elapsed_ms=(time.perf_counter()-start)*1000, traceback=traceback.format_exc())
        atomic_json(p, row); raise


def read_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def training_spent(out):
    """Charge successful, failed and orphaned optimization attempts on resume."""
    total = 0.
    for path in (out/'events').glob('*_train_step_*.json'):
        row = json.loads(path.read_text())
        if 'elapsed_ms' not in row:
            raise RuntimeError('Interrupted step has unknown cost; preserve it and resolve the budget before resuming: '+str(path))
        total += row['elapsed_ms']/1000
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--original-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute: raise RuntimeError('Explicit --execute required')
    process_start = time.perf_counter()
    torch.set_num_threads(2)
    original, out = Path(args.original_run).resolve(), Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((original/'manifest.json').read_text())
    # Fixed before seeing new losses; this parent was already an exposed dev image.
    item = manifest['datasets']['DocVQA_TRAIN']['dev'][0]
    reserved = {r['parent_id'] for r in manifest['confirmation_identity_only']}
    if item['parent_id'] in reserved: raise ValueError('Confirmation parent forbidden')
    protocol = dict(schema='generative_carrier_v1', item=item, seed=20261116,
        k=256, rank=16, learning_rate=.003, updates=8, cap=128,
        training_parent_count=1, fit_only=True, confirmation_used=False,
        target='first original human alias, all answer tokens plus tokenizer EOS; no alias likelihood selection',
        architecture='four independent RMS-scaled rank16 residual adapters on a fixed spatial mean pool',
        generation_input='frozen public pixels only; no answers/question embeddings/teacher activations enter adapter',
        checkpointing='native text non-reentrant gradient checkpointing; frozen decoder weights, zero dropout',
        budget='First step measures cost; at most 8 completed updates and 180 seconds of optimization. Loading and audits separate. A single step may overrun and is preserved.',
        advancement='Learning carrier passes if finite all-stream gradients, frozen weights, complete target shift and >=20% fit CE reduction. Fit generation is recorded, never held-out evidence.',
        novelty='Known residual adapter; no new candidate number or novelty claim',
        cost_scope='Research cost only; graphics contention allowed and recorded externally. No competitive latency claim.',
        new_information='Prior E08 fit only last-logit ridge. This runs actual multi-token sequence CE through stock decoder and all three DeepStack streams.',
        model_identity=model_identity(), original_manifest_sha256=sha256(original/'manifest.json'))
    atomic_json(out/'protocol.json', protocol, frozen=True)
    own = [Path(__file__).resolve(), Path(__file__).with_name('test_generative_carrier.py').resolve()]
    cpu_path = original/'audits/round3_carrier_v1/cpu_final/result.json'
    cpu = json.loads(cpu_path.read_text())
    if cpu.get('exit_code') != 0 or cpu.get('gpu_visible_devices') != '':
        raise RuntimeError('Matching successful CPU-only gates required')
    for p in own:
        if cpu.get('source_sha256',{}).get(str(p)) != sha256(p):
            raise RuntimeError('CPU gate source identity differs: '+str(p))
    paths = sorted(set(dependency_paths()+own+[original/'manifest.json',out/'protocol.json',cpu_path]))
    initial = freeze_phase(out, 'initial', paths, dict(model_identity=protocol['model_identity']))
    verify_phase(initial)
    if (out/'result.json').exists():
        result = json.loads((out/'result.json').read_text())
        if result['state'] == 'complete':
            atomic_json(out/'status.json',dict(state='complete',completed_updates=result['optimization_updates'],fit_only=True,resumed_without_model=True))
            print(json.dumps(dict(state='already_complete', new_model_calls=0))); return
    foreign = other_compute_pids()
    if foreign: raise RuntimeError(f'Other CUDA compute exists: {foreign}')
    attempt = out/'attempts'/str(time.time_ns()); attempt.mkdir(parents=True)
    atomic_json(attempt/'start.json', dict(state='loading', utc=now()))
    torch.manual_seed(protocol['seed'])
    checkpoint = out/'checkpoint.pt'
    try:
        engine, load_event = event(out, 'load_engine', native.load_engine)
        frozen_parameter_versions = tuple(p._version for p in engine.model.parameters())
        loaded = freeze_phase(out, 'loaded', sorted(set(paths+dependency_paths())), dict(model_identity=protocol['model_identity']))
        verify_phase(loaded)
        for p, digest in loaded['files'].items():
            dest = out/'sources'/digest/Path(p).name
            if not dest.exists(): dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
            if sha256(dest) != digest: raise ValueError('Source snapshot changed')
        ctx, preparation = event(out, 'prepare_exposed_fit_parent', lambda:common.prepare(engine, common.public_item(item), 1024))
        keep = representations.uniform_anchors(1024, 256, (32,32), ctx['V'].device)
        labels = representations._spatial_assignment(1024, keep, (32,32))
        matrix = representations._hard_matrix(labels, 256)
        matrix = matrix/matrix.sum(1, keepdim=True)
        # Ordinary tensors are essential: training cannot save inference tensors.
        with torch.inference_mode(False), torch.no_grad():
            base = [(matrix.float()@x.float()).to(x.dtype).detach().clone() for x in (ctx['V'],*ctx['DS'])]
        module = FourStreamResidual(rank=protocol['rank']).to(ctx['V'].device)
        optimizer = torch.optim.AdamW(module.parameters(), lr=protocol['learning_rate'], weight_decay=0.)
        targets = answer_token_ids(engine.tok, item['answers'][0], ctx['V'].device, append_eos=True)
        if len(targets) < 2: raise ValueError('Pilot requires at least one answer token plus EOS')
        atomic_json(out/'targets.json', dict(token_ids=targets.cpu().tolist(), token_count=len(targets),
            decoded_answer=item['answers'][0], training_only=True), frozen=True)
        rows = []
        if checkpoint.exists():
            saved = read_checkpoint(checkpoint)
            module.load_state_dict(saved['module']); optimizer.load_state_dict(saved['optimizer'])
            rows = saved['rows']; torch.set_rng_state(saved['cpu_rng'])
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        # Per-generation durable rows allow restart without overwriting old output.
        def generation(name, adapted):
            path = out/'predictions'/f'{name}.json'
            if path.exists(): return json.loads(path.read_text())
            verify_phase(loaded)
            def run():
                with torch.no_grad(): streams = module(base) if adapted else base
                packet = common.packet(ctx, keep, V=streams[0], DS=streams[1:])
                return common.generate_packet(engine, ctx, packet, cap=protocol['cap'])
            prediction, ev = event(out, 'generate_'+name, run)
            score, detail = data.score(item, prediction['text'])
            prediction.update(item_id=item['item_id'], parent_id=item['parent_id'], score=score,
                metric=detail, fit_parent=True, training_steps=len(rows) if adapted else 0, event=ev)
            atomic_json(path, prediction, frozen=True); return prediction
        baseline = generation('spatial_untrained', False)
        # Decoder flags are restored even after failure. Only module params train.
        cumulative = training_spent(out)
        while len(rows) < protocol['updates'] and cumulative < 180:
            verify_phase(loaded)
            step = len(rows)
            torch.cuda.reset_peak_memory_stats()
            def update():
                optimizer.zero_grad(set_to_none=True)
                with torch.inference_mode(False), torch.enable_grad(), frozen_decoder(engine, checkpointing=True):
                    streams = module(base)
                    batch = gold_from_packet(engine, ctx, keep, streams, targets)
                    logits, loss = forward_gold(engine, batch)
                    if not bool(torch.isfinite(loss)): raise FloatingPointError('Nonfinite sequence CE')
                    loss.backward()
                    grads = [sum(float(p.grad.float().square().sum()) for p in (u.weight,d.weight) if p.grad is not None)**.5
                             for u,d in zip(module.up,module.down)]
                    if not all(g>0 and g<float('inf') for g in grads): raise RuntimeError('Missing or invalid stream gradient')
                    norm = float(torch.nn.utils.clip_grad_norm_(module.parameters(), 1.))
                    optimizer.step()
                    return dict(step=step, loss=float(loss.detach()), per_stream_grad_norm=grads,
                        total_unclipped_grad_norm=norm, target_count=len(targets),
                        prediction_positions=batch.prediction_positions.cpu().tolist(),
                        prompt_length=batch.prompt_length, physical_visual_count=int(batch.visual_slots.sum()),
                        frozen_decoder_no_parameter_grads=all(p.grad is None for p in engine.model.parameters()))
            row, ev = event(out, f'train_step_{step}', update)
            row.update(elapsed_ms=ev['elapsed_ms'], peak_allocated_bytes=torch.cuda.max_memory_allocated(), event=ev)
            rows.append(row); cumulative = training_spent(out)
            # A checkpoint is the commit point. A crash can leave an orphan
            # row, which is retained and costed, but never silently accepted.
            atomic_json(out/'updates'/f'{step:03d}_{time.time_ns()}.json', row, frozen=True)
            atomic_torch_save(checkpoint, dict(module=module.state_dict(), optimizer=optimizer.state_dict(), rows=rows,
                cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()))
            atomic_json(out/'status.json', dict(state='training', completed_updates=len(rows), cumulative_training_seconds=cumulative))
            print(json.dumps(dict(step=step, loss=row['loss'], elapsed_ms=row['elapsed_ms'])), flush=True)
        if not rows:
            atomic_json(out/'status.json',dict(state='budget_exhausted_without_completed_updates', cumulative_training_seconds=cumulative))
            atomic_json(attempt/'end.json',dict(state='budget_exhausted_without_completed_updates',wall_seconds=time.perf_counter()-process_start))
            return
        def final_ce():
            with torch.no_grad():
                return float(forward_gold(engine, gold_from_packet(engine,ctx,keep,module(base),targets))[1])
        final_loss, final_event = event(out, 'final_sequence_ce', final_ce)
        trained = generation('spatial_trained_fit_only', True)
        verify_phase(loaded)
        if tuple(p._version for p in engine.model.parameters()) != frozen_parameter_versions:
            raise RuntimeError('A frozen model tensor version changed')
        initial_loss = rows[0]['loss']
        result = dict(state='complete', optimization_updates=len(rows), requested_updates=8,
            budget_exhausted=len(rows)<8, trainable_parameters=sum(p.numel() for p in module.parameters()),
            initial_sequence_ce=initial_loss, final_sequence_ce=final_loss,
            relative_fit_ce_reduction=(initial_loss-final_loss)/initial_loss,
            learning_carrier_pass=final_loss <= .8*initial_loss,
            all_stream_gradient_gates=all(all(g>0 for g in r['per_stream_grad_norm']) for r in rows),
            frozen_parameter_tensor_versions_unchanged=True,
            frozen_weight_evidence='requires_grad False, optimizer excludes decoder, no decoder grads, unchanged PyTorch tensor versions; weight contents not rehashed',
            fit_only=True, independent_validation_parents=0, confirmation_calls=0,
            baseline_prediction=baseline, trained_fit_prediction=trained,
            research_cost=dict(training_seconds=cumulative, load_ms=load_event['elapsed_ms'],
                preparation_ms=preparation['elapsed_ms'], final_ce_ms=final_event['elapsed_ms'],
                process_wall_seconds=time.perf_counter()-process_start),
            method_success=False, novelty_claim=False)
        atomic_json(out/'result.json', result, frozen=True)
        atomic_json(out/'status.json', dict(state='complete', completed_updates=len(rows), fit_only=True))
        atomic_json(attempt/'end.json', dict(state='complete', wall_seconds=time.perf_counter()-process_start))
        print(json.dumps({k:v for k,v in result.items() if k not in ('baseline_prediction','trained_fit_prediction')}), flush=True)
    except Exception:
        atomic_json(attempt/'failure.json', dict(state='failed_preserved', traceback=traceback.format_exc(),
            process_wall_seconds=time.perf_counter()-process_start))
        atomic_json(out/'status.json', dict(state='failed_preserved', attempt=str(attempt)))
        raise


if __name__ == '__main__': main()
