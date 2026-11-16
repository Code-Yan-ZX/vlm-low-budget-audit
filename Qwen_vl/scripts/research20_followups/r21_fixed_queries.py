"""CPU-only fixed dense-Q/K/V evaluation for R21.

No model loading, GPU kernels, answer text or generation. Inputs are captured
from one dense trajectory. Merely teacher-forcing identical tokens is not an
acceptable replacement for the identical probabilities/values passed here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from .coupled_sampling import CouplingPlan, FiniteProposal, sample_draws


VARIANTS = ('iid', 'common', 'random_shift', 'geometry')


def decode_design(captured: dict):
    """Accept the collector's plain tensor dictionaries, without CUDA loading."""
    p, plan = captured['proposal'], captured['plan']
    proposal = p if isinstance(p, FiniteProposal) else FiniteProposal(**p)
    coupling = plan if isinstance(plan, CouplingPlan) else CouplingPlan(
        pairs=tuple(tuple(pair) for pair in plan['pairs']), shifts=plan['shifts'],
        correlations=plan['correlations'], grid=int(plan['grid']))
    return proposal, coupling


def _cpu_float(x):
    if x.device.type != 'cpu':
        raise ValueError('CPU evaluator requires explicit detached CPU inputs')
    return x.detach().float().contiguous()


def make_counts(proposal: FiniteProposal, plan: CouplingPlan, count=256,
                repeats=512, seed_start=110003, design_seed=2909):
    """Cache counts once per image/layer, reusable for held-out fixed queries.

    Shape per variant is [G,repeats,N] int16 (8 MB at G8,N1024,R512).
    Returns all variants. Sampling generation cost is reported separately.
    """
    if proposal.boundaries.device.type != 'cpu' or plan.shifts.device.type != 'cpu':
        raise ValueError('Move the frozen proposal and plan to CPU explicitly')
    if not 0 < count < 32768 or repeats < 4 or repeats % 2:
        raise ValueError('count must fit int16; repeats must be even and >=4')
    start = time.perf_counter()
    groups, n = proposal.probability.shape
    result = {}
    seeds = [int(seed_start)+1000003*r for r in range(repeats)]
    for variant in VARIANTS:
        counts = torch.empty(groups, repeats, n, dtype=torch.int16)
        for rep, seed in enumerate(seeds):
            draws = sample_draws(proposal, plan, count, seed, variant, design_seed)
            row = torch.zeros(groups, n, dtype=torch.int64)
            row.scatter_add_(1, draws, torch.ones_like(draws))
            counts[:, rep] = row.to(torch.int16)
        result[variant] = counts
    return result, dict(count=int(count), repeats=int(repeats), seed_start=int(seed_start),
                        seed_stride=1000003, design_seed=int(design_seed),
                        count_construction_cpu_s=time.perf_counter()-start,
                        bytes=sum(x.numel()*x.element_size() for x in result.values()))


def _mean_ci(values, seed=7201, bootstrap=2000):
    """Conditional Monte Carlo CI, not a dataset generalization interval."""
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(bootstrap, len(x)))
    lo, hi = np.quantile(x[draws].mean(1), [.025, .975])
    return dict(mean=float(x.mean()), ci95=[float(lo), float(hi)], n=len(x),
                kind='percentile_bootstrap_independent_MC_units', bootstrap=bootstrap)


def ratio_weights(counts, probability, count, operator_mode='exact_ratio'):
    """FP32 ratio weights, optionally matching native log-bias quantization.

    Native compact_draws computes log multiplicity and log(m*pi) in FP64,
    stores FP32 offsets, then moment_bias casts them to hidden-state BF16.
    This mode reproduces that offset rounding only. It does not reproduce
    BF16 QK/AV matmuls, softmax or SDPA kernel arithmetic. CPU/GPU log kernels
    need not agree bitwise. Rounded weights also lose exact HH unbiasedness.
    """
    if operator_mode == 'exact_ratio':
        return counts.float()/(count*probability.float()[:, None])
    if operator_mode != 'bf16_log_bias':
        raise ValueError('Unknown fixed-query operator mode')
    offset = counts.double().log()-(count*probability.double()[:, None]).log()
    return offset.float().to(torch.bfloat16).float().exp()


def evaluate_query(proposal: FiniteProposal, counts_by_variant: dict,
                   visual_values: torch.Tensor, visual_probabilities: torch.Tensor,
                   text_numerator: torch.Tensor, text_mass: torch.Tensor,
                   output_weight: torch.Tensor, *, dense_y: torch.Tensor | None = None,
                   count=256, chunk=64, query_id='unspecified', threads=2,
                   operator_mode='exact_ratio'):
    """Evaluate exact ratio outputs and original full-dimensional W_o errors.

    visual_values[G,N,d], visual_probabilities[Hq,N], text_numerator[Hq,d],
    text_mass[Hq]. Text aggregates come from the SAME dense query and full KV.
    output_weight is PyTorch o_proj.weight[Dout,Hq*d], not a random sketch.
    dense_y is optional explicit FP32 attention output, used as an identity gate.
    All arguments must be CPU. Full visual V is shared across held-out queries;
    W_o is shared across images. No [head,token,4096] projection is constructed.
    """
    if chunk < 2 or chunk % 2:
        raise ValueError('Even chunks preserve independent replicate pairs')
    if operator_mode not in ('exact_ratio', 'bf16_log_bias'):
        raise ValueError('Unknown fixed-query operator mode')
    original_threads = torch.get_num_threads()
    torch.set_num_threads(int(threads))
    try:
        start = time.perf_counter()
        vv, a = _cpu_float(visual_values), _cpu_float(visual_probabilities)
        tn, tm, wo = _cpu_float(text_numerator), _cpu_float(text_mass), _cpu_float(output_weight)
        groups, n, dim = vv.shape
        heads = a.shape[0]
        if heads % groups or a.shape != (heads, n) or tn.shape != (heads, dim):
            raise ValueError('Incompatible fixed GQA attention inputs')
        if tm.shape != (heads,) or wo.shape[1] != heads*dim:
            raise ValueError('Incompatible text mass or original output projection')
        if proposal.probability.device.type != 'cpu' or proposal.probability.shape != (groups, n):
            raise ValueError('Mismatching CPU proposal')
        full_mass = a.sum(-1)+tm
        mass_error = float((full_mass-1).abs().max())
        if mass_error > 2e-5 or bool((a < 0).any()) or bool((tm < 0).any()):
            raise ValueError(f'Invalid full-attention probability mass: {mass_error}')
        hpg, dout = heads//groups, wo.shape[0]
        ag = a.reshape(groups, hpg, n)
        # [G,N,Hgroup*d], at 8/1024/4/128 occupies 16 MB, independent of repeats.
        weighted_values = (ag.transpose(1, 2)[..., None]*vv[:, :, None]).reshape(groups, n, hpg*dim)
        # Explicit ratio reference uses the SAME finite-precision total mass.
        # Softmax sum may differ from 1 by an ulp; assuming exactly 1 would add
        # a fixed numerical bias even for population counts / no compression.
        y = (torch.einsum('ghn,gnd->ghd', ag, vv)+tn.reshape(groups, hpg, dim))
        y = y/full_mass.reshape(groups, hpg, 1)
        dense_error = None
        if dense_y is not None:
            supplied = _cpu_float(dense_y).reshape(groups, hpg, dim)
            dense_error = float((y-supplied).abs().max())
            if not torch.allclose(y, supplied, atol=2e-5, rtol=2e-5):
                raise ValueError(f'Explicit dense identity failed: max_abs={dense_error}')
        blocks = wo.T.contiguous().reshape(groups, hpg*dim, dout)
        probability = proposal.probability
        output = {}
        for variant in VARIANTS:
            counts = counts_by_variant[variant]
            if counts.device.type != 'cpu' or counts.shape[0] != groups or counts.shape[2] != n:
                raise ValueError('Mismatching CPU counts')
            repeats = counts.shape[1]
            if repeats < 4 or repeats % 2 or not bool((counts.sum(-1) == count).all()):
                raise ValueError('Each group/replicate must contain m draws; repeats even >=4')
            variant_start = time.perf_counter()
            sum_z = torch.zeros(groups, dout, dtype=torch.float64)
            sum_error = torch.zeros(groups, hpg, dim, dtype=torch.float64)
            sum_head_sq = torch.zeros(groups, hpg, dtype=torch.float64)
            sum_cross = torch.zeros(groups, groups, dtype=torch.float64)
            group_sq_rows, total_sq_rows, centered_cross_pairs = [], [], []
            for first in range(0, repeats, chunk):
                last = min(repeats, first+chunk)
                weights = ratio_weights(counts[:, first:last], probability, count, operator_mode)
                numerator = torch.bmm(weights, weighted_values).reshape(groups, last-first, hpg, dim)
                numerator += tn.reshape(groups, 1, hpg, dim)
                denominator = torch.bmm(weights, ag.transpose(1, 2)) + tm.reshape(groups, 1, hpg)
                if not bool((denominator > 0).all()):
                    raise ValueError('Nonpositive ratio denominator')
                error = numerator/denominator[..., None]-y[:, None]
                z = torch.bmm(error.reshape(groups, last-first, hpg*dim), blocks)
                # Accumulate statistics in float64; expensive projections remain FP32.
                zd = z.double()
                sum_z += zd.sum(1)
                sum_error += error.double().sum(1)
                sum_head_sq += error.double().square().sum((1, 3))
                sum_cross += torch.einsum('grd,hrd->gh', zd, zd)
                group_sq_rows.append(zd.square().sum(-1).T)
                total_sq_rows.append(zd.sum(0).square().sum(-1))
                # Difference of independent replicates eliminates unknown group bias.
                # E[.5(||Σ Δz||² - Σ||Δz_g||²)] = 2Σ_{g<h}tr Cov(z_g,z_h).
                delta = zd[:, 0::2]-zd[:, 1::2]
                cross_pair = .5*(delta.sum(0).square().sum(-1)-delta.square().sum((0, 2)))
                centered_cross_pairs.extend(cross_pair.tolist())
            mean_z = sum_z/repeats
            mean_error = sum_error/repeats
            cross_second = sum_cross/repeats
            cross_cov = cross_second-mean_z@mean_z.T
            cross_term = float(cross_cov.sum()-cross_cov.diag().sum())
            bias_sq = float(mean_z.sum(0).square().sum())
            within_var = float(cross_cov.diag().sum())
            group_sq = torch.cat(group_sq_rows).numpy()
            total_sq = torch.cat(total_sq_rows).numpy()
            decomposition_error = abs(float(total_sq.mean())-(bias_sq+within_var+cross_term))
            output[variant] = dict(
                query_id=str(query_id), count=count, repeats=repeats,
                total_MSE=_mean_ci(total_sq),
                total_bias_sq=bias_sq,
                sum_within_group_variance=within_var,
                cross_covariance_term_plugin=cross_term,
                cross_covariance_term_unbiased_independent_pairs=_mean_ci(centered_cross_pairs),
                cross_covariance_matrix_plugin=cross_cov.tolist(),
                projected_group_bias_norm=mean_z.square().sum(-1).sqrt().tolist(),
                projected_group_MSE=group_sq.mean(0).tolist(),
                projected_group_MSE_CI=[_mean_ci(group_sq[:, g]) for g in range(groups)],
                pre_Wo_head_MSE=(sum_head_sq/repeats).tolist(),
                pre_Wo_group_mean_error=mean_error.tolist(),
                decomposition_abs_error=decomposition_error,
                raw_total_error_sq=total_sq.tolist(),
                raw_group_error_sq=group_sq.tolist(),
                raw_independent_pair_cross=centered_cross_pairs,
                projection_dtype='float32; accumulation=float64',
                cpu_evaluation_s=time.perf_counter()-variant_start,
                counts_sha256=hashlib.sha256(counts.numpy().tobytes()).hexdigest(),
            )
        contrasts = {}
        baseline = np.asarray(output['iid']['raw_total_error_sq'])
        for variant in VARIANTS[1:]:
            contrasts[variant+'_minus_iid_MSE'] = _mean_ci(
                np.asarray(output[variant]['raw_total_error_sq'])-baseline)
        contrasts['geometry_minus_random_shift_MSE'] = _mean_ci(
            np.asarray(output['geometry']['raw_total_error_sq'])-
            np.asarray(output['random_shift']['raw_total_error_sq']))
        return dict(schema=2, query_id=str(query_id), scope='identical_dense_QKV_fixed_query',
                    operator_mode=operator_mode,
                    native_SDPA_arithmetic_reproduced=False,
                    cross_device_log_bias_bitwise_identity_verified=False,
                    exact_HH_numerator_denominator_unbiasedness_claimed=False,
                    operator_limit='FP32 explicit attention ratio; optional native BF16 log-bias rounding only. Not a BF16 SDPA replica.',
                    bootstrap_scope='sampling noise conditional on this input/query, not dataset CI',
                    dense_probability_mass_max_error=mass_error,
                    reference_normalization='explicit numerator / (text_mass + visual_mass)',
                    explicit_dense_identity_max_abs_error=dense_error,
                    original_full_Wo=True, conditional_IID_cross_covariance_expectation=0,
                    variants=output, paired_MSE_contrasts=contrasts,
                    cpu_elapsed_s=time.perf_counter()-start, threads=int(threads),
                    conservative_temporary_projection_bytes=groups*min(chunk,repeats)*dout*12)
    finally:
        torch.set_num_threads(original_threads)


def _sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_capture(capture_path, weights_path, output_dir, *, count=256, repeats=512,
                chunk=64, threads=2, seed_start=110003, design_seed=2909,
                operator_mode='exact_ratio'):
    """Evaluate one image/layer capture, writing every query atomically.

    capture.pt plain dict: proposal, plan, visual_values, queries(list).
    Every query needs visual_probabilities, text_numerator, text_mass, dense_y,
    and step (or query_id). weights.pt is the original o_proj FP32 CPU Tensor,
    alternatively {'weight': Tensor}. Missing natural steps are simply absent.
    Existing output is reused only with exact input/code/config identity.
    """
    torch.set_num_threads(int(threads))
    capture_path, weights_path = Path(capture_path), Path(weights_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    captured = torch.load(capture_path, map_location='cpu', weights_only=True)
    weight_data = torch.load(weights_path, map_location='cpu', weights_only=True)
    weight = weight_data if isinstance(weight_data, torch.Tensor) else weight_data['weight']
    proposal, plan = decode_design(captured)
    queries = captured.get('queries', captured.get('heldout_queries'))
    if not isinstance(queries, list):
        raise ValueError('capture requires a list of actual held-out dense queries')
    identity = dict(capture_sha256=_sha(capture_path), weight_sha256=_sha(weights_path),
                    evaluator_sha256=_sha(__file__),
                    sampler_sha256=_sha(Path(__file__).with_name('coupled_sampling.py')),
                    count=count, repeats=repeats, chunk=chunk, threads=threads,
                    seed_start=seed_start, design_seed=design_seed, operator_mode=operator_mode)
    pending, reused = [], []
    seen = set()
    for i, query in enumerate(queries):
        query_id = str(query.get('query_id', 'step_'+str(query.get('step', i))))
        safe_id = ''.join(c if c.isalnum() or c in '_-' else '_' for c in query_id)
        if safe_id in seen:
            raise ValueError('Duplicate/sanitized-colliding query ids')
        seen.add(safe_id)
        target = output_dir/(safe_id+'.json')
        if target.exists():
            existing = json.loads(target.read_text())
            if existing.get('identity') != identity or not existing.get('complete'):
                raise ValueError(f'Refusing to overwrite nonmatching result: {target}')
            reused.append(str(target))
        else:
            pending.append((query_id, query, target))
    written = []
    if pending:
        counts, count_metadata = make_counts(proposal, plan, count, repeats, seed_start, design_seed)
        for query_id, query, target in pending:
            result = evaluate_query(proposal, counts, captured['visual_values'],
                query['visual_probabilities'], query['text_numerator'], query['text_mass'],
                weight, dense_y=query['dense_y'], count=count, chunk=chunk,
                query_id=query_id, threads=threads, operator_mode=operator_mode)
            record = dict(identity=identity, complete=True, count_metadata=count_metadata,
                          capture=str(capture_path.resolve()), weights=str(weights_path.resolve()),
                          query_phase=query.get('query_phase','unspecified_legacy_capture'),
                          source_prompt_position=query.get('source_prompt_position'),step=query.get('step'),
                          native_GPU_execution_performed_by_evaluator=False, result=result)
            temporary = target.with_suffix('.json.partial')
            temporary.write_text(json.dumps(record, ensure_ascii=False))
            temporary.replace(target)
            written.append(str(target))
            print(json.dumps(dict(completed=query_id, path=str(target),
                cpu_elapsed_s=result['cpu_elapsed_s'],
                contrasts=result['paired_MSE_contrasts'])), flush=True)
    return dict(written=written, reused=reused, identity=identity,
                missing_natural_queries_not_synthesized=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--count', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=512)
    parser.add_argument('--chunk', type=int, default=64)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed-start', type=int, default=110003)
    parser.add_argument('--design-seed', type=int, default=2909)
    parser.add_argument('--operator-mode', choices=('exact_ratio','bf16_log_bias'), default='exact_ratio')
    args = parser.parse_args()
    print(json.dumps(run_capture(args.capture, args.weights, args.out, count=args.count,
        repeats=args.repeats, chunk=args.chunk, threads=args.threads,
        seed_start=args.seed_start, design_seed=args.design_seed, operator_mode=args.operator_mode)))
