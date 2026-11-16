"""CPU fixed-state calibration/diagnostics for the separately frozen gate core.

No CLI/model loading/GPU execution. Runner supplies captured FIT and exposed DEV
rows, original gate/down weights, provenance, resource accounting and source freeze.
All targets are offline native activations, not inference-time method inputs.
PCA plus ridge is an initializer/diagnostic, NOT optimal reduced-rank regression.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def matrix(value, name, dtype=torch.float64):
    if not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or value.ndim != 2:
        raise ValueError(f'{name} must be a CPU matrix')
    result = value.detach().to(dtype=dtype)
    if not bool(torch.isfinite(result).all()):
        raise ValueError(f'Nonfinite {name}')
    return result


@torch.no_grad()
def input_pca_basis(x, rank):
    """Uncentered input PCA; explicit numerical-rank gate, no silent zero padding."""
    x = matrix(x, 'PCA input')
    if not isinstance(rank, int) or rank < 1 or rank > min(x.shape):
        raise ValueError('Requested rank exceeds observed input matrix dimensions')
    # Thin SVD avoids allocating the full D x D covariance. Offline cost is real.
    _, singular, vh = torch.linalg.svd(x, full_matrices=False)
    tolerance = torch.finfo(x.dtype).eps * max(x.shape) * singular[0]
    actual_rank = int((singular > tolerance).sum())
    if rank > actual_rank:
        raise ValueError(f'Requested rank {rank} exceeds measured numerical rank {actual_rank}')
    basis = vh[:rank].contiguous()
    energy = singular.square()
    meta = dict(requested_rank=rank, measured_numerical_rank=actual_rank,
                centering='none', work_dtype=str(x.dtype),
                rank_tolerance=float(tolerance), retained_energy_fraction=float(energy[:rank].sum()/energy.sum()),
                singular_values=singular.tolist(), samples=x.shape[0], input_width=x.shape[1],
                algorithm='thin SVD of uncentered observed FIT input; not optimal RRR')
    return basis, meta


@torch.no_grad()
def fit_ridge(z, target, ridge_scale=1e-4, fit_bias=False):
    """Fit target ~= z @ B.T + b; unpenalized intercept if fit_bias is true.

    lambda = ridge_scale * mean(diag(Z_centered.T @ Z_centered)). A tiny fallback
    only handles exactly constant features, and is recorded in metadata.
    """
    z, target = matrix(z, 'ridge features'), matrix(target, 'ridge targets')
    if z.shape[0] != target.shape[0] or not z.shape[0]:
        raise ValueError('Features/targets require the same nonempty FIT rows')
    if not isinstance(ridge_scale, (float, int)) or not 0 < ridge_scale < float('inf'):
        raise ValueError('Positive finite ridge_scale required')
    mean_z = z.mean(0) if fit_bias else torch.zeros(z.shape[1], dtype=z.dtype)
    mean_y = target.mean(0) if fit_bias else torch.zeros(target.shape[1], dtype=target.dtype)
    zc, yc = z-mean_z, target-mean_y
    gram = zc.T @ zc
    scale = float(gram.diag().mean())
    penalty = float(ridge_scale)*max(scale, torch.finfo(z.dtype).eps)
    solved = torch.linalg.solve(gram + penalty*torch.eye(z.shape[1], dtype=z.dtype), zc.T @ yc)
    B = solved.T.contiguous()
    bias = (mean_y-mean_z @ solved).contiguous()
    return B, bias, dict(ridge_scale=float(ridge_scale), actual_lambda=penalty,
                         mean_feature_gram_diagonal=scale, intercept_fitted=bool(fit_bias),
                         intercept_penalized=False, work_dtype=str(z.dtype))


@torch.no_grad()
def calibrate_controls(fit, gate_weight, method_rank=32, global_ranks=(32, 412), ridge_scale=1e-4):
    """Return CPU FP32 factors and explicit calibration metadata per control.

    FIT keys x, xa, g, ga contain paired source row/causal-anchor native states.
    Native gate_weight is REQUIRED: post-SiLU g cannot invert W_gate unambiguously.
    Standard lowrank control uses PCA(x) then W_gate @ A.T, followed by SiLU.
    Postlinear control fits native g with an explicit global intercept.
    """
    x, xa, g, ga = (matrix(fit[k], k) for k in ('x', 'xa', 'g', 'ga'))
    wg = matrix(gate_weight, 'native gate weight')
    if x.shape != xa.shape or g.shape != ga.shape or x.shape[0] != g.shape[0]:
        raise ValueError('Mismatched paired FIT row shapes')
    if wg.shape != (g.shape[1], x.shape[1]):
        raise ValueError('Native gate weight dimensions mismatch captured states')
    ranks = tuple(int(r) for r in global_ranks)
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError('Declare distinct global ranks')
    controls = {'native':dict(kind='native'), 'anchor_only':dict(kind='anchor_only')}
    a_delta, pca_delta = input_pca_basis(x-xa, method_rank)
    b_delta, _, ridge_delta = fit_ridge((x-xa) @ a_delta.T, g-ga, ridge_scale, False)
    controls['anchor_residual'] = dict(kind='anchor_residual', A=a_delta.float(), B=b_delta.float(),
        metadata=dict(PCA=pca_delta, ridge=ridge_delta, target='native post-SiLU g-ga',
                      form='ga + B A (x-xa)', factor_storage_dtype='torch.float32'))
    controls['exact_residual_positive_init'] = dict(kind='exact_residual_positive',
        A=a_delta.float(), B=torch.zeros_like(b_delta, dtype=torch.float32),
        metadata=dict(target='none; native identity with live B gradient at initialization'))
    # Same M, optimal constant FIT intercept: this only removes the conditional
    # anchor term, without changing the lowrank basis or fitted M.
    residual_global = g - (x @ a_delta.T) @ b_delta.T
    anchor_bias = ga - (xa @ a_delta.T) @ b_delta.T
    controls['sameM_fitted_constant_bias'] = dict(kind='global_postlinear_bias',
        A=a_delta.float(), B=b_delta.float(), bias=residual_global.mean(0).float(),
        metadata=dict(target='FIT mean(g - Mx), M fixed to anchor residual initializer',
                      same_M=True, FIT_anchor_bias_mean=anchor_bias.mean(0).float(),
                      note='Constant bias is optimized on FIT, not held-out; no gold targets'))
    a_all, pca_all = input_pca_basis(x, max(ranks))
    for rank in ranks:
        a = a_all[:rank].contiguous()
        basis_meta = dict(pca_all, requested_rank=rank,
            retained_energy_fraction=sum(s*s for s in pca_all['singular_values'][:rank])/
                                     sum(s*s for s in pca_all['singular_values']))
        # Explicit projection of the original gate matrix, not regression of g.
        bg = wg @ a.T
        controls[f'global_lowrank_{rank}'] = dict(kind='global_lowrank', A=a.float(), B=bg.float(),
            metadata=dict(PCA=basis_meta, target='native pre-SiLU projection W_gate x',
                          form='SiLU(B A x)', initialization='W_gate @ A.T; orthonormal input PCA A',
                          optimal_RRR=False))
        bp, bias, ridge = fit_ridge(x @ a.T, g, ridge_scale, True)
        controls[f'global_postlinear_bias_{rank}'] = dict(kind='global_postlinear_bias',
            A=a.float(), B=bp.float(), bias=bias.float(),
            metadata=dict(PCA=basis_meta, ridge=ridge, target='native post-SiLU g',
                          form='B A x + explicit unpenalized intercept', optimal_RRR=False))
    return controls


@torch.no_grad()
def predict_gate(rows, control):
    """FP32 fixed-state predictions; BF16 deployment arithmetic is a later gate."""
    x, xa, g, ga = (matrix(rows[k], k, torch.float32) for k in ('x', 'xa', 'g', 'ga'))
    kind = control['kind']
    if kind == 'native': return g
    if kind == 'anchor_only': return ga
    A, B = control['A'].float(), control['B'].float()
    if A.device.type != 'cpu' or B.device.type != 'cpu':
        raise ValueError('Fixed-state evaluator is CPU only')
    if kind in ('anchor_residual', 'exact_residual_positive'):
        base = ga if kind == 'anchor_residual' else g
        return base + F.linear(F.linear(x-xa, A), B)
    value = F.linear(F.linear(x, A), B)
    if kind == 'global_lowrank': return F.silu(value)
    if kind == 'global_postlinear_bias': return value + control['bias'].float()
    raise ValueError(f'Unknown fixed-state kind {kind}')


@torch.no_grad()
def error_metrics(prediction, reference):
    p, r = matrix(prediction, 'prediction'), matrix(reference, 'reference')
    if p.shape != r.shape: raise ValueError('Metric shapes differ')
    err2 = (p-r).square()
    ref2 = r.square()
    denominator = max(float(ref2.sum()), 1e-30)
    return dict(squared_error_sum=float(err2.sum()), reference_squared_norm=float(ref2.sum()),
                relative_l2=(float(err2.sum())/denominator)**.5,
                RMSE=float(err2.mean().sqrt()), max_abs=float((p-r).abs().max()),
                row_relative_l2=(err2.sum(1)/ref2.sum(1).clamp_min(1e-30)).sqrt().tolist(),
                row_reference_norm=ref2.sum(1).sqrt().tolist(),
                rows=p.shape[0], width=p.shape[1])


@torch.no_grad()
def evaluate_controls(rows, controls, down_weight):
    """Full FP32 FFN readout, not a gate-cosine proxy or an 8B rollout.

    Native BF16 y is preserved as a second reference. FP32 reconstruction's gap
    to it includes product/readout arithmetic and possibly shape differences;
    report it directly and never subtract it from approximation errors.
    """
    native_g = matrix(rows['g'], 'native gate', torch.float32)
    u = matrix(rows['u'], 'native up', torch.float32)
    native_bf16_y = matrix(rows['y'], 'captured native output', torch.float32)
    down = matrix(down_weight, 'native down weight', torch.float32)
    if native_g.shape != u.shape or down.shape != (native_bf16_y.shape[1], u.shape[1]):
        raise ValueError('Native output/readout dimensions disagree')
    native_fp32_y = F.linear(native_g*u, down)
    report = dict(scope='offline fixed-state CPU FP32 complete FFN output; not native generation or deployment timing',
        rows=native_g.shape[0], native_FP32_vs_captured_BF16=error_metrics(native_fp32_y, native_bf16_y),
        subtraction_of_numerical_gap=False, controls={})
    for name, control in controls.items():
        gate = predict_gate(rows, control)
        output = F.linear(gate*u, down)
        report['controls'][name] = dict(kind=control['kind'],
            gate_vs_native=error_metrics(gate, native_g),
            FFN_vs_native_FP32=error_metrics(output, native_fp32_y),
            FFN_vs_captured_native_BF16=error_metrics(output, native_bf16_y))
    return report
