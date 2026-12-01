"""Fixed one-model pairwise CPU screen on completed Keep-Where fit/dev only."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from scripts.rres_keep_where.runner import BASELINE
from scripts.rres_keep_where.selector import Extractor, FEATURE_NAMES
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha
from scripts.rres_local_reachability.diagnostic import ACTION_RUN, completed_db
from scripts.rres_local_reachability.strong_default import ARMS, fit_rows, predict, read_fit_dev, score_split

DEFAULT = ROOT / 'Qwen_vl/outputs/rres_local_reachability/pairwise_logistic_cpu_20261127'
PROTOCOL = ROOT / 'docs/rres_pairwise_logistic_cpu_20261127.md'
LAMBDA = .25


def candidates(rows):
    old = rows['features']
    n, k, _ = old.shape
    # Existing thumbnail flag is kept; the new strong flag is only a candidate type.
    x = np.concatenate([old, np.zeros((n, k, 1))], axis=2)
    base = np.zeros((n, 1, old.shape[2] + 1))
    base[:, 0, :len(FEATURE_NAMES)] = old[:, -1, :len(FEATURE_NAMES)]
    base[:, 0, -1] = 1.
    return (np.concatenate([x, base], axis=1),
            np.concatenate([rows['effect'], np.zeros((n, 1))], axis=1),
            np.concatenate([rows['valid'], np.ones((n, 1), dtype=bool)], axis=1),
            np.concatenate([rows['candidate_k'], rows['strong_k'][:, None]], axis=1))


def comparisons(x, y, valid):
    dx, labels, weights, owners = [], [], [], []
    for i in range(len(x)):
        indices = np.flatnonzero(valid[i]); pairs = []
        for a_i, a in enumerate(indices):
            for b in indices[a_i+1:]:
                delta = y[i, a] - y[i, b]
                if abs(delta) > 1e-12:
                    pairs.append((x[i, a] - x[i, b], np.sign(delta), abs(delta)))
        total = sum(p[2] for p in pairs)
        for diff, label, magnitude in pairs:
            dx.append(diff); labels.append(label); weights.append(magnitude / total); owners.append(i)
    if not dx:
        raise ValueError('No non-tied training comparisons')
    return np.stack(dx), np.array(labels), np.array(weights), np.array(owners)


def model_fit(x, y, valid):
    dx, labels, weights, owners = comparisons(x, y, valid)
    nparents = len(np.unique(owners))
    variance = np.average(dx * dx, weights=weights, axis=0)
    scale = np.where(variance > 1e-16, np.sqrt(variance), 1.)
    z = dx / scale
    def objective(w):
        margin = labels * (z @ w)
        loss = np.dot(weights, np.logaddexp(0., -margin)) / nparents + LAMBDA / 2 * np.dot(w, w)
        p = 1. / (1. + np.exp(np.clip(margin, -700., 700.)))
        grad = -(z.T @ (weights * labels * p)) / nparents + LAMBDA * w
        hessian = (z.T @ ((weights * p * (1. - p))[:, None] * z)) / nparents + LAMBDA * np.eye(len(w))
        return float(loss), grad, hessian
    w = np.zeros(x.shape[2])
    for iteration in range(100):
        loss, grad, hessian = objective(w)
        if np.max(np.abs(grad)) < 1e-9:
            break
        step = np.linalg.solve(hessian, grad)
        rate = 1.
        while objective(w - rate * step)[0] > loss - 1e-4 * rate * np.dot(grad, step):
            rate *= .5
            if rate < 2**-30:
                raise RuntimeError('Fixed Newton line search failed')
        w -= rate * step
    loss, grad, _ = objective(w)
    if np.max(np.abs(grad)) >= 1e-9 or not np.isfinite(w).all():
        raise RuntimeError('Fixed model did not converge')
    return w / scale, {'success': True, 'iterations': iteration,
                             'message': 'damped Newton converged', 'objective': loss,
                             'gradient_max_abs': float(np.max(np.abs(grad))),
                             'train_pairs': len(dx), 'train_pair_parents': nparents,
                             'standardization_rms': scale.tolist()}


def ranking_stats(x, y, valid, weights):
    dx, labels, pair_weights, parents = comparisons(x, y, valid)
    pred = dx @ weights
    correct = np.where(pred * labels > 0, 1., np.where(pred * labels == 0, .5, 0.))
    return {'pair_count': int(len(labels)), 'parent_count': int(len(np.unique(parents))),
            'parent_weighted_accuracy': float(np.dot(pair_weights, correct) / len(np.unique(parents)))}


def action_stats(rows, x, y, valid, k, weights):
    scores = np.where(valid, x @ weights, -np.inf)
    best_local = np.argmax(scores[:, :-1], axis=1)
    indices = np.arange(len(x)); switch = scores[indices, best_local] > scores[:, -1]
    chosen = np.where(switch, best_local, scores.shape[1]-1)
    delta = y[indices, chosen]
    counts = {name: int((chosen == i).sum()) for i, name in enumerate((*ARMS, BASELINE))}
    return {'switched': int(switch.sum()), 'chosen_counts': counts,
            'gains': int((delta > 1e-12).sum()), 'losses': int((delta < -1e-12).sum()),
            'ties': int((np.abs(delta) <= 1e-12).sum()),
            'mean_k': float(k[indices, chosen].mean()), 'strong_mean_k': float(rows['strong_k'].mean()),
            'quality': paired(rows['scores'] + delta, rows['scores'])}


def run(out):
    if out.exists():
        raise FileExistsError(f'Preserving prior output: {out}')
    if not PROTOCOL.is_file():
        raise FileNotFoundError('Fixed protocol must exist before reading outcomes')
    protocol_sha = sha(PROTOCOL)
    manifest_path = ACTION_RUN / 'data/manifest.json'
    labels_path = ACTION_RUN / 'data/fit_dev_targets_private.json'
    actions_path = ACTION_RUN / 'fit_dev_scores.json'
    manifest = read(manifest_path)
    extractor = Extractor()
    with completed_db(ACTION_RUN, 'inference_complete') as (db, _):
        scored = read_fit_dev(db, labels_path, actions_path)
        fit, dev = [score_split(db, role, scored,
                               [i for i in manifest['items'] if i['role'] == role], extractor)
                    for role in ('fit', 'dev')]
        xf, yf, vf, kf = candidates(fit)
        xd, yd, vd, kd = candidates(dev)
        w, metadata = model_fit(xf, yf, vf)
        actual = action_stats(dev, xd, yd, vd, kd, w)
        rank = ranking_stats(xd, yd, vd, w)
        ridge = predict(dev, fit_rows(fit))
        chosen = np.argmax(ridge, axis=1); ix = np.arange(len(chosen))
        signed = dev['effect'][ix, chosen]
        ridge_no_abstain = {'gains': int((signed > 1e-12).sum()),
                            'losses': int((signed < -1e-12).sum()),
                            'ties': int((np.abs(signed) <= 1e-12).sum()),
                            'quality': paired(dev['scores'] + signed, dev['scores'])}
    sources = [PROTOCOL, manifest_path, labels_path, actions_path, ACTION_RUN / 'requests.sqlite',
               ROOT / 'Qwen_vl/scripts/rres_local_reachability/strong_default.py', Path(__file__)]
    result = {'source_scope': 'historical fit/dev only, no active confirmation', 'protocol_sha256': protocol_sha,
              'source_hashes': {str(p): sha(p) for p in sources}, 'fit_parents': len(fit['ids']),
              'dev_parents': len(dev['ids']), 'model': metadata | {'weights': w.tolist(), 'l2': LAMBDA},
              'developer_action_quality': actual, 'developer_ranking': rank,
              'ridge_first_no_abstain': ridge_no_abstain,
              'strong_unchanged_score': float(dev['scores'].mean()),
              'historical_test_read': False, 'new_gpu_calls': 0,
              'latency_scope': 'pre-existing features only, no actual Qwen or local-canvas timing'}
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, default=DEFAULT)
    r = run(p.parse_args().output.resolve())
    print(json.dumps({k: r[k] for k in ('developer_action_quality', 'developer_ranking',
                                       'ridge_first_no_abstain', 'strong_unchanged_score')}, indent=2))
