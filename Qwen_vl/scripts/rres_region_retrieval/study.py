"""Fixed comparison, target construction and closed-form selector fitting."""

import hashlib

import numpy as np


ARMS = ('rres', 'uniform', 'uniform_plus', 'random_hr', 'semantic_hr', 'semantic_lr',
        'gain_hr', 'pixel_hr', 'pixel_lr', 'pixel_gate')
NO_SELECT = ('rres', 'uniform', 'uniform_plus', 'random_hr')
FIT_BOXES = 4
RIDGE = 10.0
NATURAL_CAP = 2048
TIMING_CAP = 16
TIMING_REPEATS = 3


def order(identity, values, domain):
    return sorted(values, key=lambda value: hashlib.sha256(
        f'rres-region-20261120:{domain}:{identity}:{value}'.encode()).digest())


def fit_candidates(item, geometry):
    return sorted(order(item['id'], range(len(geometry['boxes'])), 'fit-box')[:FIT_BOXES])


def score(item, target, result):
    from scripts.hawk_full.analyze_full import score_prediction

    dataset = item['dataset']
    metric = 'TextVQA_VAL' if dataset == 'TextVQA_TRAIN' else dataset
    return score_prediction(metric, result['text'], target)['raw_score']


def fit(rows):
    features = np.asarray([row['features'] for row in rows], dtype=np.float64)
    targets = np.asarray([[row['hr'] - row['rres'], row['hr'] - row['lr']] for row in rows])
    if features.ndim != 2 or not len(features) or not np.isfinite(features).all():
        raise ValueError('Expected a finite candidate feature matrix')
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1e-6)
    x = np.clip((features - mean) / scale, -6., 6.)
    offset = x.mean(axis=0)
    intercept = targets.mean(axis=0)
    x -= offset
    weights = np.linalg.solve(x.T @ x + RIDGE * np.eye(x.shape[1]), x.T @ (targets - intercept))
    return {'mean': mean.tolist(), 'scale': scale.tolist(), 'offset': offset.tolist(),
            'intercept': intercept.tolist(), 'weights': weights.tolist(), 'n': len(rows),
            'labels': ['hr_minus_rres', 'hr_minus_lr'], 'ridge': RIDGE,
            'mean_targets': targets.mean(axis=0).tolist(),
            'positive_targets': (targets > 0).sum(axis=0).tolist(),
            'negative_targets': (targets < 0).sum(axis=0).tolist()}


def predict(extracted, learner):
    x = np.asarray(extracted['features'], dtype=np.float64)
    z = np.clip((x - learner['mean']) / learner['scale'], -6., 6.) - learner['offset']
    predicted = z @ learner['weights'] + learner['intercept']
    if not np.isfinite(predicted).all():
        raise ValueError('Nonfinite predicted region values')
    return predicted


def route(item, geometry, arm, extracted=None, learner=None):
    if arm in ('rres', 'uniform', 'uniform_plus'):
        return {'mode': arm, 'candidate': None}
    if arm == 'random_hr':
        candidate = order(item['id'], range(len(geometry['boxes'])), 'random-box')[0]
        return {'mode': 'hr', 'candidate': candidate}
    semantic = extracted['semantic']
    if (len(semantic) != len(geometry['boxes']) or not np.isfinite(semantic).all() or
            len(extracted['features']) != len(semantic)):
        raise ValueError('Selector candidates do not match the fixed geometry')
    if arm in ('semantic_hr', 'semantic_lr'):
        candidate = max(range(len(semantic)), key=lambda i: (semantic[i], -i))
        return {'mode': arm[-2:], 'candidate': candidate, 'semantic_scores': list(semantic)}
    if arm not in ('gain_hr', 'pixel_hr', 'pixel_lr', 'pixel_gate'):
        raise ValueError(f'Unexpected evaluation arm {arm}')
    values = predict(extracted, learner)
    column = int(arm != 'gain_hr')
    candidate = max(range(len(semantic)), key=lambda i: (values[i, column], semantic[i], -i))
    skip = arm == 'pixel_gate' and (values[candidate, 0] <= 0 or values[candidate, 1] <= 0)
    return {'mode': 'rres' if skip else ('lr' if arm == 'pixel_lr' else 'hr'),
            'candidate': None if skip else candidate, 'ranked_candidate': candidate,
            'semantic_scores': list(semantic), 'predicted_gains': values.tolist()}
