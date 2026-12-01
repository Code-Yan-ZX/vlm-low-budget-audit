"""Fixed full-image action/context interactions on historical fit/dev QA only."""

from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from scripts.rres_keep_where.selector import Extractor, FEATURE_NAMES
from scripts.rres_local_reachability.diagnostic import ACTION_RUN, completed_db
from scripts.rres_local_reachability.strong_default import read_fit_dev, score_split
from scripts.rres_local_reachability.pairwise_logistic import candidates, model_fit, action_stats, ranking_stats
from scripts.rres_repair.common import ROOT, read, save, sha

PROTOCOL = ROOT / 'docs/rres_pairwise_full_context_cpu_20261127.md'
OUT = ROOT / 'Qwen_vl/outputs/rres_local_reachability/pairwise_full_context_cpu_20261127'


def augment(x):
    names = list(FEATURE_NAMES)
    selected = [i for i, name in enumerate(names) if name in ('source_log_pixels', 'source_log_aspect')
                or name in ('text_readout', 'numeric_field', 'short_text_field', 'log_question_length',
                            'appearance_question', 'quantity_question', 'relational_question',
                            'character_question', 'yes_no_question', 'one_named_color')
                or name.startswith('image_')]
    assert len(selected) == 22, (len(selected), [names[i] for i in selected])
    t, strong = x[:, :, -2:-1], x[:, :, -1:]
    return np.concatenate([x, t * x[:, :, selected], strong * x[:, :, selected]], axis=2), [names[i] for i in selected]


def run(output):
    if output.exists():
        raise FileExistsError(output)
    protocol_hash = sha(PROTOCOL)
    manifest_path = ACTION_RUN / 'data/manifest.json'
    labels = ACTION_RUN / 'data/fit_dev_targets_private.json'
    actions = ACTION_RUN / 'fit_dev_scores.json'
    manifest = read(manifest_path)
    extractor = Extractor()
    with completed_db(ACTION_RUN, 'inference_complete') as (db, _):
        scored = read_fit_dev(db, labels, actions)
        fit, dev = [score_split(db, role, scored, [i for i in manifest['items'] if i['role'] == role], extractor)
                    for role in ('fit', 'dev')]
        xf, yf, vf, _ = candidates(fit)
        xd, yd, vd, kd = candidates(dev)
        af, selected = augment(xf)
        ad, selected_dev = augment(xd)
        assert selected == selected_dev
        assert np.all(af[:, :-2, -44:] == 0) and np.all(ad[:, :-2, -44:] == 0)
        old_w, old_meta = model_fit(xf, yf, vf)
        new_w, new_meta = model_fit(af, yf, vf)
        old = action_stats(dev, xd, yd, vd, kd, old_w)
        result = action_stats(dev, ad, yd, vd, kd, new_w)
        old_scores = np.where(vd, xd @ old_w, -np.inf)
        new_scores = np.where(vd, ad @ new_w, -np.inf)
        hi = dev['actions'] == 'uniform118'
        assert np.ptp((old_scores[:, -2] - old_scores[:, -1])[hi]) < 1e-10
        diff = (new_scores[:, -2] - new_scores[:, -1])[hi]
        result['full_image_preference_positive_count_high'] = int(np.sum(diff > 0))
        result['full_image_preference_nonpositive_count_high'] = int(np.sum(diff <= 0))
        result['full_image_preference_high_range'] = [float(diff.min()), float(diff.max())]
        result['high_route_count'] = int(hi.sum())
        result['ranking'] = ranking_stats(ad, yd, vd, new_w)
    sources = [PROTOCOL, Path(__file__), manifest_path, labels, actions, ACTION_RUN / 'requests.sqlite',
               ROOT / 'Qwen_vl/scripts/rres_local_reachability/pairwise_logistic.py',
               ROOT / 'Qwen_vl/scripts/rres_local_reachability/strong_default.py']
    receipt = {'protocol_sha256': protocol_hash, 'source_hashes': {str(p): sha(p) for p in sources},
               'feature_names': selected, 'fit_count': len(fit['ids']), 'dev_count': len(dev['ids']),
               'old_model': old_meta | {'weights': old_w.tolist(), 'dev': old},
               'new_model': new_meta | {'weights': new_w.tolist(), 'dev': result},
               'scope': 'exposed historical fit/dev; no active confirmation; no GPU or actual local latency'}
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'summary.json', receipt)
    print(json.dumps({'old_dev': old, 'new_dev': result}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    run(parser.parse_args().output.resolve())
