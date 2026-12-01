"""Analyze the abstention-vs-action-ranking ceiling in a completed response cube."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path('/media/disk2/YZX/research/EADP')
SOURCE = ROOT / 'Qwen_vl/outputs/rres_local_reachability/case_audit_cpu_20261127/rows.json'
PROTOCOL = ROOT / 'docs/rres_when_where_bound_cpu_20261127.md'
OUTPUT = ROOT / 'Qwen_vl/outputs/rres_local_reachability/when_where_bound_cpu_20261127'
ARMS = ('nw', 'ne', 'sw', 'se', 'center')
EPS = 1e-9

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def auc(scores, positives, negatives):
    pos, neg = scores[positives], scores[negatives]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(np.mean((pos[:, None] > neg[None, :]) + .5*(pos[:, None] == neg[None, :])))

def main():
    rows = json.loads(SOURCE.read_text())
    assert len(rows) == len({r['parent'] for r in rows}) == 256
    assert len({r['id'] for r in rows}) == 256
    outcome = np.asarray([[r['per_action'][a]['score'] for a in ARMS] for r in rows], dtype=np.float64)
    baseline = np.asarray([r['strong_score'] for r in rows], dtype=np.float64)
    thumb = np.asarray([r['thumbnail_score'] for r in rows], dtype=np.float64)
    predicted = np.asarray([[r['locked_predicted_deltas_vs_thumbnail'][a] for a in ARMS] for r in rows])
    # Preserve the rank already stored by the completed study, including its tie handling.
    top = np.asarray([ARMS.index(r['rank_only_arm']) for r in rows])
    assert all(np.isclose(predicted[i, top[i]], predicted[i].max(), atol=1e-12, rtol=0)
               for i in range(len(rows)))
    delta = outcome - baseline[:, None]
    chosen_delta = delta[np.arange(len(rows)), top]
    any_gain = np.any(delta > EPS, axis=1)
    top_gain = chosen_delta > EPS
    top_harm = chosen_delta < -EPS
    assert any_gain.sum() == 28 and top_gain.sum() == 16
    assert all(r['per_action'][a]['visual_k'] <= r['strong_tokens'] for r in rows for a in ARMS)
    vectors = {
        'forced_top': chosen_delta,
        'oracle_gate_top': np.maximum(0, chosen_delta),
        'oracle_gate_random_one': np.maximum(0, delta).mean(axis=1),
        'oracle_five': np.maximum(0, delta.max(axis=1)),
        'oracle_five_plus_thumb': np.maximum.reduce([np.zeros(len(rows)), delta.max(axis=1), thumb-baseline]),
    }
    rng = np.random.default_rng(271127)
    indices = rng.integers(0, len(rows), size=(20000, len(rows)))
    def summarize(v):
        return {'mean_pp': float(v.mean()*100), 'ci95_pp': (np.quantile(v[indices].mean(axis=1), [.025,.975])*100).tolist()}
    checks = {name: summarize(v) for name,v in vectors.items()}
    checks['oracle_gate_top_minus_random'] = summarize(vectors['oracle_gate_top'] - vectors['oracle_gate_random_one'])
    checks['oracle_five_minus_oracle_gate_top'] = summarize(vectors['oracle_five'] - vectors['oracle_gate_top'])
    max_pred = predicted.max(axis=1)
    result = {'description': 'historical exposed action cube; all oracle gate results are not deployable',
              'source_sha256': sha(SOURCE), 'protocol_sha256': sha(PROTOCOL), 'script_sha256': sha(Path(__file__)),
              'n_parents': len(rows), 'n_any_gain': int(any_gain.sum()), 'n_top_gain': int(top_gain.sum()),
              'n_top_harm': int(top_harm.sum()), 'n_top_tie': int(len(rows)-top_gain.sum()-top_harm.sum()),
              'top_gain_given_any_gain': float((top_gain & any_gain).sum()/any_gain.sum()),
              'auc_highest_prediction_gain_vs_non_gain': auc(max_pred, top_gain, ~top_gain),
              'auc_highest_prediction_gain_vs_harm': auc(max_pred, top_gain, top_harm),
              'strong_mean_percent': float(baseline.mean()*100), 'delta_vs_strong': checks,
              'bootstrap': {'n':20000, 'seed':271127, 'unit':'parent', 'percentiles':[2.5,97.5]},
              'no_new_qa_no_gpu': True, 'active_confirmation_answers_accessed': False}
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
