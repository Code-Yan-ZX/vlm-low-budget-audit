"""Fixed four-state router screen using completed historical fit/dev only."""

from pathlib import Path
import json
import numpy as np
import torch

from scripts.rres_keep_where.runner import BASELINE
from scripts.rres_keep_where.selector import Extractor
from scripts.rres_local_reachability.diagnostic import ACTION_RUN, completed_db
from scripts.rres_local_reachability.strong_default import ARMS, read_fit_dev, score_split
from scripts.rres_local_reachability.pairwise_logistic import candidates, model_fit, action_stats
from scripts.rres_local_reachability.pairwise_full_context import augment
from scripts.rres_patch_alignment.report import paired
from scripts.rres_repair.common import ROOT, read, save, sha

PROTOCOL = ROOT / 'docs/rres_joint_state_routing_cpu_20261127.md'
OUT = ROOT / 'Qwen_vl/outputs/rres_local_reachability/joint_state_cpu_20261127'
SOURCE = Path(__file__)


def collect(x, delta, valid, base):
    ref = np.broadcast_to(base[:, None], delta.shape)
    actual = ref + delta
    isbinary = lambda z: np.isclose(z, 0, atol=1e-8) | np.isclose(z, 1, atol=1e-8)
    use = valid.copy()
    use[:, -1] = False
    use &= isbinary(ref) & isbinary(actual)
    counts = use.sum(axis=1)
    ii, jj = np.where(use)
    if not len(ii):
        raise ValueError('No binary label pairs')
    labels = np.rint(ref[ii, jj]).astype(int) * 2 + np.rint(actual[ii, jj]).astype(int)
    weights = 1. / counts[ii]
    return x[ii, jj], labels, weights, ii, jj, use


def train(x, labels, weights):
    torch.set_num_threads(1)
    scale = np.sqrt(np.average(x*x, weights=weights, axis=0))
    scale[scale < 1e-8] = 1.
    z = torch.tensor(x/scale, dtype=torch.float64)
    target = torch.tensor(labels, dtype=torch.long)
    weight = torch.tensor(weights / weights.sum(), dtype=torch.float64)
    w = torch.nn.Parameter(torch.zeros((x.shape[1], 4), dtype=torch.float64))
    bias = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    optim = torch.optim.LBFGS([w, bias], lr=1., max_iter=300, tolerance_grad=1e-9,
                              tolerance_change=1e-14, line_search_fn='strong_wolfe')
    calls = [0]
    def closure():
        optim.zero_grad()
        losses = torch.nn.functional.cross_entropy(z @ w + bias, target, reduction='none')
        loss = (weight * losses).sum() + 0.25 / 2 * (w*w).sum()
        loss.backward()
        calls[0] += 1
        return loss
    optim.step(closure)
    loss = closure()
    grad = max(float(w.grad.abs().max()), float(bias.grad.abs().max()))
    if not np.isfinite(float(loss)) or grad > 1e-5:
        raise ValueError(f'Incomplete convergence: loss={loss}, max_grad={grad}')
    return (w.detach().numpy()/scale[:, None], bias.detach().numpy(),
            {'loss':float(loss), 'gradient_max_abs':grad, 'closure_calls':calls[0],
             'scale':scale.tolist()})


def decision(rows, x, y, valid, k, w, bias):
    logits = x @ w + bias
    logits -= logits.max(axis=2, keepdims=True)
    probs = np.exp(logits); probs /= probs.sum(axis=2, keepdims=True)
    utility = probs[:, :, 1] - probs[:, :, 2]  # 01=benefit, 10=harm
    utility[~valid] = -np.inf
    utility[:, -1] = -np.inf
    first = np.argmax(utility, axis=1)
    ii = np.arange(len(x))
    chosen = np.where(utility[ii, first] > 0, first, x.shape[1]-1)
    delta = y[ii, chosen]
    return chosen, delta, {'switched':int(np.sum(chosen != x.shape[1]-1)),
        'chosen_counts':{name:int(np.sum(chosen == i)) for i, name in enumerate((*ARMS, BASELINE))},
        'gains':int(np.sum(delta > 1e-12)), 'losses':int(np.sum(delta < -1e-12)),
        'ties':int(np.sum(np.abs(delta) <= 1e-12)),
        'mean_k':float(k[ii, chosen].mean()), 'strong_mean_k':float(rows['strong_k'].mean()),
        'quality':paired(rows['scores'] + delta, rows['scores'])}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    phash = sha(PROTOCOL)
    manifest_path = ACTION_RUN / 'data/manifest.json'
    label_path = ACTION_RUN / 'data/fit_dev_targets_private.json'
    actions_path = ACTION_RUN / 'fit_dev_scores.json'
    manifest = read(manifest_path)
    extractor = Extractor()
    with completed_db(ACTION_RUN, 'inference_complete') as (db, _):
        scored = read_fit_dev(db, label_path, actions_path)
        fit, dev = [score_split(db, role, scored, [i for i in manifest['items'] if i['role'] == role], extractor)
                    for role in ('fit', 'dev')]
        xf, yf, vf, _ = candidates(fit)
        xd, yd, vd, kd = candidates(dev)
        af, names = augment(xf); ad, names2 = augment(xd)
        assert names == names2
        train_x, train_y, weights, owners, _, mask = collect(af, yf, vf, fit['scores'])
        w, bias, info = train(train_x, train_y, weights)
        chosen, delta, results = decision(dev, ad, yd, vd, kd, w, bias)
        pw, pmeta = model_fit(af, yf, vf)
        pair = action_stats(dev, ad, yd, vd, kd, pw)
        scores = np.where(vd, ad @ pw, -np.inf)
        j = np.argmax(scores[:,:-1], axis=1)
        ix = np.arange(len(ad)); pchosen = np.where(scores[ix,j] > scores[:,-1], j, scores.shape[1]-1)
        pdelta = yd[ix,pchosen]
        classes = np.bincount(train_y, minlength=4)
        selected = [{'id':str(dev['ids'][i]), 'chosen':int(chosen[i]), 'delta':float(delta[i]),
                     'pair_chosen':int(pchosen[i]), 'pair_delta':float(pdelta[i])} for i in range(len(chosen))]
    sources = [PROTOCOL, SOURCE, manifest_path, label_path, actions_path, ACTION_RUN/'requests.sqlite',
               ROOT/'Qwen_vl/scripts/rres_local_reachability/pairwise_full_context.py',
               ROOT/'Qwen_vl/scripts/rres_local_reachability/pairwise_logistic.py',
               ROOT/'Qwen_vl/scripts/rres_local_reachability/strong_default.py']
    out = {'protocol_sha256':phash, 'source_hashes':{str(p):sha(p) for p in sources},
           'scope':'existing exposed fit/dev only; no active confirmation or GPU',
           'feature_names_full_image':names, 'fit_parents':len(fit['ids']), 'fit_binary_parents':int(len(np.unique(owners))),
           'fit_binary_pairs':int(len(train_y)), 'fit_eligible_candidate_pairs':int(vf[:,:-1].sum()),
           'fit_state_counts_00_01_10_11':classes.tolist(), 'model':info|{'weights':w.tolist(), 'bias':bias.tolist()},
           'joint_dev':results, 'pairwise_dev':pair,
           'joint_vs_pairwise':paired(dev['scores']+delta, dev['scores']+pdelta),
           'historical_test_read':False, 'new_gpu_calls':0, 'latency':'not measured', 'rows':selected}
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT/'summary.json', out)
    print(json.dumps({k:out[k] for k in ('fit_binary_parents','fit_binary_pairs','fit_eligible_candidate_pairs',
          'fit_state_counts_00_01_10_11','joint_dev','pairwise_dev','joint_vs_pairwise')},indent=2))


if __name__ == '__main__':
    main()
