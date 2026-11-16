"""Raw-only exploratory parent contrasts; no model, Torch or new inference.

Enumerate the exact stratified parent-bootstrap distribution for the six
exposed dev parents (two per domain). These intervals describe resampling of
this tiny exploration panel, not independent validation or population bounds.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (index - lower) * (values[upper] - values[lower])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    run, out = Path(args.run).resolve(), Path(args.output).resolve()
    if out.exists():
        raise FileExistsError('Use a new output directory; preserve old analyses')
    result = json.loads((run / 'result.json').read_text())
    protocol = json.loads((run / 'protocol.json').read_text())
    assert result['state'] == 'complete' and result['total_qa_calls'] == 82
    items = [i for i in protocol['items'] if i['role'] == 'dev']
    domains = sorted({i['dataset'] for i in items})
    groups = [[i for i in items if i['dataset'] == domain] for domain in domains]
    assert len(groups) == 3 and all(len(g) == 2 for g in groups)
    assert len({i['parent_id'] for i in items}) == 6
    rows, sources = {}, {str(run / 'protocol.json'): digest(run / 'protocol.json')}
    for arm in protocol['qa_arms']:
        rows[arm] = {}
        for item in items:
            path = run / 'predictions/dev_exploratory' / arm / (item['item_id'] + '.json')
            row = json.loads(path.read_text())
            assert row['parent_id'] == item['parent_id'] and row['arm'] == arm
            rows[arm][item['item_id']] = row
            sources[str(path)] = digest(path)
    comparisons = [(arm, 'full') for arm in protocol['qa_arms'] if arm != 'full']
    comparisons += [('local32', arm) for arm in ('anchor_only', 'whole_ffn_reuse', 'global32', 'global412')]
    # Each domain has four equally likely ordered resamples of two parents.
    draws = list(itertools.product(*[
        list(itertools.product([i['item_id'] for i in g], repeat=2)) for g in groups
    ]))
    assert len(draws) == 64
    contrasts = []
    for arm, reference in comparisons:
        deltas = {i['item_id']: rows[arm][i['item_id']]['score'] - rows[reference][i['item_id']]['score'] for i in items}
        observed = sum(deltas.values()) / 6
        bootstrap = [sum(deltas[key] for domain in draw for key in domain) / 6 for draw in draws]
        contrasts.append(dict(arm=arm, reference=reference, mean_delta=observed,
            repairs=sum(v > 0 for v in deltas.values()), breaks=sum(v < 0 for v in deltas.values()),
            percentile_95=[quantile(bootstrap, .025), quantile(bootstrap, .975)],
            bootstrap_values=bootstrap, per_parent_delta=deltas))
    # Joint enumeration preserves pairing across all 14 reported contrasts.
    radii = [max(abs(c['bootstrap_values'][j] - c['mean_delta']) for c in contrasts) for j in range(64)]
    radius = quantile(radii, .95)
    for c in contrasts:
        c['simultaneous_centered_95_band'] = [max(-1., c['mean_delta'] - radius), min(1., c['mean_delta'] + radius)]
    table = []
    for arm, by_id in rows.items():
        values = list(by_id.values())
        table.append(dict(arm=arm, score=sum(v['score'] for v in values)/6,
            fresh_exploratory_request_ms=sum(v['request_to_generation_ready_ms'] for v in values)/6,
            prefill_ms=sum(v['stages_ms']['prefill'] for v in values)/6,
            decode_ms=sum(v['stages_ms']['decode'] for v in values)/6,
            per_parent=[dict(item_id=i['item_id'], parent_id=i['parent_id'], score=by_id[i['item_id']]['score'],
                text=by_id[i['item_id']]['text']) for i in items]))
    report = dict(state='complete_raw_only_analysis', independent_parents=6,
        source_files_sha256=sources, analyst_sha256=digest(Path(__file__)), table=table,
        comparisons=contrasts, exact_ordered_resamples=64, joint_family_size=len(contrasts), joint_radius=radius,
        interpretation='All six images repeatedly exposed; tiny empirical bootstrap cannot establish population coverage, new-method novelty, generalization or efficiency. No new inference. All contrasts disclosed; no selection of best seed or layer.',
        cost_scope='Fresh warm-model requests include preparation/encoder/layout/prefill/decode. Preprocess/vision/layout not individually timed in this run. Factors/model already resident; loading is in worker process cost. Graphics-contended, fixed arm order, natural output lengths; no formal latency or speed-ratio claim.',
        process_wall_seconds=time.perf_counter()-started)
    out.mkdir(parents=True)
    (out/'summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    lines = ['# Shared-gate exploration: complete raw-only summary', '',
        'Six repeatedly exposed parents; no confirmation. Costs are contended warm-model exploration only.', '',
        '|Arm|Score %|Fresh request ms|Prefill ms|Decode ms|', '|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"|{r['arm']}|{100*r['score']:.3f}|{r['fresh_exploratory_request_ms']:.1f}|{r['prefill_ms']:.1f}|{r['decode_ms']:.1f}|")
    lines += ['', '|Candidate − reference|Effect pp|95% empirical percentile|Joint centered band|Repair / break|', '|---|---:|---:|---:|---:|']
    for c in contrasts:
        pair=lambda xs: '['+', '.join(f'{100*v:+.2f}' for v in xs)+']'
        lines.append(f"|{c['arm']} − {c['reference']}|{100*c['mean_delta']:+.2f}|{pair(c['percentile_95'])}|{pair(c['simultaneous_centered_95_band'])}|{c['repairs']} / {c['breaks']}|")
    lines += ['', report['interpretation'], '', report['cost_scope'], '']
    (out/'summary.md').write_text('\n'.join(lines))
    print(json.dumps(dict(state=report['state'], contrasts=len(contrasts), exact_resamples=64,
        joint_radius=radius, process_wall_seconds=report['process_wall_seconds'])))


if __name__ == '__main__':
    main()
