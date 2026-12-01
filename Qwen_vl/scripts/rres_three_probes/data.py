"""Prepare fixed, nonoverlapping TextVQA and ChartQA panels without a model."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from scripts.rres_field_distill.data import COLORS, TEXT, parent_row, persist, source_payloads, text_candidates
from scripts.rres_repair.common import OLD_RUN, read, save, sha
from scripts.rres_repair.prepare import image_metadata, load_history

from .protocol import CONFIG, MECH_STRATA, OUTPUTS, RUN, expected, order, rank, read_roster


ABC = OUTPUTS / 'rres_resolution_abc/run_20261122'
FIELD = OUTPUTS / 'rres_field_distill/run_20261122/data/manifest.json'


def build(run):
    folder = run / 'data'
    path = folder / 'manifest.json'
    if path.exists():
        read_roster(run)
        return
    shards = sorted(TEXT.glob('train-*.parquet'))
    if len(shards) != 20:
        raise ValueError('Expected all 20 pinned TextVQA training shards')
    groups = text_candidates(shards)
    rows = [min(candidates, key=lambda r: rank('question', r['question_id'])) for candidates in groups.values()]
    rows.sort(key=lambda row: rank('text/parent', row['image_id']))
    history, audit = load_history(OUTPUTS, [run])
    if not any(row['path'] == str(FIELD) for row in audit['files']):
        raise ValueError('Prior field-distillation rosters were not audited')
    print(f'Historical identities resolved: {history.summary()}', flush=True)
    used_rgb, used_encoded = set(), set()
    skipped = Counter()
    text = []
    for start in range(0, len(rows), 192):
        candidates = rows[start:start+192]
        payloads = source_payloads(candidates)
        for source in candidates:
            key = source['source_parquet'], source['source_row']
            payload = payloads[key]
            metadata = image_metadata(payload)
            row = parent_row(source)
            if history.matches(row | metadata):
                skipped['history'] += 1
            elif metadata['pixel_sha256'] in used_rgb or metadata['image_sha256'] in used_encoded:
                skipped['duplicate'] += 1
            else:
                used_rgb.add(metadata['pixel_sha256'])
                used_encoded.add(metadata['image_sha256'])
                text.append(persist(folder, row | {'role': 'text', 'source_wh': metadata['image_size']},
                                    payload, metadata))
            if len(text) == CONFIG['text']:
                break
        if len(text) == CONFIG['text']:
            break

    chart_source = OLD_RUN / 'data/manifest.json'
    target_source = OLD_RUN / 'data/targets_private.json'
    abc_roster = ABC / 'data/manifest.json'
    abc_results = ABC / 'analysis_v2/scores.jsonl'
    native = read(chart_source)['items']
    labels = read(target_source)['targets']
    charts = []
    for row in native:
        if row['dataset'] != 'ChartQA_TEST':
            continue
        target = labels[row['id']]
        with Image.open(row['image_path']) as im:
            size = list(im.size)
        split = target['source_annotation_fields']['split']
        charts.append(row | {'answers': target['answers'], 'source_wh': size,
                             'chart_human_color': split == 'test_human' and bool(COLORS.search(row['question'])),
                             'chart_split': split})
    if len(charts) != 2500 or sum(row['chart_human_color'] for row in charts) != 232:
        raise ValueError('Official ChartQA dataset changed')
    charts.sort(key=lambda row: rank('chart/random', row['id']))
    chart = [row | {'role': 'chart'} for row in charts[:CONFIG['chart']]]
    chart_color = [row | {'role': 'chart_color'} for row in charts[CONFIG['chart']:] if row['chart_human_color']]

    previous = {row['id']: row for row in read(abc_roster)['items']}
    pools = {name: [] for name in MECH_STRATA}
    with abc_results.open() as source:
        for row in map(json.loads, source):
            a, b, c = (row['arms'][arm]['score'] for arm in ('A', 'B', 'C'))
            if row['group'] == 'high_only' and a == 0 and b == 1:
                pools['up_recover'].append(row['id'])
            elif row['group'] == 'high_only' and a == b == 0 and c == 1:
                pools['source_only'].append(row['id'])
            elif row['group'] == 'low_only':
                pools['reverse'].append(row['id'])
    mechanism, used_parents = [], set()
    for stratum in MECH_STRATA:
        selected = 0
        for uid in order(pools[stratum], stratum):
            row = previous[uid]
            if row['parent'] in used_parents:
                continue
            used_parents.add(row['parent'])
            mechanism.append(row | {'role': 'mechanism', 'stratum': stratum, 'answers': labels[uid]['answers']})
            selected += 1
            if selected == CONFIG['mechanism_each']:
                break

    def timing_for(rows, role):
        parents = {}
        for row in sorted(rows, key=lambda row: rank('timing/' + role, row['id'])):
            parents.setdefault(row['parent'], row['id'])
        return list(parents.values())[:CONFIG['timing_per_domain']]

    text_timing = timing_for(text, 'text')
    manifest = {'text': text, 'chart': chart, 'chart_color': chart_color, 'mechanism': mechanism,
                'timing': text_timing + timing_for(chart, 'chart'), 'up_timing': text_timing[:CONFIG['up_timing_parents']],
                'up_new': order((r['id'] for r in text), 'text/up2')[:36]}
    save(folder / 'preparation_audit.json', {'counts': {key: len(rows) for key, rows in manifest.items()},
                                             'previous': {str(p): sha(p) for p in (chart_source, target_source, abc_roster, abc_results)},
                                             'source_shards': [{'path': str(p), 'sha256': sha(p)} for p in shards],
                                             'text_source_parents': len(groups), 'history': audit,
                                             'excluded': dict(skipped), 'mechanism_pool_counts': {k: len(v) for k,v in pools.items()},
                                             'expected': expected(manifest)})
    save(path, manifest)
    read_roster(run)
    print(expected(manifest), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    build(parser.parse_args().run.resolve())
