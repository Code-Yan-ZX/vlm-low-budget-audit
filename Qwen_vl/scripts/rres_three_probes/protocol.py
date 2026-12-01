"""Fixed rosters and comparisons for the three R-res experiments."""

import hashlib

from scripts.rres_repair.common import ROOT, read


OUTPUTS = ROOT / 'Qwen_vl/outputs'
RUN = OUTPUTS / 'rres_three_probes/run_20261123'
DOC = ROOT / 'docs/rres_three_probes_prereg_20261123.md'
SEED = 20261123
STOCK = 'stock'
UNIFORMS = ('uniform106', 'uniform112')
PRIMARY = ('fused', 'strokes', 'pos_area')
DEPLOY = (STOCK, *UNIFORMS, 'sharp', 'fused', 'stroke_control', 'strokes',
          'pos_center', 'pos_taper', 'pos_area')
MECHANISM = (STOCK, 'up2', 'sharp', 'fused', 'stroke_control', 'strokes', 'pos_center', 'pos_taper', 'pos_area')
CHART = (STOCK, *PRIMARY)
SCOPES = ('text', 'chart', 'chart_color', 'mechanism')
MECH_STRATA = ('up_recover', 'source_only', 'reverse')
SCOPES_ARMS = {'text': DEPLOY, 'chart': CHART, 'chart_color': CHART, 'mechanism': MECHANISM}
CONFIG = {
    'text': 384, 'chart': 192, 'mechanism_each': 24,
    'timing_per_domain': 12, 'up_timing_parents': 6, 'timing_repeats': 2,
    'qa_cap': 64, 'timing_cap': 16, 'timing_attempts': 3,
    'post_load_seconds': 10000, 'queue_seconds': 3600,
    'text_target_pp': 2., 'chart_margin_pp': -1., 'latency_margin_pct': 5.,
}


def rank(label, identity):
    return hashlib.sha256(f'rres-three-probes/{SEED}/{label}/{identity}'.encode()).digest()


def order(values, label):
    return sorted(values, key=lambda value: rank(label, value))


def read_roster(run):
    m = read(run / 'data/manifest.json')
    roles = {role: [row['id'] for row in m[role]] for role in SCOPES}
    items = {row['id']: row for role in SCOPES for row in m[role]}
    if sum(map(len, roles.values())) != len(items):
        raise ValueError('Duplicate question across experimental roles')
    if len(roles['text']) != CONFIG['text'] or len(roles['chart']) != CONFIG['chart']:
        raise ValueError('Unexpected fresh TextVQA or ChartQA random roster')
    if len({row['parent'] for row in m['text']}) != CONFIG['text']:
        raise ValueError('TextVQA main parents are not independent')
    if {row['stratum'] for row in m['mechanism']} != set(MECH_STRATA) or any(
            sum(row['stratum'] == stratum for row in m['mechanism']) != CONFIG['mechanism_each']
            for stratum in MECH_STRATA):
        raise ValueError('Mechanism panel missing a stratum')
    color = [row for role in ('chart', 'chart_color') for row in m[role] if row['chart_human_color']]
    if len(color) != 232 or any(not row['chart_human_color'] for row in m['chart_color']):
        raise ValueError('ChartQA human-color guard roster changed')
    ids = m['timing']
    if (len(ids) != 2 * CONFIG['timing_per_domain'] or len({items[uid]['parent'] for uid in ids}) != len(ids)
            or not set(ids) <= (set(roles['text']) | set(roles['chart']))):
        raise ValueError('Invalid deployment timing panel')
    if len(m['up_timing']) != CONFIG['up_timing_parents'] or not set(m['up_timing']) <= set(ids):
        raise ValueError('Invalid same-pixel high timing panel')
    if set(m['up_new']) - set(roles['text']) or len(m['up_new']) != 36:
        raise ValueError('Invalid same-pixel high fresh panel')
    return m, items


def expected(m):
    qa = sum(len(m[role]) * len(SCOPES_ARMS[role]) for role in SCOPES) + len(m['up_new'])
    timing = CONFIG['timing_repeats'] * (len(m['timing']) * len(DEPLOY) + len(m['up_timing']))
    return {'qa': qa, 'timing': timing, 'warmup': len(DEPLOY) + 1}
