"""Fixed first-round design and validated roster loading."""

from pathlib import Path

from scripts.rres_repair.common import ROOT, read


RUN = ROOT / 'Qwen_vl/outputs/rres_field_distill/run_20261122'
DOCUMENT = ROOT / 'docs/rres_field_distill_prereg_20261122.md'
ARMS = ('stock', 'sft', 'direct', 'screened')
VARIANTS = ('base', 'target_edit', 'distractor_edit')
VIEWS = ('native', 'up')
ROLES = ('train', 'validation', 'test', 'chart', 'chart_color', 'gate')
CONFIG = {
    'seed': 20261122,
    'natural_cap': 32,
    'gate_cap': 16,
    'timing_cap': 16,
    'timing_repeats': 3,
    'timing_attempts': 3,
    'epochs': 2,
    'learning_rate': 1e-5,
    'kd_weight': 0.15,
    'kd_top_k': 128,
    'training_checkpoint_interval': 32,
    'min_independent_families': 24,
    'min_independent_teacher_passes': 8,
    'min_independent_rescues': 3,
    'min_screened_train': 8,
    'quality_target_pp': 2.0,
    'timing_limit_pct': 5.0,
    'chart_margin_pp': 1.0,
    'post_load_seconds': 10800,
    'queue_wait_seconds': 7200,
}


def load_manifest(run):
    manifest = read(Path(run) / 'data/manifest.json')
    all_items = [item for role in ROLES for item in manifest[role]]
    ids = {item['id']: item for item in all_items}
    if len(ids) != len(all_items) or any(not manifest[role] for role in ROLES):
        raise ValueError('Missing role or duplicate question ID')
    if len(manifest['gate']) < CONFIG['min_independent_families']:
        raise ValueError('Insufficient independent field families for the frozen gate')
    text_roles = ('train', 'validation', 'test', 'gate')
    parents = [{item['parent'] for item in manifest[role]} for role in text_roles]
    if sum(map(len, parents)) != len(set.union(*parents)):
        raise ValueError('TextVQA parent reused across splits')
    for role in text_roles:
        if len({item['parent'] for item in manifest[role]}) != len(manifest[role]):
            raise ValueError(f'Repeated TextVQA parent within {role}')
    timing = manifest['timing']
    eval_ids = {item['id'] for role in ('test', 'chart', 'chart_color') for item in manifest[role]}
    if len(timing) != 24 or len({ids[uid]['parent'] for uid in timing}) != 24 or not set(timing) <= eval_ids:
        raise ValueError('Expected 24 unique timing parents selected from the evaluation roster')
    for role in ('gate', 'train'):
        for item in manifest[role]:
            variants = item.get('variants')
            if role == 'train' and variants is None:
                continue
            if set(variants or {}) != set(VARIANTS):
                raise ValueError(f'Invalid editing roster for {item["id"]}')
            base, target, distractor = (variants[name] for name in VARIANTS)
            if any(row['parent'] != item['parent'] or row['prompt'] != item['prompt']
                   for row in variants.values()):
                raise ValueError('Field variants must preserve the original question and parent')
            if base['image_path'] != item['image_path'] or len({row['image_path'] for row in variants.values()}) != 3:
                raise ValueError('Expected the original and two separate, single-field edit files')
            if base['training_answer'] != distractor['training_answer'] or target['training_answer'] == base['training_answer']:
                raise ValueError('Invalid field-edit target relation')
    return manifest, ids
