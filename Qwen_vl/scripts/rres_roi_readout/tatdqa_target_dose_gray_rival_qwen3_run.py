"""Freeze an equal-grid stock gray-competitor baseline at fixed target doses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb, rgb_sha


SOURCE = dose.RUN
ZERO = dose.REFERENCE
SOURCE_PIN = '60ea0a98a9af107bfde9ea0dd5f7a2ef278c042c6107924f4d2d1fff68e12591'
RUN = SOURCE.with_name('tatdqa_target_digit_dose_gray_rival_qwen3_20261203')
MODULE = 'scripts.rres_roi_readout.tatdqa_target_dose_gray_rival_qwen3_run'
STUDY = 'tatdqa_gray_competitor_fixed_target_dose_stock_counterfactual'
WORKER = dose.WORKER
ARM = 'constant_gray_rival'
LEVELS = (0, 2, 8)
CAP, SECONDS = dose.CAP, 420
COUNTS = {'qa': 144, 'gate': 4}
GRAY = (127, 127, 127)
LAYOUT = (*WORKER.qwen3.TEXT_LAYOUT, 'cpu_mrope_position_ids_sha256', 'cpu_mrope_deltas_sha256', 'context_bf16_sha256')


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def gates(items):
    return [[items[0]['id'], ARM], [items[-1]['id'], ARM]]


def sources():
    source_pin, _, graded, grade_proof, _ = dose.panel(SOURCE)
    zero_pin, _, zero, zero_proof, _ = dose.source.panel(ZERO)
    if source_pin != SOURCE_PIN or zero_pin != dose.REFERENCE_PIN or grade_proof['runtime'] != zero_proof['runtime']:
        raise ValueError('The target-dose and original zero-dose freezes must use exactly the pinned stock runtime')
    selected = []
    for item in zero:
        if not item['asked_edited_slot']:
            target = item['asked_image_slot'] - 2
            selected.append({**item, 'original_group_id': item['joint_probe_id'], 'dose_eighths': 0,
                             'target_original_id': item['ordered_original_ids'][target]})
    selected.extend(row for row in graded if row['dose_eighths'] in LEVELS)
    grouped = defaultdict(list)
    for row in selected:
        grouped[row['original_group_id']].append(row)
    if len(grouped) != 48 or any(sorted(x['dose_eighths'] for x in family) != list(LEVELS) for family in grouped.values()):
        raise ValueError('Matched 0%, 25% and 100% dose conditions did not cover all 48 source groups')
    fixed = ('parent', 'selected_original_id', 'image_order', 'prompt', 'ordered_printed_values',
             'actual_visual_k', 'asked_image_slot', 'target_original_id')
    if any(any(any(row[key] != family[0][key] for key in fixed) for row in family) for family in grouped.values()):
        raise ValueError('A native target prompt or page attribute changed across dose')
    old = {row['id']: row['arms'] for result in (zero_proof, grade_proof) for row in result['rows']}
    return selected, old, grade_proof


def build(run, references, old, previous):
    proc, config, cls, torch, versions = WORKER.initialize(previous)
    torch.set_num_threads(4)
    cfg = proc, config, cls, torch
    images_dir = run / 'images'
    images_dir.mkdir()
    blobs, items, rows = {}, [], []
    for item in references:
        target = item['asked_image_slot'] - 1
        rival = 3 - target
        ready = item['arms'][dose.source.LOW]['views']
        shared = (0, target)
        if any(ready[index] != item['arms'][arm]['views'][index] for index in shared for arm in dose.ARMS):
            raise ValueError(f'Source rival arms do not share the exact whole and target views: {item["id"]}')
        wh = tuple(ready[rival]['wh'])
        grid = ready[rival]['grid']
        if wh not in blobs:
            image = Image.new('RGB', wh, GRAY)
            grayfile = images_dir / f'rgb-127-{wh[0]}x{wh[1]}.png'
            image.save(grayfile)
            blobs[wh] = {'image': image, 'view': {'path': str(grayfile), 'role': ARM, 'wh': list(wh), 'grid': grid,
                                                  'sha256': sha(grayfile), 'rgb_sha256': rgb_sha(image)}}
        gray = blobs[wh]
        before = [read_rgb(view) for view in ready]
        after = list(before)
        after[rival] = gray['image']
        stock, proof = WORKER.stock_pack_images(before, item['prompt'], *cfg, local_visual_k=(8, 8))
        _, old_image_hashes = dose.source.original.visual_positions(stock, proof, cfg)
        packet, new_proof = WORKER.stock_pack_images(after, item['prompt'], *cfg, local_visual_k=(8, 8))
        mrope, image_hashes = dose.source.original.visual_positions(packet, new_proof, cfg)
        if (proof != old[item['id']][dose.source.LOW] or any(new_proof[key] != proof[key] for key in LAYOUT)
                or any(image_hashes[i] != old_image_hashes[i] for i in shared)
                or image_hashes[rival] == old_image_hashes[rival]
                or new_proof['image_grid_thw'][rival] != gray['view']['grid']):
            raise ValueError(f'Gray counterpart changed protected BF16 or did not recreate the existing placement: {item["id"]}')
        views = list(ready)
        views[rival] = gray['view']
        uid = item['id'] + '/gray-rival'
        metadata = ('parent', 'selected_original_id', 'image_order', 'prompt', 'ordered_printed_values', 'actual_visual_k',
                    'asked_image_slot', 'original_group_id', 'target_original_id', 'dose_eighths')
        items.append({**{key: item[key] for key in metadata}, 'id': uid, 'source_request_id': item['id'],
                      'rival_image_slot': rival + 1, 'arms': {ARM: {'views': views}}})
        rows.append({'id': uid, 'arms': {ARM: new_proof}, 'identical_non_rival_bf16_indices': shared,
                     'image_bf16_sha256': image_hashes, 'source_image_bf16_sha256': old_image_hashes, 'visual_mrope_sha256': mrope})
    if torch.cuda.is_initialized():
        raise ValueError('Expected CPU-only construction')
    return items, rows, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    doubles = {(row['original_group_id'], row['dose_eighths']) for row in items}
    if (manifest['study_kind'] != STUDY or stage['study_kind'] != STUDY or manifest['training'] or stage['training']
            or manifest['source_pin'] != SOURCE_PIN or manifest['zero_pin'] != dose.REFERENCE_PIN
            or stage['preparation_freeze_sha256'] != SOURCE_PIN
            or stage['expected_counts'] != COUNTS or stage['max_new_tokens'] != CAP or stage['post_load_seconds'] != SECONDS
            or stage['arms'] != [ARM] or stage['image_slots'] != 3 or stage['local_visual_k'] != [8, 8]
            or stage['gate_fixtures'] != gates(items) or len(items) != len(doubles) or len({row['parent'] for row in items}) != 12
            or Counter((row['dose_eighths'], row['actual_visual_k']) for row in items)
            != {(level, k): n for level in LEVELS for k, n in ((86, 44), (80, 4))}
            or any(i['rival_image_slot'] + i['asked_image_slot'] != 5 or i['prompt'] != dose.source.PROMPTS[i['asked_image_slot']] for i in items)
            or proof['cpu_packs'] != 144 or proof['gpu_requests'] or proof['model_weights_loaded']
            or [row['id'] for row in items] != [row['id'] for row in proof['rows']]
            or sha(mp) != stage['manifest_sha256'] or sha(pp) != stage['processor_report_sha256']
            or sha(run / 'snapshot' / dose.source.joined.GENERATOR_REL) != dose.source.joined.GENERATOR_PIN):
        raise ValueError('Frozen gray-pixel control does not preserve its exact matched input contract')
    return digest, stage, items, proof, ()


def freeze(run):
    dose.source.joined.validate_generator()
    if run.exists():
        raise FileExistsError(run)
    references, old, previous = sources()
    run.mkdir(exist_ok=False)
    items, proofs, versions, indices = build(run, references, old, previous)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    links = {'zero_dose_existing': str(ZERO / 'analysis/report.json'), 'positive_dose_existing': str(SOURCE / 'analysis/report.json')}
    save(mp, {'study_kind': STUDY, 'training': False, 'source_pin': SOURCE_PIN, 'zero_pin': dose.REFERENCE_PIN,
              'source_report_links': links, 'gray_rgb_triplet': GRAY, 'frozen_doses_eighths': LEVELS,
              'scope': 'All 12 already-exposed financial-report pages and both numerals and crop orders. Replace only the entire rival view with RGB(127,127,127); same model, prompt, grids, and nonrival inputs.',
              'source_dose_model_outcome_reads': 0, 'items': items})
    save(pp, {'rows': proofs, 'runtime': versions, 'cpu_packs': 144, 'gpu_requests': 0, 'model_weights_loaded': False,
              'qwen3_deepstack_visual_indexes': indices})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': [ARM], 'expected_counts': COUNTS, 'gate_fixtures': gates(items),
              'image_slots': 3, 'local_visual_k': [8, 8], 'max_new_tokens': CAP, 'post_load_seconds': SECONDS,
              'preparation_freeze_sha256': SOURCE_PIN, 'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(SOURCE / 'snapshot', snap)
    copy2(__file__, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    pinned = {row['path']: row for ref in (SOURCE, ZERO) for row in read(ref / 'freeze.json')['files']
              if not Path(row['path']).is_relative_to(ref / 'snapshot')}
    files = (mp, pp, sp, SOURCE / 'freeze.json', ZERO / 'freeze.json', *(run / 'images').glob('*.png'),
             *(path for path in snap.rglob('*') if path.is_file()))
    pinned.update({str(path): pin(path) for path in files})
    save(run / 'freeze.json', {'files': [pinned[key] for key in sorted(pinned)]})
    checksum, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen 144 same-grid constant-rival requests and four gates: {checksum}', flush=True)


def gray_entrance(run):
    dose.source.joined.validate_generator()
    for path in (run / 'images').glob('*.png'):
        with Image.open(path) as image:
            if image.mode != 'RGB' or image.getextrema() != ((127, 127),) * 3:
                raise ValueError(f'Expected a stock RGB(127,127,127) full rival image: {path}')
    WORKER.cpu_entrance(run, panel_loader=panel)


def label(item, row):
    target = item['asked_image_slot'] - 2
    values = [dose.source.original.score.numeric(value, '') for value in item['ordered_printed_values']]
    return dose.source.classify(row, values[target], values[1 - target])


def group_counts(rows, key):
    return {str(k): {name: dict(Counter(row[name] for row in rows if row[key] == k))
                     for name in ('gray_classification',)} for k in sorted({row[key] for row in rows})}


def report(run):
    audit = dose.source.original.auditor.audit
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, answers, _, _, proof = audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARM)
    rows = []
    for item in items:
        response = answers[item['id']][ARM]
        rows.append({**{key: val for key, val in item.items() if key not in ('arms', 'prompt')},
                     'gray_classification': label(item, response), 'gray_answer': response['answer'],
                     'truncated': response['truncated'], 'generated_tokens': response['generated_tokens']})
    counts = {}
    for k in (86, 80):
        counts[str(k)] = {}
        for level in LEVELS:
            group = [row for row in rows if row['dose_eighths'] == level and row['actual_visual_k'] == k]
            counts[str(k)][str(level)] = {'registered': len(group), 'all': dict(Counter(row['gray_classification'] for row in group)),
                                         'by_order': group_counts(group, 'image_order'), 'by_parent': group_counts(group, 'parent')}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'audit': proof, 'by_budget_and_dose_eighths': counts,
                  'source_report_links': read(run / 'manifest.json')['source_report_links'], 'rows': rows})


def link_report(run):
    own = read(run / 'analysis/report.json')
    own_pin, _, _, _, _ = panel(run)
    if own['audit']['run_freeze_sha256'] != own_pin or own['audit']['ledger_sha256'] != sha(run / 'requests.jsonl'):
        raise ValueError('Expected the audited stock gray ledger')
    paths = (ZERO, SOURCE)
    for path in paths:
        if read(path / 'status.json')['stage'] != 'complete':
            raise ValueError(f'Source match needs complete frozen outcomes: {path}')
    audit = dose.source.original.auditor.audit
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        zeros, zero_rows, _, _, zero_audit = audit(ZERO, panel_loader=dose.source.panel, require_untruncated=False,
                                                  layout_reference_arm=dose.source.LOW)
        doses, dose_rows, _, _, source_audit = audit(SOURCE, panel_loader=dose.panel, require_untruncated=False,
                                                    layout_reference_arm=dose.source.LOW)
    if zero_audit['run_freeze_sha256'] != dose.REFERENCE_PIN or source_audit['run_freeze_sha256'] != SOURCE_PIN:
        raise ValueError('Unexpected source or legacy outcome identity')
    all_items = {i['id']: i for i in (*zeros, *doses)}
    entries = []
    counts = defaultdict(Counter)
    for row in own['rows']:
        old_id = row['source_request_id']
        item = all_items[old_id]
        block_key = item['original_group_id'] if 'original_group_id' in item else item['joint_probe_id']
        stable = ('parent', 'actual_visual_k', 'ordered_printed_values', 'image_order', 'asked_image_slot')
        if row['original_group_id'] != block_key or any(row[key] != item[key] for key in stable):
            raise ValueError(f'Unmatched source reference metadata: {old_id}')
        answers = (dose_rows if row['dose_eighths'] else zero_rows)[old_id]
        matched = {arm: label(item, response) for arm, response in answers.items()}
        parent_key = f'{row["actual_visual_k"]}/{row["dose_eighths"]}'
        for arm in dose.ARMS:
            counts[parent_key][f'{arm}/{matched[arm]}->{row["gray_classification"]}'] += 1
        entries.append({**row, 'source_classifications': matched,
                        'source_answers': {arm: response['answer'] for arm, response in answers.items()}})
    link = run / 'analysis/matched_stock_source_reports.json'
    if link.exists():
        raise FileExistsError(link)
    save(link, {'source_graded_dose_audit': source_audit, 'source_zero_audit': zero_audit, 'gray_audit': own['audit'],
                'comparison_cases': len(entries), 'paired_transitions_by_budget_and_dose': dict(counts), 'rows': entries})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    mode = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen', 'link-report'):
        mode.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        gray_entrance(run)
    elif args.worker:
        dose.source.joined.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    elif args.link_report:
        link_report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 stock constant-gray rival control', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
