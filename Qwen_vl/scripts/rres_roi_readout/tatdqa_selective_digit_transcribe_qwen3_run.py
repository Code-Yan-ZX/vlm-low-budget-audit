"""Freeze and compare ordered numeral transcripts on the exact selective-digit QA visuals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import prod
from pathlib import Path
from shutil import copy2, copytree
from types import SimpleNamespace
import subprocess

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_factorial_run as score
from scripts.rres_roi_readout import selective_digit_context_run as source_panel
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_report as auditor
from scripts.rres_roi_readout import source_lowfail_positions_qwen3_worker as worker
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = Path(__file__).resolve().parents[2] / 'outputs/rres_roi_readout'
SOURCE = ROOT / 'tatdqa_selective_digit_confirmation_qwen3_20261203'
RUN = ROOT / 'tatdqa_selective_digit_confirmation_transcribe_qwen3_20261203'
SOURCE_PIN = '733b543255855705bca89ef000a4a2eb89039137bccc8faf92dc0fd452381b25'
MODULE = 'scripts.rres_roi_readout.tatdqa_selective_digit_transcribe_qwen3_run'
STUDY = 'tatdqa_original_selective_digit_exact_visual_ordered_readout'
PROMPT = ('The first image is the whole page. Read the main printed numeral from the second image and then '
          'the main printed numeral from the third image. Return only the two numerals in that order with a vertical bar between them.')
ARMS = source_panel.ARMS
COUNTS = {'qa': 144, 'gate': 4}
GROUP_BUDGETS = {86: 44, 80: 4}
SECONDS = 420
LOCAL = (8, 8)
VISUAL = ('image_grid_thw', 'actual_visual_k', 'image_slots', 'image_wh', 'pixel_values_shape', 'packed_pixels_sha256',
          'roi_bf16_sha256', 'context_bf16_sha256', 'rgb_sha256', 'visual_token_positions_sha256')
STREAMS = ('donor_streams_sha256', 'consumed_streams_sha256', 'deepstack_injections_sha256')


def command(run, action):
    return [str(worker.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def gates(items):
    return [[items[0]['id'], ARMS[0]], [items[-1]['id'], ARMS[-1]]]


def verified_source(source):
    digest, stage, items, proof, _ = source_panel.panel(source)
    if (digest != SOURCE_PIN or stage['expected_counts'] != {'qa': 288, 'gate': 4}
            or stage['local_visual_k'] != list(LOCAL) or len(items) != 96
            or len({item['id'] for item in items}) != 96
            or any(item['training'] for item in (stage, read(source / 'manifest.json')))
            or proof['cpu_packs'] != 288 or proof['gpu_requests'] or proof['model_weights_loaded']):
        raise ValueError('Expected exactly the frozen original 12-page financial QA experiment')
    return stage, items, proof


def visual_positions(packet, proof, cfg):
    processor, config, cls, torch = cfg
    ids = packet.input_ids
    mask = ids[0] == processor.image_token_id
    mrope, _ = cls.get_rope_index(SimpleNamespace(config=config), ids, packet.image_grid_thw,
                                  attention_mask=packet.attention_mask)
    slots = mrope[:, :, mask]
    chunks = packet.pixel_values.bfloat16().split([prod(grid) for grid in proof['image_grid_thw']])
    return worker.tensor_sha(slots, torch), [worker.tensor_sha(chunk, torch) for chunk in chunks]


def exact_probe(source_items, source_proof):
    *raw_cfg, versions = worker.initialize(source_proof)
    cfg = tuple(raw_cfg)
    processor, config, cls, torch = cfg
    torch.set_num_threads(4)
    old = {row['id']: row['arms'] for row in source_proof['rows']}
    groups = defaultdict(list)
    for item in source_items:
        groups[item['parent'], item['selected_original_id'], item['image_order']].append(item)
    items, proofs = [], []
    for (parent, selected, order), pair in groups.items():
        first, second = pair
        if (first['arms'] != second['arms'] or {row['role'] for row in pair} != {'own', 'rival'}
                or any((row['role'] == 'own') != (row['original_id'] == selected) for row in pair)
                or first['printed_number'] != second['other_printed'] or second['printed_number'] != first['other_printed']):
            raise ValueError('Original semantic questions do not share the same registered visual intervention')
        original_ids = [pair[index]['original_id'] for index in source_panel.ORDERS[order]]
        values = [pair[index]['printed_number'] for index in source_panel.ORDERS[order]]
        numbers = [score.numeric(value, '') for value in values]
        if None in numbers or len(set(numbers)) != 2:
            raise ValueError(f'The original printed numeral pair is ambiguous: {parent}')
        selected_position = 1 + original_ids.index(selected)
        base = first['arms'][ARMS[0]]['views']
        for arm in ARMS[1:]:
            observed = [i for i, (a, b) in enumerate(zip(base, first['arms'][arm]['views'], strict=True)) if a != b]
            if observed != [selected_position]:
                raise ValueError(f'The canonical original question order disagrees with the edited physical slot: {parent}')
        uid = f'{parent}/selective-transcribe/{selected}/{order}'
        witnesses, layouts = {}, {}
        for arm in ARMS:
            images = [read_rgb(view) for view in first['arms'][arm]['views']]
            packet, probe = worker.stock_pack_images(images, PROMPT, *cfg, local_visual_k=LOCAL)
            visual = visual_positions(packet, probe, cfg)
            for row in pair:
                anchor = old[row['id']][arm]
                qa_pack, qa_proof = worker.stock_pack_images(images, row['prompt'], *cfg, local_visual_k=LOCAL)
                if (qa_proof != anchor or any(probe[key] != anchor[key] for key in VISUAL)
                        or visual_positions(qa_pack, qa_proof, cfg) != visual):
                    raise ValueError(f'Ordered probe and original QA differ in RGB, BF16, or visual position: {uid}/{arm}')
            witnesses[arm] = probe
            layouts[arm] = {'visual_mrope_sha256': visual[0], 'image_bf16_sha256': visual[1]}
        if any(witnesses[arm][key] != witnesses[ARMS[0]][key] for arm in ARMS
               for key in (*worker.qwen3.TEXT_LAYOUT, 'visual_token_positions_sha256', 'cpu_mrope_position_ids_sha256')):
            raise ValueError(f'An ordinal arm changed language/visual geometry: {uid}')
        reference_ids = [row['id'] for row in pair]
        items.append({'id': uid, 'parent': parent, 'selected_original_id': selected, 'image_order': order,
                      'prompt': PROMPT, 'ordered_original_ids': original_ids, 'ordered_printed_values': values,
                      'selected_image_slot': selected_position + 1, 'source_qa_ids': reference_ids,
                      'actual_visual_k': witnesses[ARMS[0]]['actual_visual_k'], 'arms': first['arms']})
        proofs.append({'id': uid, 'arms': witnesses, 'per_image_visual_arrangement': layouts,
                       'matches_both_original_qa_input_packets': True})
    if torch.cuda.is_initialized() or len(groups) != 48:
        raise ValueError('Transcription freeze requires all 48 paired CPU-only input groups')
    return items, proofs, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    by_parent = Counter(row['parent'] for row in items)
    if (manifest['study_kind'] != STUDY or stage['study_kind'] != STUDY or manifest['training'] or stage['training']
            or manifest['source_freeze_sha256'] != SOURCE_PIN or stage['preparation_freeze_sha256'] != SOURCE_PIN
            or stage['expected_counts'] != COUNTS or stage['gate_fixtures'] != gates(items)
            or tuple(stage['arms']) != ARMS or stage['image_slots'] != 3 or stage['local_visual_k'] != list(LOCAL)
            or stage['max_new_tokens'] != worker.qwen3.CAP or stage['post_load_seconds'] != SECONDS
            or len(by_parent) != 12 or set(by_parent.values()) != {4} or len({row['id'] for row in items}) != 48
            or Counter(row['actual_visual_k'] for row in items) != GROUP_BUDGETS
            or len({uid for row in items for uid in row['source_qa_ids']}) != 96
            or any(row['prompt'] != PROMPT for row in items) or proof['cpu_packs'] != 144
            or proof['matched_existing_semantic_qa_cpu_packs'] != 288 or proof['model_weights_loaded'] or proof['gpu_requests']
            or [row['id'] for row in items] != [row['id'] for row in proof['rows']]
            or stage['manifest_sha256'] != proof['manifest_sha256'] or sha(mp) != stage['manifest_sha256']
            or sha(pp) != stage['processor_report_sha256']):
        raise ValueError('Exact-visually matched real TAT-DQA ordinal panel changed')
    return digest, stage, items, proof, ()


def freeze(run, source):
    if run.exists():
        raise FileExistsError(run)
    _, source_items, source_proof = verified_source(source)
    items, rows, versions, indices = exact_probe(source_items, source_proof)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {'study_kind': STUDY, 'training': False, 'source_run': str(source), 'source_freeze_sha256': SOURCE_PIN,
              'scope': 'Every original confirmation parent, either enhanced digit, both orders, and all three arms. Eleven 86-token parents and one 80-token sensitivity parent as originally run.',
              'scoring': 'Two complete printed numeric values with retained units, separated by a vertical bar or line break. Evaluate correct slot order, reversal, replication, and incomplete output.',
              'source_model_outcome_files_read_for_freeze': 0, 'high_whole_page_model_outcome_files_read_for_freeze': 0,
              'items': items})
    save(pp, {'rows': rows, 'runtime': versions, 'cpu_packs': 144, 'matched_existing_semantic_qa_cpu_packs': 288,
              'gpu_requests': 0, 'model_weights_loaded': False, 'manifest_sha256': sha(mp),
              'qwen3_deepstack_visual_indexes': indices})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS,
              'gate_fixtures': gates(items), 'preparation_freeze_sha256': SOURCE_PIN, 'image_slots': 3,
              'local_visual_k': LOCAL, 'post_load_seconds': SECONDS, 'max_new_tokens': worker.qwen3.CAP,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(source / 'snapshot', snap)
    copy2(__file__, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    dependencies = {row['path']: row for row in read(source / 'freeze.json')['files']}
    additions = {mp, pp, sp, source / 'freeze.json', *(path for path in snap.rglob('*') if path.is_file())}
    dependencies.update({str(path): pin(path) for path in additions})
    save(run / 'freeze.json', {'files': [dependencies[key] for key in sorted(dependencies)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, 'cpu-entrance'), cwd=snap / 'Qwen_vl',
                   env=dict(environment(snap / 'Qwen_vl'), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen 144 same-image ordered numeral requests and 4 gates: {digest}', flush=True)


def classify(answer, truncated, values):
    expected = [score.numeric(value, '') for value in values]
    text = answer.strip()
    parts = text.split('|') if '|' in text else text.splitlines()
    found = [score.numeric(value, '') for value in parts] if len(parts) == 2 else None
    if truncated or not text:
        return 'incomplete', None
    if found is None or None in found:
        return 'unparsed', None
    hits = [x == y for x, y in zip(found, expected, strict=True)]
    if found == expected:
        return 'both_correct_in_order', hits
    if found == expected[::-1]:
        return 'exact_reversal', hits
    if found[0] == found[1] and found[0] in expected:
        return 'one_registered_value_repeated', hits
    return 'different_pair', hits


def report(run):
    items, qa, _, _, proof = auditor.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=ARMS[0])
    source = Path(read(run / 'manifest.json')['source_run'])
    verified_source(source)
    _, semantic, _, _, source_ledger = auditor.audit(source, panel_loader=source_panel.panel, require_untruncated=False,
                                                     layout_reference_arm=ARMS[0])
    rows = []
    for item in items:
        for arm in ARMS:
            probe = qa[item['id']][arm]
            for key in (*VISUAL, *STREAMS):
                if any(probe[key] != semantic[uid][arm][key] for uid in item['source_qa_ids']):
                    raise ValueError(f'Ordered probe differs from actual QA visual input or native four streams: {item["id"]}/{arm}/{key}')
            label, hits = classify(probe['answer'], probe['truncated'], item['ordered_printed_values'])
            rows.append({**{key: value for key, value in item.items() if key not in ('arms', 'prompt')}, 'arm': arm,
                         'answer': probe['answer'], 'classification': label, 'ordered_individual_correct': hits,
                         'same_four_native_visual_streams_as_both_semantic_questions': True,
                         'consumed_visual_streams_sha256': probe['consumed_streams_sha256']})
    counts = {str(k): {arm: Counter(row['classification'] for row in rows if row['actual_visual_k'] == k and row['arm'] == arm)
                       for arm in ARMS} for k in GROUP_BUDGETS}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'study_kind': STUDY, 'audit': proof, 'source_qa_audit': source_ledger, 'class_counts_by_budget_and_arm': counts,
                  'probe_groups': len(items), 'exact_four_stream_groups_by_arm': len(rows), 'rows': rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    cli.add_argument('--source', type=Path, default=SOURCE)
    group = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        group.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        worker.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        worker.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 original 12-page same-image ordered-digit probe', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
