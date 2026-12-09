"""Cross-source independent numeral readout from the exposed DUDE QA views."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_v2_run as generation
from scripts.rres_roi_readout import tatdqa_selective_digit_single_slot_qwen3_run as basis
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


REFERENCE = basis.RUN.with_name('dude_selective_digit_context_qwen3_20261203')
RUN = REFERENCE.with_name('dude_selective_digit_single_slot_qwen3_20261203')
REFERENCE_PIN = '7663201d60daa31bad4e4c0df319a06d25148f78faabbbb2c4ca43580383eeae'
MODULE = 'scripts.rres_roi_readout.dude_selective_digit_single_slot_qwen3_run'
STUDY = 'dude_original_single_slot_readout_exposed_parent_transfer'
original = basis.original
WORKER = generation.WORKER
CAP, SECONDS = basis.CAP, 420
ARMS, LOW, TRUE, SHAM = basis.ARMS, basis.LOW, basis.TRUE, basis.SHAM
COUNTS = {'qa': 72, 'gate': 4}


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def probes(items, frozen):
    p, config, cls, torch, versions = WORKER.initialize(frozen)
    torch.set_num_threads(4)
    cfg = p, config, cls, torch
    proofs = {row['id']: row['arms'] for row in frozen['rows']}
    groups = defaultdict(list)
    for item in items:
        groups[item['parent'], item['selected_original_id'], item['image_order']].append(item)
    records, witnesses = [], []
    for (parent, selected, order), pair in groups.items():
        first, second = pair
        fields = [pair[i]['original_id'] for i in original.source_panel.ORDERS[order]]
        printed = [pair[i]['printed_number'] for i in original.source_panel.ORDERS[order]]
        parsed = [original.score.numeric(value, '') for value in printed]
        edited = fields.index(selected) + 2
        if (first['arms'] != second['arms'] or len(set(parsed)) != 2 or None in parsed
                or {q['role'] for q in pair} != {'own', 'rival'}
                or any((q['role'] == 'own') != (q['original_id'] == selected) for q in pair)):
            raise ValueError(f'Mismatched physical DUDE QA pair: {parent}')
        base = first['arms'][LOW]['views']
        for arm in (TRUE, SHAM):
            if [i for i, (a, b) in enumerate(zip(base, first['arms'][arm]['views'], strict=True), 1) if a != b] != [edited]:
                raise ValueError(f'Misregistered edited physical slot at {parent}/{order}')
        images = {arm: [read_rgb(view) for view in first['arms'][arm]['views']] for arm in ARMS}
        prior_slots = {}
        for arm in ARMS:
            entries = []
            for q in pair:
                prior, witness = WORKER.stock_pack_images(images[arm], q['prompt'], *cfg, local_visual_k=(8, 8))
                if witness != proofs[q['id']][arm]:
                    raise ValueError(f'Stock DUDE original QA visual packet changed at {q["id"]}/{arm}')
                entries.append(original.visual_positions(prior, witness, cfg))
            if entries[0] != entries[1]:
                raise ValueError('The two original DUDE prompts computed different visual positions')
            prior_slots[arm] = entries[0]
        for slot, prompt in basis.PROMPTS.items():
            receipts = {}
            uid = f'{parent}/single-slot/{selected}/{order}/{slot}'
            for arm in ARMS:
                packet, witness = WORKER.stock_pack_images(images[arm], prompt, *cfg, local_visual_k=(8, 8))
                if (witness['actual_visual_k'] != 86 or any(witness[key] != proofs[q['id']][arm][key]
                        for q in pair for key in original.VISUAL)
                        or original.visual_positions(packet, witness, cfg) != prior_slots[arm]):
                    raise ValueError(f'Single prompt changed stock DUDE RGB, BF16, layout or position: {uid}/{arm}')
                receipts[arm] = witness
            records.append({'id': uid, 'parent': parent, 'selected_original_id': selected, 'image_order': order,
                            'asked_image_slot': slot, 'selected_image_slot': edited, 'asked_edited_slot': slot == edited,
                            'ordered_printed_values': printed, 'ordered_original_ids': fields, 'prompt': prompt,
                            'source_qa_ids': [q['id'] for q in pair], 'arms': first['arms']})
            witnesses.append({'id': uid, 'arms': receipts, 'visual_mrope_and_bf16_by_image': prior_slots})
    if torch.cuda.is_initialized() or len(groups) != 12 or len(records) != 24:
        raise ValueError('Expected all three independent parent geometries with no CUDA')
    return records, witnesses, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    manifest, proof, stage = map(read, (mp, pp, sp))
    items = manifest['items']
    if (manifest['study_kind'] != STUDY or stage['study_kind'] != STUDY or manifest['source_freeze_sha256'] != REFERENCE_PIN
            or stage['preparation_freeze_sha256'] != REFERENCE_PIN or stage['expected_counts'] != COUNTS
            or stage['max_new_tokens'] != CAP or stage['post_load_seconds'] != SECONDS or tuple(stage['arms']) != ARMS
            or stage['gate_fixtures'] != basis.gates(items) or stage['image_slots'] != 3 or stage['local_visual_k'] != [8, 8]
            or len(items) != 24 or len({item['id'] for item in items}) != 24
            or sorted(set(Counter(row['parent'] for row in items).values())) != [8]
            or any(row['prompt'] != basis.PROMPTS[row['asked_image_slot']] for row in items)
            or sha(mp) != stage['manifest_sha256'] or sha(pp) != stage['processor_report_sha256']
            or proof['cpu_packs'] != 72 or proof['gpu_requests'] or proof['model_weights_loaded']
            or [row['id'] for row in proof['rows']] != [row['id'] for row in items]
            or sha(run / 'snapshot' / generation.GENERATOR_REL) != generation.GENERATOR_PIN):
        raise ValueError('The three-page DUDE source or cap/stream contract changed')
    return digest, stage, items, proof, ()


def freeze(run, source):
    generation.validate_generator()
    pin_id, stage, items, proof, _ = original.source_panel.panel(source)
    if pin_id != REFERENCE_PIN or stage['expected_counts'] != COUNTS or run.exists():
        raise ValueError('Expected the untouched original 86-token DUDE roster and a novel output directory')
    records, rows, versions, indexes = probes(items, proof)
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    save(mp, {'study_kind': STUDY, 'scope': 'Cross-source diagnostic on three already-answered DUDE pages, all 86 visual tokens. Not an independent mechanism confirmation.',
              'source_path': str(source), 'source_freeze_sha256': REFERENCE_PIN, 'training': False,
              'model_outcomes_read_for_freeze': 0, 'primary_unchanged': basis.ENDPOINT, 'items': records})
    save(pp, {'rows': rows, 'runtime': versions, 'cpu_packs': len(rows) * len(ARMS), 'gpu_requests': 0,
              'model_weights_loaded': False, 'qwen3_deepstack_visual_indexes': indexes})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS,
              'gate_fixtures': basis.gates(records), 'preparation_freeze_sha256': REFERENCE_PIN, 'image_slots': 3,
              'local_visual_k': [8, 8], 'max_new_tokens': CAP, 'post_load_seconds': SECONDS,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    snap = run / 'snapshot'
    copytree(source / 'snapshot', snap)
    for dep in (__file__, basis.__file__, generation.__file__, original.__file__):
        dep = Path(dep)
        copy2(dep, snap / 'Qwen_vl/scripts/rres_roi_readout' / dep.name)
    copy2(WORKER.qwen3.__file__, snap / generation.GENERATOR_REL)
    files = [mp, pp, sp, source / 'freeze.json', *(path for path in snap.rglob('*') if path.is_file())]
    pins = {row['path']: row for row in read(source / 'freeze.json')['files']
            if not Path(row['path']).is_relative_to(source / 'snapshot')}
    pins.update({str(path): pin(path) for path in files})
    save(run / 'freeze.json', {'files': [pins[key] for key in sorted(pins)]})
    digest, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen all 72 single-slot DUDE requests and 4 gates: {digest}', flush=True)


def report(run):
    auditor = original.auditor.audit
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, qa, _, _, receipt = auditor(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    source = Path(read(run / 'manifest.json')['source_path'])
    _, prior, _, _, old = auditor(source, panel_loader=original.source_panel.panel, require_untruncated=False,
                                  layout_reference_arm=LOW)
    if old['run_freeze_sha256'] != REFERENCE_PIN:
        raise ValueError('Unexpected DUDE semantic QA source')
    rows = []
    for item in items:
        slot = item['asked_image_slot'] - 2
        values = [original.score.numeric(value, '') for value in item['ordered_printed_values']]
        outcomes = {}
        for arm, response in qa[item['id']].items():
            if any(response[key] != prior[q][arm][key] for q in item['source_qa_ids'] for key in (*original.VISUAL, *original.STREAMS)):
                raise ValueError(f'Runtime four-stream identity differs for {item["id"]}/{arm}')
            outcomes[arm] = {'answer': response['answer'], 'classification': basis.classify(response, values[slot], values[1 - slot]),
                             'generated_tokens': response['generated_tokens'], 'truncated': response['truncated']}
        rows.append({**{key: value for key, value in item.items() if key not in ('arms', 'prompt')}, 'outcomes': outcomes})
    unedited = [row for row in rows if not row['asked_edited_slot']]
    summaries = {}
    for name, group in (('all_orders', unedited), *((order, [row for row in unedited if row['image_order'] == order])
                                                       for order in original.source_panel.ORDERS)):
        indeterminate = {'empty', 'cap', 'unparsed'}
        counts = Counter()
        for row in group:
            verdicts = {arm: row['outcomes'][arm]['classification'] for arm in ARMS}
            if any(x in indeterminate for x in verdicts.values()):
                counts['indeterminate'] += 1
            elif verdicts[TRUE] == 'other_slot' and all(verdicts[x] != 'other_slot' for x in (LOW, SHAM)):
                counts['exact_rival_real_only'] += 1
            else:
                counts['other'] += 1
        summaries[name] = {'groups': len(group), 'rival_readout': dict(counts),
                           'responses_by_arm': {arm: Counter(row['outcomes'][arm]['classification'] for row in group) for arm in ARMS}}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'audit': receipt, 'qa_source_audit': old, 'exact_matched_live_stream_requests': 72,
                  'parent_diagnostic_only': True, 'unedited_readout': summaries, 'rows': rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    cli.add_argument('--source', type=Path, default=REFERENCE)
    modes = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        modes.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.source.resolve(strict=True))
    elif args.cpu_entrance:
        generation.validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        generation.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(WORKER.qwen3, 'generate',
                                                                partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 same-visual DUDE single-position transfer', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
