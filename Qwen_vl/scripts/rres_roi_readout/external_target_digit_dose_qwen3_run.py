"""Freeze 25/100% target-digit dose controls on TextOCR and one DUDE page."""

from argparse import ArgumentParser
from collections import Counter
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_cardinals79_qwen3_run as cardinal
from scripts.rres_roi_readout import infovqa_field_ocr_strata as optics
from scripts.rres_roi_readout import textocr_numeric_slots_qwen3_run as textocr
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb, rgb_sha


ROOT = textocr.ROOT
RUN = ROOT / 'external_target_digit_dose_qwen3_20261203'
MODULE = 'scripts.rres_roi_readout.external_target_digit_dose_qwen3_run'
STUDY = 'external_textocr_and_dude_existing_position_probes_target_residual_dose'
TEXT_PIN = 'ec16a8947498bad8167768117578e6716aaada707828589c13ba50113806fdff'
DUDE_PIN = '2caeba042799f5a876fcdd4153bf3e37c2fd45ae8816dc8bf6d19328d38086f5'
DUDE_OPTICS = ROOT / 'cpu_dude_cardinals79_sensitivity_optics_20261203'
WORKER = cardinal.WORKER
ARMS, LOW, TRUE, SHAM = textocr.ARMS, textocr.LOW, textocr.TRUE, textocr.SHAM
CAP, SECONDS = 128, 420
LEVELS = (2, 8)
COUNTS = {'qa': 96, 'gate': 4}
STRATA = (textocr.NATURAL, textocr.DOCUMENT, 'dude_cardinals79_descriptive')
LAYOUT = (*WORKER.qwen3.TEXT_LAYOUT, 'cpu_mrope_position_ids_sha256', 'cpu_mrope_deltas_sha256')


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def gates(items):
    return [[items[0]['id'], LOW], [items[-1]['id'], SHAM]]


def source_rows():
    text_pin, _, text_items, text_receipts, _ = textocr.panel(textocr.RUN)
    dude_pin, _, dude_items, dude_receipts, _ = cardinal.panel(cardinal.RUN)
    if ((text_pin, dude_pin) != (TEXT_PIN, DUDE_PIN) or verify_freeze(DUDE_OPTICS) != cardinal.OPTICS_SHA
            or text_receipts['runtime'] != dude_receipts['runtime']):
        raise ValueError('External exact-position inputs or native processor fingerprints changed')
    groups = []
    for item in text_items:
        order = textocr.base.original.source_panel.ORDERS[item['image_order']]
        asked = item['asked_image_slot']
        groups.append({**item, 'value_index': order[asked - 2], 'expected': item['ordered_printed_values'][asked - 2],
                       'competitor': item['ordered_printed_values'][3 - asked], 'source_dataset': 'TextOCR', 'actual_visual_k': 86})
    for item in dude_items:
        if item['prompt_kind'] == 'single_position':
            groups.append({**item, 'relative_scene_stratum': STRATA[-1], 'image_order': item['order'],
                           'asked_image_slot': item['asked_crop_slot_if_single'], 'edited_image_slot': item['selected_crop_slot'],
                           'value_index': item['asked_field_index'], 'expected': item['asked_printed'], 'competitor': item['foil_printed'],
                           'source_dataset': 'DUDE', 'actual_visual_k': 79})
    table = {row['id']: row['arms'] for proof in (text_receipts, dude_receipts) for row in proof['rows']}
    ocr = {r['id']: [field['assay'] for field in r['views']] for r in read(textocr.INPUT / 'report.json')['rows'] if r.get('accepted')}
    source = read(DUDE_OPTICS / 'manifest.json')
    ocr[source['parent']] = read(DUDE_OPTICS / 'report.json')['OCR_and_dose_by_field']
    return groups, table, text_receipts, ocr


def render_target(directory, base_spec, high_spec, field, printed, reader):
    low, high = map(read_rgb, (base_spec, high_spec))
    if high.size != low.size or base_spec['grid'] != high_spec['grid']:
        raise ValueError('Two source target rasters must share the original receiver grid')
    base = np.asarray(low, np.int16)
    delta = np.asarray(high, np.int16) - base
    x0, y0, x1, y1 = field['guard_xyxy']
    exterior = delta.copy()
    exterior[y0:y1, x0:x1] = 0
    if np.any(exterior) or not np.any(delta):
        raise ValueError('Original true target edit escaped the numeric guard or was a null residual')
    quarter = np.rint(.25 * delta).astype(np.int16)
    if not np.any(quarter) or np.array_equal(quarter, delta):
        raise ValueError('25% target treatment collapsed to an endpoint')
    quarter_rgb = Image.fromarray((base + quarter).astype(np.uint8))
    path = directory / f'{high_spec["rgb_sha256"][:20]}-dose25.png'
    if path.exists():
        raise FileExistsError(path)
    quarter_rgb.save(path)
    quarter_spec = {**high_spec, 'path': str(path), 'sha256': sha(path), 'rgb_sha256': rgb_sha(quarter_rgb)}
    tight = field['tight_ocr_xyxy']
    variants = {0: low, 2: quarter_rgb, 8: high}
    analysis = {}
    for level, img in variants.items():
        observed = optics.witness.transcribe(*reader, img.crop(tight))
        analysis[str(level)] = {'ocr': observed, 'exact': optics.exact(printed, observed),
                                'exact_confident': optics.trusted(printed, observed), 'rgb_sha256': rgb_sha(img)}
    if analysis['0']['ocr'] != field['ocr'][LOW] or analysis['8']['ocr'] != field['ocr'][TRUE]:
        raise ValueError('Endpoint OCR failed to replay the original low/real target optical receipts')
    return {2: quarter_spec, 8: high_spec}, {'readings': analysis, 'guard_xyxy': field['guard_xyxy'],
                                            'tight_ocr_xyxy': tight, 'rms_25_fraction_of_full': float(np.linalg.norm(quarter) / np.linalg.norm(delta))}


def build(directory, items, prior, runtime, fields, reader):
    proc, config, cls, torch, versions = WORKER.initialize(runtime)
    torch.set_num_threads(4)
    cfg = proc, config, cls, torch
    mapping = {(row['parent'], row['image_order'], row['asked_image_slot'], row['edited_image_slot']): row for row in items}
    if len(mapping) != len(items) or len(items) != 32:
        raise ValueError('Original two positions, two edits and both orders no longer make 32 rows')
    outputs, receipts, proofs, cache = [], [], {}, {}
    for item in items:
        ask, edit = item['asked_image_slot'], item['edited_image_slot']
        if ask == edit:
            continue
        target = ask - 1
        target_source = mapping[item['parent'], item['image_order'], ask, ask]
        baseline = item['arms'][LOW]['views'][target]
        restored = target_source['arms'][TRUE]['views'][target]
        if (target_source['prompt'] != item['prompt'] or target_source['expected'] != item['expected']
                or target_source['arms'][LOW]['views'][target] != baseline
                or any(item['arms'][arm]['views'][target] != baseline for arm in ARMS)):
            raise ValueError('The target residual must come from the same original target field and position')
        key = item['parent'], item['value_index']
        if key not in cache:
            spec, evidence = render_target(directory, baseline, restored, fields[item['parent']][item['value_index']], item['expected'], reader)
            cache[key] = (baseline, restored, spec)
            proofs[f'{key[0]}/{key[1]}'] = {'parent': key[0], 'target_value_index': key[1], 'printed': item['expected'], **evidence}
        prev_low, prev_real, variants = cache[key]
        if (baseline, restored) != (prev_low, prev_real):
            raise ValueError('The same printed target does not reuse its registered RGB across orders')
        anchors = {}
        for arm in ARMS:
            packet, proof = WORKER.stock_pack_images([read_rgb(view) for view in item['arms'][arm]['views']], item['prompt'], *cfg, local_visual_k=(8, 8))
            if proof != prior[item['id']][arm]:
                raise ValueError(f'External source held stock CPU receipt did not replay: {item["id"]}/{arm}')
            anchors[arm] = proof, textocr.base.original.visual_positions(packet, proof, cfg)
        for level in LEVELS:
            uid = f'{item["id"]}/target-dose-{level}'
            arms, proof_by_arm, hashes = {}, {}, {}
            for arm in ARMS:
                views = list(item['arms'][arm]['views'])
                views[target] = variants[level]
                packet, proof = WORKER.stock_pack_images([read_rgb(view) for view in views], item['prompt'], *cfg, local_visual_k=(8, 8))
                rope, chunks = textocr.base.original.visual_positions(packet, proof, cfg)
                old, (old_rope, old_chunks) = anchors[arm]
                if (any(proof[name] != old[name] for name in LAYOUT) or old_rope != rope
                        or any(chunks[i] != old_chunks[i] for i in range(3) if i != target)
                        or chunks[target] == old_chunks[target]):
                    raise ValueError('Target dose changed a non-target stream or native language layout')
                arms[arm] = {'views': views}
                proof_by_arm[arm], hashes[arm] = proof, chunks
            if len({hashes[arm][target] for arm in ARMS}) != 1:
                raise ValueError('Target optical evidence must be identical across rival interventions')
            keys = ('parent', 'image_order', 'prompt', 'asked_image_slot', 'edited_image_slot', 'expected', 'competitor',
                    'source_dataset', 'value_index', 'relative_scene_stratum', 'actual_visual_k')
            outputs.append({**{name: item[name] for name in keys}, 'id': uid, 'source_request_id': item['id'],
                            'target_real_source_request_id': target_source['id'], 'dose_eighths': level, 'arms': arms})
            receipts.append({'id': uid, 'arms': proof_by_arm, 'native_chunks': hashes})
    if len(outputs) != 32 or len(cache) != 8 or torch.cuda.is_initialized():
        raise ValueError('The external experiment has exactly 32 CPU rows, eight physical values and no CUDA use')
    return outputs, receipts, proofs, versions, config.vision_config.deepstack_visual_indexes


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / n for n in ('manifest.json', 'processor.json', 'stage.json'))
    m, proof, stage = map(read, (mp, pp, sp))
    items = m['items']
    need = {(level, group): n for level in LEVELS for group, n in zip(STRATA, (8, 4, 4), strict=True)}
    if (m['study_kind'] != STUDY or stage['study_kind'] != STUDY or m['textocr_freeze'] != TEXT_PIN or m['cardinals_freeze'] != DUDE_PIN
            or stage['expected_counts'] != COUNTS or stage['post_load_seconds'] != SECONDS or stage['max_new_tokens'] != CAP
            or tuple(stage['arms']) != ARMS or stage['image_slots'] != 3 or stage['local_visual_k'] != [8, 8]
            or stage['gate_fixtures'] != gates(items) or len(items) != 32 or len({row['id'] for row in items}) != 32
            or Counter((row['dose_eighths'], row['relative_scene_stratum']) for row in items) != need
            or Counter((row['dose_eighths'], row['actual_visual_k']) for row in items) != {(n, k): c for n in LEVELS for k, c in ((86, 12), (79, 4))}
            or any(row['asked_image_slot'] + row['edited_image_slot'] != 5 for row in items)
            or proof['cpu_packs'] != 96 or proof['gpu_requests'] or proof['model_weights_loaded']
            or [row['id'] for row in items] != [row['id'] for row in proof['rows']]
            or stage['manifest_sha256'] != sha(mp) or stage['processor_report_sha256'] != sha(pp)
            or sha(run / 'snapshot' / cardinal.generator.GENERATOR_REL) != cardinal.generator.GENERATOR_PIN):
        raise ValueError('External native budget, request inventory or matched-depth proofs changed')
    return digest, stage, items, proof, ()


def freeze(run):
    cardinal.generator.validate_generator()
    if run.exists():
        raise FileExistsError(run)
    items, prior, runtime, fields = source_rows()
    model, deps = optics.model_files()
    reader = optics.recognizer(model)
    run.mkdir(exist_ok=False)
    directory = run / 'images'
    directory.mkdir()
    output, rows, ladder, versions, indexes = build(directory, items, prior, runtime, fields, reader)
    mp, pp, sp, op = (run / n for n in ('manifest.json', 'processor.json', 'stage.json', 'target_optics.json'))
    save(mp, {'study_kind': STUDY, 'training': False, 'textocr_freeze': TEXT_PIN, 'cardinals_freeze': DUDE_PIN,
              'scope': 'All three previously adopted TextOCR photographs, separated into two physical-sign scenes and one photographed book, and the original 79-token Cardinals descriptive page. Explicit-position prompts only, same as the frozen source for each dataset.',
              'independent_enrollment_note': 'This is the first two-dose counterfactual on these sources. Existing position-panel inputs were reused and source model outcomes were not read for freeze.',
              'doses_eighths': LEVELS, 'optics_as_analysis_only': True, 'items': output})
    save(pp, {'rows': rows, 'runtime': versions, 'cpu_packs': 96, 'gpu_requests': 0, 'model_weights_loaded': False,
              'qwen3_deepstack_visual_indexes': indexes})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS,
              'gate_fixtures': gates(output), 'preparation_freeze_sha256': TEXT_PIN, 'image_slots': 3,
              'local_visual_k': [8, 8], 'max_new_tokens': CAP, 'post_load_seconds': SECONDS,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    save(op, {'scope': 'Frozen tight known fields under real 0/25/100 target RGB as an independent optical description. No group is selected from this assay.', 'targets': ladder})
    snap = run / 'snapshot'
    copytree(textocr.RUN / 'snapshot', snap)
    for script in (__file__, cardinal.__file__):
        copy2(script, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(script).name)
    files = {mp, pp, sp, op, textocr.RUN / 'freeze.json', cardinal.RUN / 'freeze.json', DUDE_OPTICS / 'freeze.json',
             *(path for path in snap.rglob('*') if path.is_file()), *deps, *directory.glob('*.png')}
    files.update(Path(view['path']) for item in output for arm in ARMS for view in item['arms'][arm]['views'])
    pinned = {row['path']: row for r in (textocr.RUN, cardinal.RUN) for row in read(r / 'freeze.json')['files']
              if Path(row['path']).is_relative_to(WORKER.qwen3.MODEL) or '/site-packages/' in row['path']}
    pinned.update({str(path): pin(path) for path in files})
    save(run / 'freeze.json', {'files': [pinned[key] for key in sorted(pinned)]})
    digest, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen 96 independent external target dose requests and 4 gates: {digest}', flush=True)


def summarize(rows):
    counts = {arm: dict(Counter(row['classification'][arm] for row in rows)) for arm in ARMS}
    contrasts = {}
    for name, controls in ((LOW, (LOW,)), (SHAM, (SHAM,)), ('both', (LOW, SHAM))):
        opportunities = [row for row in rows if all(row['classification'][a] == 'own' for a in controls)]
        transitions = [row for row in opportunities if row['classification'][TRUE] == 'other_slot']
        contrasts[name] = {'prequalified_own_correct': len(opportunities), 'true_exact_override': len(transitions),
                           'distinct_parents_with_true_exact_override': len({row['parent'] for row in transitions}),
                           'true_indeterminate': sum(row['classification'][TRUE] in {'cap', 'empty', 'unparsed'} for row in opportunities)}
    return {'registered_groups': len(rows), 'parent_count': len({row['parent'] for row in rows}), 'counts': counts, 'override': contrasts}


def report(run):
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, qa, _, _, audit = textocr.base.original.auditor.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    rows = []
    for item in items:
        target, rival = (textocr.base.original.score.numeric(item[key], '') for key in ('expected', 'competitor'))
        answers = qa[item['id']]
        rows.append({**{key: value for key, value in item.items() if key not in ('arms', 'prompt')},
                     'classification': {arm: textocr.base.basis.classify(reply, target, rival) for arm, reply in answers.items()},
                     'answers': {arm: reply['answer'] for arm, reply in answers.items()},
                     'truncated': {arm: reply['truncated'] for arm, reply in answers.items()}})
    summary = {}
    by_order = ('as_registered', 'reversed')
    for name in STRATA:
        summary[name] = {}
        for level in LEVELS:
            view = [row for row in rows if row['relative_scene_stratum'] == name and row['dose_eighths'] == level]
            summary[name][str(level)] = {'overall': summarize(view), 'by_order': {
                order: summarize([row for row in view if row['image_order'] == order]) for order in by_order}}
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    save(target, {'audit': audit, 'groups_by_source_budget_and_dose': summary, 'cpu_known_target_optics': read(run / 'target_optics.json'), 'rows': rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    action = cli.add_mutually_exclusive_group(required=True)
    for mode in ('freeze-only', 'cpu-entrance', 'worker', 'start-frozen', 'report'):
        action.add_argument(f'--{mode}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        cardinal.generator.validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        cardinal.generator.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 TextOCR and DUDE external target-digit doses', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
