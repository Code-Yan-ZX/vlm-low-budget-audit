"""Freeze stock 86-token slot reads on physically reviewed natural TextOCR photographs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

import numpy as np

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import dude_selective_digit_single_slot_qwen3_run as base
from scripts.rres_roi_readout import infovqa_field_ocr_strata as optics
from scripts.rres_roi_readout import infovqa_field_two_roi_prepare as geometry
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


ROOT = base.REFERENCE.parent
INPUT = ROOT / 'cpu_textocr_numeric_slots_optics_20261203'
BLIND = ROOT / 'cpu_textocr_numeric_slots_blind_20261203'
RUN = ROOT / 'textocr_numeric_slots_qwen3_20261203'
INPUT_PIN = '21b26a27d9873e11a200f54a18db972c64f10e936cdf7a6149e17ab683d6f6b4'
BLIND_PIN = 'cf0ec6178b5dd1773289effa382d96624ed41bdf727a6bcb4d6ae1c9a9de7df3'
TEMPLATE_PIN = '9b892112d811034c88a16aea41be41f6c6e277f0eaeec169914656197257b66c'
MODULE = 'scripts.rres_roi_readout.textocr_numeric_slots_qwen3_run'
STUDY = 'textocr_author_printed_two_numeral_explicit_image_slot_readout'
NATURAL, DOCUMENT = 'physical_scene_signage', 'photographed_printed_document'
WORKER = base.WORKER
ARMS, LOW, TRUE, SHAM = base.ARMS, base.LOW, base.TRUE, base.SHAM
PROMPTS = {slot: text.replace('whole page', 'whole photo') for slot, text in base.basis.PROMPTS.items()}
CAP, SECONDS = 128, 420
COUNTS = {'qa': 72, 'gate': 4}


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def with_grid(row, role):
    w, h = row['wh']
    return {key: row[key] for key in ('path', 'sha256', 'rgb_sha256', 'wh')} | {'role': role, 'grid': [1, h // 16, w // 16]}


def read_author_words(raw, whole, prepared, photo):
    result = []
    context = {'context_wh': photo['context70']['canvas_wh'], 'context_fit_wh': photo['context70']['fitted_wh']}
    for word in photo['views']:
        value = word['word']['value']
        text = value['text'].strip()
        x, y, w, h = value['bbox']
        raw_rect = optics.tight_box((x, y, x + w, y + h), (0, 0, *raw.size))
        whole_rect = optics.chart_box(value, {'source_wh': list(raw.size)}, context)
        original_read = optics.witness.transcribe(*prepared, raw.crop(raw_rect))
        whole_read = optics.witness.transcribe(*prepared, whole.crop(whole_rect))
        local_reads = word['assay']['ocr']
        exact = {arm: optics.exact(text, readout) for arm, readout in local_reads.items()}
        trusted = {arm: optics.trusted(text, readout) for arm, readout in local_reads.items()}
        if not trusted[TRUE] or exact[SHAM] or word['assay']['moved_energy_fraction'] < .75:
            raise ValueError('Input no longer passes the frozen local truth and exposure gates')
        result.append({'word_id': value['id'], 'printed': text, 'scene_raw_tight_box': raw_rect,
                       'scene_raw_ocr': original_read, 'scene_raw_ocr_exact_confident': optics.trusted(text, original_read),
                       'context70_tight_box': whole_rect, 'context70_ocr': whole_read,
                       'context70_ocr_exact': optics.exact(text, whole_read),
                       'context70_ocr_exact_confident': optics.trusted(text, whole_read),
                       'local_ocr': local_reads, 'local_ocr_exact': exact, 'local_ocr_exact_confident': trusted,
                       'both_untreated_local_and_context_exact_confident': trusted[LOW] and optics.trusted(text, whole_read)})
    return result


def make_inputs(photo, decision, cfg, reader):
    p, config, cls, torch = cfg
    raw = read_rgb(photo['raw'])
    whole_spec = with_grid(photo['context70'], 'whole_context')
    whole = read_rgb(whole_spec)
    ocr = read_author_words(raw, whole, reader, photo)
    numbers = [row['printed'] for row in ocr]
    unique = [base.original.score.numeric(value, '') for value in numbers]
    if numbers != decision['observed'] or None in unique or len(set(unique)) != 2:
        raise ValueError(f'Independent blind reads do not match the registered author words: {photo["id"]}')
    specs = [{arm: with_grid(view, f'local_word_{i}') for arm, view in item['variants'].items()}
             for i, item in enumerate(photo['views'])]
    rasters = [{arm: read_rgb(view) for arm, view in views.items()} for views in specs]
    for i, item in enumerate(photo['views']):
        g = item['word']['layout']['guard_xyxy']['value']
        for arm in (TRUE, SHAM):
            ys, xs = np.nonzero(np.any(np.asarray(rasters[i][arm]) != np.asarray(rasters[i][LOW]), axis=2))
            if not len(xs) or xs.min() < g[0] or xs.max() >= g[2] or ys.min() < g[1] or ys.max() >= g[3]:
                raise ValueError(f'Edit escaped registered native raster guard: {photo["id"]}/{i}/{arm}')
    items, receipts = [], []
    for select in (0, 1):
        for image_order, order in base.original.source_panel.ORDERS.items():
            ordered_values = [numbers[j] for j in order]
            edit_slot = order.index(select) + 2
            family = {arm: [whole_spec, *(specs[j][arm if j == select else LOW] for j in order)] for arm in ARMS}
            images = {arm: [whole, *(rasters[j][arm if j == select else LOW] for j in order)] for arm in ARMS}
            group_id = f'{photo["id"]}/{select}/{image_order}'
            for slot, prompt in PROMPTS.items():
                id_ = f'{group_id}/image-{slot}'
                witnesses, tensors = {}, {}
                for arm in ARMS:
                    packet, proof = WORKER.stock_pack_images(images[arm], prompt, *cfg, local_visual_k=(8, 8))
                    if proof['actual_visual_k'] != 86 or any(view['grid'] != grid for view, grid in zip(family[arm], proof['image_grid_thw'], strict=True)):
                        raise ValueError('The exact TextOCR budget is fixed at 70+8+8')
                    witnesses[arm], tensors[arm] = proof, packet.pixel_values.bfloat16()
                anchor = witnesses[LOW]
                allowed_start = 4 * 70 + (edit_slot - 2) * 32
                outside = sorted(set(range(4 * 86)) - {allowed_start + j for j in photo['views'][select]['patch_rows']})
                for arm in (TRUE, SHAM):
                    fixed = (*WORKER.qwen3.TEXT_LAYOUT, 'context_bf16_sha256', 'cpu_mrope_position_ids_sha256', 'cpu_mrope_deltas_sha256')
                    if (not torch.equal(tensors[arm][outside], tensors[LOW][outside]) or torch.equal(tensors[arm], tensors[LOW])
                            or any(anchor[key] != witnesses[arm][key] for key in fixed)):
                        raise ValueError('ROI intervention changed protected BF16 or language geometry')
                items.append({'id': id_, 'parent': photo['id'], 'source_image_id': photo['source_image_id'],
                              'relative_scene_stratum': decision['stratum'], 'group_id': group_id,
                              'selected_source_digit_index': select, 'image_order': image_order,
                              'asked_image_slot': slot, 'edited_image_slot': edit_slot,
                              'ordered_printed_values': ordered_values, 'prompt': prompt, 'arms': {
                                  arm: {'views': family[arm], 'actual_visual_k': 86, 'grid_thw': witnesses[arm]['image_grid_thw']} for arm in ARMS}})
                receipts.append({'id': id_, 'arms': witnesses, 'allowed_bf16_rows': sorted(set(range(4 * 86)) - set(outside))})
    return items, receipts, ocr


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / name for name in ('manifest.json', 'processor.json', 'stage.json'))
    m, p, s = map(read, (mp, pp, sp))
    items = m['items']
    by_source = Counter(row['relative_scene_stratum'] for row in items)
    if (m['study_kind'] != STUDY or s['study_kind'] != STUDY or m['optics_freeze_sha256'] != INPUT_PIN or m['blind_freeze_sha256'] != BLIND_PIN
            or s['preparation_freeze_sha256'] != BLIND_PIN or s['expected_counts'] != COUNTS
            or s['gate_fixtures'] != base.basis.gates(items) or tuple(s['arms']) != ARMS or s['image_slots'] != 3
            or s['local_visual_k'] != [8, 8] or s['max_new_tokens'] != CAP or s['post_load_seconds'] != SECONDS
            or len(items) != 24 or len({row['id'] for row in items}) != 24 or len({row['parent'] for row in items}) != 3
            or by_source != {NATURAL: 16, DOCUMENT: 8} or p['cpu_packs'] != 72 or p['gpu_requests'] or p['model_weights_loaded']
            or any(row['prompt'] != PROMPTS[row['asked_image_slot']] for row in items)
            or [row['id'] for row in items] != [row['id'] for row in p['rows']]
            or sha(mp) != s['manifest_sha256'] or sha(pp) != s['processor_report_sha256']):
        raise ValueError('Frozen TextOCR scene strata, budget or stock proof changed')
    return digest, s, items, p, ()


def freeze(run):
    import torch

    base.generation.validate_generator()
    if run.exists() or verify_freeze(INPUT) != INPUT_PIN or verify_freeze(BLIND) != BLIND_PIN or verify_freeze(base.RUN) != TEMPLATE_PIN:
        raise ValueError('Requires the immutable TextOCR optical, independent blind and source-compatible stock freeze')
    photo_rows = {row['id']: row for row in read(INPUT / 'report.json')['rows'] if row.get('accepted')}
    review = read(BLIND / 'review.json')
    decisions = review['decisions']
    if ({row['blind_id'] for row in decisions} != set(photo_rows) or review['stage'] != 'completed'
            or review['source_public_stimuli'] != str(INPUT / 'review/stimuli.json')):
        raise ValueError('Independent review does not bind every eligible source photo')
    processor, config, cls = geometry.load_processor('qwen3')
    cfg = processor, config, cls, torch
    torch.set_num_threads(4)
    model, deps = optics.model_files()
    reader = optics.recognizer(model)
    records, proofs, optical_rows, used = [], [], [], set()
    for decision in decisions:
        if decision['status'] != 'accept':
            continue
        photo = photo_rows[decision['blind_id']]
        a, b, optical = make_inputs(photo, decision, cfg, reader)
        records.extend(a)
        proofs.extend(b)
        optical_rows.append({'parent': photo['id'], 'stratum': decision['stratum'], 'decision': decision['evidence'],
                             'words': optical, 'both_words_raw_exact_confident': all(row['scene_raw_ocr_exact_confident'] for row in optical),
                             'both_words_context70_exact_confident': all(row['context70_ocr_exact_confident'] for row in optical),
                             'both_words_untreated_local_and_context_exact_confident': all(row['both_untreated_local_and_context_exact_confident'] for row in optical)})
        used.add(Path(photo['raw']['path']))
        used.update(Path(view['path']) for item in a for arm in ARMS for view in item['arms'][arm]['views'])
    if torch.cuda.is_initialized() or len(records) * 3 != COUNTS['qa']:
        raise ValueError('Expected the full 72 request CPU-only scene/document roster')
    run.mkdir(exist_ok=False)
    mp, pp, sp, op = (run / name for name in ('manifest.json', 'processor.json', 'stage.json', 'optical_strata.json'))
    save(mp, {'study_kind': STUDY, 'training': False, 'optics_freeze_sha256': INPUT_PIN, 'blind_freeze_sha256': BLIND_PIN,
              'scope': 'Explicit image-position prompts on TextOCR author-marked numerals, not original TextVQA reasoning questions. Primary physical signs and printed-document sensitivity are separated.',
              'factorial': 'Two chosen numerals × two image orders × two independent single-position prompts × low, true, signed-dose shuffle.',
              'reference_label_rule': 'Preserve the exact printed scalar identity and units under the preexisting ordinal parser.',
              'model_answer_reads_for_freeze': 0, 'items': records})
    save(pp, {'rows': proofs, 'runtime': WORKER.qwen3.versions(processor), 'cpu_packs': 72, 'gpu_requests': 0,
              'model_weights_loaded': False, 'qwen3_deepstack_visual_indexes': config.vision_config.deepstack_visual_indexes})
    save(sp, {'study_kind': STUDY, 'training': False, 'arms': ARMS, 'expected_counts': COUNTS,
              'gate_fixtures': base.basis.gates(records), 'preparation_freeze_sha256': BLIND_PIN,
              'image_slots': 3, 'local_visual_k': [8, 8], 'max_new_tokens': CAP, 'post_load_seconds': SECONDS,
              'manifest_sha256': sha(mp), 'processor_report_sha256': sha(pp)})
    save(op, {'scope': 'Pinned PP-OCRv4 on each tight author crop from original RGB, actual 70-token whole photo and the three actual receiving local rasters. It does not certify how the model reads the full photo without known boxes.',
              'fixed_analysis_strata': 'All independent human positive cases retained; original/whole/local exact confidently measurable strata are descriptive, not new exclusions.',
              'rows': optical_rows})
    snap = run / 'snapshot'
    copytree(base.RUN / 'snapshot', snap)
    for dep in (__file__, optics.__file__, geometry.__file__):
        dest = snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(dep).name
        if not dest.exists():
            copy2(dep, dest)
    deps = set(deps) | used | {mp, pp, sp, op, INPUT / 'freeze.json', INPUT / 'report.json', BLIND / 'freeze.json', BLIND / 'review.json', base.RUN / 'freeze.json'}
    deps.update(p for p in snap.rglob('*') if p.is_file())
    ref = {r['path']: r for r in read(base.RUN / 'freeze.json')['files']
           if Path(r['path']).is_relative_to(WORKER.qwen3.MODEL) or '/site-packages/' in r['path']}
    ref.update({str(p): pin(p) for p in deps})
    save(run / 'freeze.json', {'files': [ref[key] for key in sorted(ref)]})
    checksum, *_ = panel(run)
    work = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Frozen 72 TextOCR natural/document single-position requests and four gates: {checksum}', flush=True)


def summarize(items):
    unedited = [row for row in items if not row['asked_edited_slot']]
    edited = [row for row in items if row['asked_edited_slot']]
    missing = {'cap', 'empty', 'unparsed'}
    def pathway(control):
        statuses = Counter()
        for row in unedited:
            results = row['classification']
            key = ('indeterminate' if any(results[a] in missing for a in (TRUE, *control)) else
                   'real_only_exact_competing_value' if results[TRUE] == 'other_slot' and all(results[a] != 'other_slot' for a in control) else 'other')
            statuses[key] += 1
        return statuses
    return {'parents': len({row['parent'] for row in items}), 'unedited_requests_per_arm': len(unedited),
            'edited_requests_per_arm': len(edited), 'comparisons': {LOW: pathway((LOW,)), SHAM: pathway((SHAM,)), 'strict_both': pathway((LOW, SHAM))},
            'unedited_class_counts': {arm: Counter(row['classification'][arm] for row in unedited) for arm in ARMS},
            'edited_class_counts': {arm: Counter(row['classification'][arm] for row in edited) for arm in ARMS}}


def report(run):
    with patch.object(WORKER.qwen3, 'CAP', CAP):
        items, qa, _, _, audit = base.original.auditor.audit(run, panel_loader=panel, require_untruncated=False, layout_reference_arm=LOW)
    groups = defaultdict(list)
    rows = []
    for item in items:
        groups[item['group_id']].append(item['id'])
        parsed = [base.original.score.numeric(value, '') for value in item['ordered_printed_values']]
        slot = item['asked_image_slot'] - 2
        rows.append({**{key: value for key, value in item.items() if key not in ('arms', 'prompt')},
                     'asked_edited_slot': item['asked_image_slot'] == item['edited_image_slot'],
                     'classification': {arm: base.basis.classify(row, parsed[slot], parsed[1 - slot]) for arm, row in qa[item['id']].items()},
                     'answers': {arm: row['answer'] for arm, row in qa[item['id']].items()}})
    for pair in groups.values():
        a, b = pair
        if any(qa[a][arm][key] != qa[b][arm][key] for arm in ARMS for key in (*base.original.VISUAL, *base.original.STREAMS)):
            raise ValueError('Independent query changed the actual visual packet or four visual streams')
    target = run / 'analysis/report.json'
    if target.exists():
        raise FileExistsError(target)
    strata = read(run / 'optical_strata.json')['rows']
    save(target, {'audit': audit, 'two_slot_live_stream_matched_visual_groups': len(groups),
                  'scene_separately_from_document': {name: summarize([row for row in rows if row['relative_scene_stratum'] == name]) for name in (NATURAL, DOCUMENT)},
                  'by_parent': {parent: summarize([row for row in rows if row['parent'] == parent]) for parent in sorted({row['parent'] for row in rows})},
                  'optical_strata': strata, 'rows': rows})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        flags.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        base.generation.validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        base.generation.validate_generator()
        with patch.object(WORKER.qwen3, 'CAP', CAP), patch.object(WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 TextOCR printed-digit explicit-position probes', post_load_seconds=SECONDS)


if __name__ == '__main__':
    main()
