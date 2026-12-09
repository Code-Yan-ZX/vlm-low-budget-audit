"""Link terminal external 25/100-percent target results to exact stock zero-dose calls."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from inspect import getfile
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import external_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = dose.ROOT / 'cpu_external_target_dose_matched_score_20261203'
DURABLE_PLAN = dose.ROOT.parents[2] / 'docs/rres_roi_external_target_dose_20261203.md'
DOSE_PIN = '78e46d97de3de249b877ff3abb048265bb289981843c94f6f8b1b88604695bb9'
BASE = dose.textocr.base.original
PANEL = {'TextOCR': (dose.textocr.RUN, dose.textocr.panel, dose.TEXT_PIN),
         'DUDE': (dose.cardinal.RUN, dose.cardinal.panel, dose.DUDE_PIN), 'positive': (dose.RUN, dose.panel, DOSE_PIN)}
LEVELS = (0, *dose.LEVELS)
ARMS, LOW, TRUE, SHAM = dose.ARMS, dose.LOW, dose.TRUE, dose.SHAM
META = ('parent', 'image_order', 'prompt', 'asked_image_slot', 'edited_image_slot', 'expected', 'competitor',
        'source_dataset', 'value_index', 'relative_scene_stratum', 'actual_visual_k')


def inspect_plan():
    if not DURABLE_PLAN.is_file():
        raise FileNotFoundError(DURABLE_PLAN)
    text = DURABLE_PLAN.read_text()
    for matcher in ('25%', '100%', '0%', '96', '四条重放'):
        if matcher not in text:
            raise ValueError('Unrecognized original external-dosing preregistration')


def register():
    inspect_plan()
    if OUT.exists():
        raise FileExistsError(OUT)
    digest, _, targets, proofs, _ = dose.panel(dose.RUN)
    if digest != DOSE_PIN:
        raise ValueError('Unexpected positive-dose freeze')
    all_zero, old, registry, _ = dose.source_rows()
    prior = {row['id']: row for row in all_zero if row['asked_image_slot'] != row['edited_image_slot']}
    positive_cpu = {row['id']: row for row in proofs['rows']}
    proc, config, model_class, torch, _ = dose.WORKER.initialize(registry)
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    torch.set_num_threads(4)
    cfg = proc, config, model_class, torch
    fibers = defaultdict(dict)
    for item in targets:
        key, level = item['source_request_id'], item['dose_eighths']
        if level in fibers[key]:
            raise ValueError(f'Duplicate paired positive dose {key}/{level}')
        source = prior[key]
        if any(item[name] != source[name] for name in META):
            raise ValueError(f'Parent, value identity, context budget or prompt changed at {key}')
        fibers[key][level] = item
    if set(fibers) != set(prior) or len(fibers) != 16 or any(set(table) != set(dose.LEVELS) for table in fibers.values()):
        raise ValueError('Expected all 16 zero-dose cases, each with both positive dose cases')
    frozen_groups = []
    for uid, source in prior.items():
        non_target = [0, source['edited_image_slot'] - 1]
        chunks, windows = {}, {}
        for arm in ARMS:
            raw_views = source['arms'][arm]['views']
            original, receipt = dose.WORKER.stock_pack_images([read_rgb(view) for view in raw_views], source['prompt'], *cfg, local_visual_k=(8, 8))
            rope, parts = BASE.visual_positions(original, receipt, cfg)
            if receipt != old[uid][arm]:
                raise ValueError('The original zero-dose stock receipt no longer replays')
            chunks[arm] = {str(i): parts[i] for i in non_target}
            strides = [row[0] * row[1] * row[2] // 4 for row in receipt['image_grid_thw']]
            windows[arm] = [[sum(strides[:i]), sum(strides[:i + 1])] for i in non_target]
            for level, item in fibers[uid].items():
                registered = positive_cpu[item['id']]
                positive_views = item['arms'][arm]['views']
                positive = registered['arms'][arm]
                if (any(positive_views[i] != raw_views[i] or registered['native_chunks'][arm][i] != parts[i] for i in non_target)
                        or any(positive[name] != receipt[name] for name in dose.LAYOUT)
                        or not item['expected'] or not item['competitor'] or item['expected'] == item['competitor']):
                    raise ValueError(f'The zero and {level}/8 dose do not share the exact non-target pictures and BF16: {uid}/{arm}')
                # Replay a second actual stock pack to independently check the frozen visual-only RoPE and chunk hashes.
                batch, actual = dose.WORKER.stock_pack_images([read_rgb(view) for view in positive_views], item['prompt'], *cfg, local_visual_k=(8, 8))
                if actual != positive or BASE.visual_positions(batch, actual, cfg) != (rope, registered['native_chunks'][arm]):
                    raise ValueError(f'The actual positive-dose processor input or native visual position changed: {uid}/{arm}')
        frozen_groups.append({**{name: source[name] for name in META}, 'id': uid, 'source_request_ids': {
                                  '0': uid, **{str(level): item['id'] for level, item in fibers[uid].items()}},
                              'non_target_image_indices_zero_based': non_target, 'non_target_bf16_sha256': chunks,
                              'non_target_merged_visual_row_intervals': windows})
    if torch.cuda.is_initialized():
        raise ValueError('Scorer registration may use only CPU stock processor')
    prep = OUT / 'preparation'
    prep.mkdir(parents=True, exist_ok=False)
    script = Path(copy2(__file__, prep / Path(__file__).name))
    roster = prep / 'comparison_registry.json'
    architecture = Path(getfile(Qwen3VLVisionModel)).resolve()
    plan = Path(copy2(DURABLE_PLAN, prep / DURABLE_PLAN.name))
    save(roster, {'study': 'All matched zero/25/100 original/graded group triples', 'source_pins': {k: v[2] for k, v in PANEL.items()},
                  'visual_scope': 'Independently repacked 48 original zero-dose arms and 96 positive arms; preserved exact whole/non-target pixels and BF16, matching prompts and mRoPE. Native vision implementation is pinned for independent cu_seqlens image segmentation; frozen GPU ledgers contain whole-stream, not per-image stream hashes.',
                  'paired_parent_count': len({row['parent'] for row in frozen_groups}), 'registered_groups_each_dose': 16,
                  'actual_requests_by_dose': {str(level): 48 for level in LEVELS}, 'model_outcomes_read': 0, 'gpu_requests': 0,
                  'vision_implementation_sha256': sha(architecture), 'rows': frozen_groups})
    files = [script, roster, plan, architecture, *(path / 'freeze.json' for path, _, _ in PANEL.values())]
    save(prep / 'freeze.json', {'files': [pin(path) for path in files]})
    print(verify_freeze(prep), roster, flush=True)


def audited_ledgers():
    # A failed or partial original ledger cannot change membership or produce a partial logical result.
    for label, (path, loader, pin_id) in PANEL.items():
        status_path = path / 'status.json'
        if not status_path.is_file():
            raise FileNotFoundError(f'Terminal status required before reading any answer: {label}: {status_path}')
        terminal = read(status_path)
        digest, stage, *_ = loader(path)
        if terminal['stage'] != 'complete' or terminal['counts'] != stage['expected_counts'] or digest != pin_id:
            raise ValueError(f'Full terminal ledger required before reading any answer: {label}')
    outputs, audit = {}, {}
    for name, (path, loader, pin_id) in PANEL.items():
        with patch.object(dose.WORKER.qwen3, 'CAP', dose.CAP):
            _, rows, _, _, report = BASE.auditor.audit(path, panel_loader=loader, require_untruncated=False, layout_reference_arm=LOW)
        if report['run_freeze_sha256'] != pin_id:
            raise ValueError(f'Audited ledger identity changed: {name}')
        outputs[name], audit[name] = rows, report
    return outputs, audit


def score_group(group, ledgers):
    expected, rival = [BASE.score.numeric(group[key], '') for key in ('expected', 'competitor')]
    if None in (expected, rival) or expected == rival:
        raise ValueError('The matched numeric answers must remain distinct and identifiable')
    results = {}
    for level in LEVELS:
        request = group['source_request_ids'][str(level)]
        source = group['source_dataset'] if level == 0 else 'positive'
        replies = ledgers[source][request]
        results[str(level)] = {arm: {'classification': dose.textocr.base.basis.classify(replies[arm], expected, rival),
                                     'answer': replies[arm]['answer'], 'truncated': replies[arm]['truncated'],
                                     'generated_tokens': replies[arm]['generated_tokens'],
                                     'actual_matched_donor_and_consumed_whole_stream_sha256': replies[arm]['consumed_streams_sha256'],
                                     'audit_scope': 'Actual whole streams checked per request; no across-dose per-slot GPU hashes in the source ledger.'}
                               for arm in ARMS}
    return {**group, 'dose_outcomes': results}


def summaries(rows, level):
    graded = []
    for row in rows:
        reply = row['dose_outcomes'][str(level)]
        graded.append({'parent': row['parent'], 'classification': {arm: response['classification'] for arm, response in reply.items()}})
    out = dose.summarize(graded)
    expanded = {}
    for label, group in (('both', (LOW, SHAM)), (LOW, (LOW,)), (SHAM, (SHAM,))):
        cells = []
        for source, scored in zip(rows, graded, strict=True):
            d = scored['classification']
            if all(d[arm] == 'own' for arm in group) and d[TRUE] == 'other_slot':
                cells.append({'id': source['id'], 'parent': source['parent'], 'image_order': source['image_order'],
                              'value_index': source['value_index'], 'asked': source['expected'], 'rival': source['competitor']})
        meters = defaultdict(set)
        for cell in cells:
            meters[cell['parent'], cell['value_index']].add(cell['image_order'])
        expanded[label] = {'observed_override_cells': cells, 'parents_with_same_value_override_in_both_orders':
                           sorted({parent for (parent, _), orders in meters.items() if orders == {'as_registered', 'reversed'}})}
    out['strict_directional_witnesses'] = expanded
    return out


def score():
    prep = OUT / 'preparation'
    digest = verify_freeze(prep)
    path = prep / 'comparison_registry.json'
    source = read(path)
    target = OUT / 'report.json'
    if target.exists() or sha(__file__) != sha(prep / Path(__file__).name):
        raise ValueError('Use the previously frozen scorer exactly once')
    ledgers, audited = audited_ledgers()
    linked = [score_group(group, ledgers) for group in source['rows']]
    summary = {}
    for label in dose.STRATA:
        rows = [row for row in linked if row['relative_scene_stratum'] == label]
        summary[label] = {str(level): {'all_orders': summaries(rows, level), 'by_order': {
            order: summaries([row for row in rows if row['image_order'] == order], level) for order in ('as_registered', 'reversed')}}
            for level in LEVELS}
    counts = Counter(row['relative_scene_stratum'] for row in linked)
    if counts != {dose.STRATA[0]: 8, dose.STRATA[1]: 4, dose.STRATA[2]: 4}:
        raise ValueError('Unexpected source proof or denominator change')
    save(target, {'analysis_input_freeze_sha256': digest, 'comparison_registry_sha256': sha(path), 'audits': audited,
                  'set_scope': 'Four external pages feasible diagnostic. Two natural 86-token signs, one 86-token photographed print page, one 79-token DUDE page. Original dataset question prompts are not part of this explicit-position comparison.',
                  'disclosure': 'Across dose, whole/non-target RGB and processor BF16 were identical. On GPU, all four complete donor/consumed streams are independently audited for each request. Across-dose identity of those streams at each protected image was not recovered from global hashes.',
                  'groups_each_dose': len(linked), 'groups_each_dose_by_stratum': dict(counts), 'total_scored_request_answers': len(linked) * 9,
                  'by_stratum_and_dose_eighths': summary, 'rows': linked})
    files = (target, prep / 'freeze.json', *(path / name for path, _, _ in PANEL.values()
                                             for name in ('status.json', 'requests.jsonl', 'runtime.json', 'gpu_gates.json')))
    save(OUT / 'freeze.json', {'files': [pin(path) for path in files]})
    print(verify_freeze(OUT), target, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    flags = cli.add_mutually_exclusive_group(required=True)
    flags.add_argument('--prepare', action='store_true')
    flags.add_argument('--score', action='store_true')
    (register if cli.parse_args().prepare else score)()


if __name__ == '__main__':
    main()
