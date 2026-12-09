"""Apply the preregistered TAT-DQA readout linkage to the cap-aware retry."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import operational_report
from scripts.rres_roi_readout import tatdqa_selective_digit_readout_score as score
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_v2_run as retry
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = score.OUT.with_name(score.OUT.name + '_v3')
PROBE_PIN = '02ef4efb550ebf1a55599d6849a208c230daff5e93d4bf84801466147829c136'
OLD_IMPLEMENTATION_PIN = '3008308fbbbc502c34b2df98e0a098dcdb522e746441b6d86fce7adaa9fe3f66'


def prepare():
    old = score.OUT / 'implementation'
    if (verify_freeze(score.PLAN) != score.PLAN_SHA or verify_freeze(old) != OLD_IMPLEMENTATION_PIN
            or sha(score.__file__) != sha(old / Path(score.__file__).name)):
        raise ValueError('Preserve the previously registered analysis and v1 scoring implementation')
    digest, _, items, _, _ = retry.panel(retry.RUN)
    if digest != PROBE_PIN:
        raise ValueError('Expected the exact-input cap-aware retry')
    _, originals, _ = retry.original.verified_source(retry.original.SOURCE)
    prep = OUT / 'implementation'
    prep.mkdir(parents=True, exist_ok=False)
    scripts = [Path(copy2(path, prep / Path(path).name)) for path in (__file__, score.__file__)]
    checks = prep / 'validation.json'
    save(checks, {'static_census': score.check_census(items, originals), 'synthetic_assertions': score.validate_logic(),
                  'ordinal_freeze_sha256': PROBE_PIN, 'protocol_freeze_sha256': score.PLAN_SHA,
                  'old_scoring_implementation_freeze_sha256': OLD_IMPLEMENTATION_PIN,
                  'reached_cap_expected_class': 'indeterminate_ordinal', 'new_model_outcomes_read': 0, 'gpu_requests': 0})
    deps = (checks, *scripts, score.PLAN / 'freeze.json', old / 'freeze.json',
            retry.original.RUN / 'freeze.json', retry.original.SOURCE / 'freeze.json', retry.RUN / 'freeze.json')
    save(prep / 'freeze.json', {'files': [pin(path) for path in deps]})
    print(verify_freeze(prep), checks, flush=True)


def audit_first_attempt():
    old_path = retry.original.RUN / 'requests.jsonl'
    retry_path = retry.RUN / 'requests.jsonl'
    first, failed = {}, []
    with old_path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[field] for field in ('kind', 'id', 'arm', 'repeat'))
            if row['status'] == 'complete' and key not in first and not failed:
                first[key] = row
            elif row['status'] == 'failed' and key not in first:
                failed.append(key)
            else:
                raise ValueError(f'Invalid first-attempt sequence at {key}')
    terminal = read(retry.original.RUN / 'status.json')
    found = {'qa': sum(key[0] == 'qa' for key in first), 'gate': sum(key[0] == 'gate' for key in first)}
    if terminal['stage'] != 'failed' or terminal['counts'] != found or len(failed) != 1:
        raise ValueError('The existing partial run must preserve its only terminal failure')
    later = operational_report.load_rows(retry_path)
    for key, row in first.items():
        if key not in later or not all(retry.WORKER.qwen3.equal_fields(row, later[key], retry.WORKER.REPLAY).values()):
            raise ValueError(f'A complete v1 response changed during the cap-aware retry: {key}')
    resolved = later[failed[0]]
    if not resolved['truncated'] or resolved['generated_tokens'] != retry.WORKER.qwen3.CAP:
        raise ValueError('The first-attempt failure did not replay as a cap-reached response')
    return {'first_ledger_sha256': sha(old_path), 'verified_prior_qa': found['qa'],
            'verified_prior_gates': found['gate'], 'prior_failed_request_observed_at_cap': failed[0],
            'cap_tokens': resolved['generated_tokens']}


def run():
    prep = OUT / 'implementation'
    checksum = verify_freeze(prep)
    if (verify_freeze(score.PLAN) != score.PLAN_SHA
            or any(sha(path) != sha(prep / Path(path).name) for path in (__file__, score.__file__))):
        raise ValueError('Analysis implementation changed after binding v2')
    target = OUT / 'report.json'
    if target.exists():
        raise FileExistsError(target)
    source = retry.original.SOURCE
    registries = ((retry.RUN, retry.panel), (source, retry.original.source_panel.panel))
    for folder, _ in registries:
        status = folder / 'status.json'
        if not status.is_file() or read(status)['stage'] != 'complete':
            raise RuntimeError(f'Requires completed audited ledger: {folder}')
    ordinal_result, original_result = [score.auditor.audit(folder, panel_loader=panel, require_untruncated=False,
                                                           layout_reference_arm=score.LOW) for folder, panel in registries]
    items, ordinal, _, _, a = ordinal_result
    originals, qa, _, _, b = original_result
    if a['run_freeze_sha256'] != PROBE_PIN or b['run_freeze_sha256'] != retry.original.SOURCE_PIN:
        raise ValueError('Unexpected ledger identity')
    replay = audit_first_attempt()
    rows = score.score_groups(items, originals, ordinal, qa)
    groups = {'combined_descriptive': rows, 'primary_86': [r for r in rows if r['actual_visual_k'] == 86],
              'sensitivity_80': [r for r in rows if r['actual_visual_k'] == 80]}
    save(target, {'implementation_freeze_sha256': checksum, 'protocol_freeze_sha256': score.PLAN_SHA,
                  'scope': 'The preregistered descriptive analysis on the exact cap-aware retry. All 48 visual groups are retained.',
                  'stock_audits': {'ordinal': a, 'original_qa': b}, 'first_attempt_replay': replay,
                  'capped_ordinal_requests': sum(row['truncated'] for family in ordinal.values() for row in family.values()),
                  'gpu_requests': 0, 'whole_page_enhancement_outcome_reads': 0,
                  'panels': {name: {'all_orders': score.summarize(group),
                                    'by_order': {order: score.summarize([row for row in group if row['image_order'] == order])
                                                 for order in retry.original.source_panel.ORDERS}}
                             for name, group in groups.items()},
                  'visual_stream_matched_groups': len(rows), 'rows': rows})
    deps = [target, prep / 'freeze.json', retry.original.RUN / 'requests.jsonl', retry.original.RUN / 'status.json',
            *(folder / name for folder, _ in registries for name in ('requests.jsonl', 'status.json', 'runtime.json', 'gpu_gates.json'))]
    save(OUT / 'freeze.json', {'files': [pin(path) for path in deps]})
    print(verify_freeze(OUT), target, flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--score', action='store_true')
    (prepare if cli.parse_args().prepare else run)()


if __name__ == '__main__':
    main()
