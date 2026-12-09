"""Retry the exact ordered-numeral roster, retaining responses that reach the cap."""

from argparse import ArgumentParser
from functools import partial
from inspect import Parameter, signature
from pathlib import Path
from shutil import copy2, copytree
import subprocess
from unittest.mock import patch

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout import tatdqa_selective_digit_transcribe_qwen3_run as original
from scripts.rres_roi_readout.stroke_filter_prepare import pin


V1_PIN = '6d32f1e25a3cb155d440796c8f25cf3d6bcdcea1dbe03cd6ddc04314d7da3637'
GENERATOR_PIN = 'd4eaa6bfe0fb6cd7b56d95112b7245042527de9782b77fab34cbdd144ac33e7c'
GENERATOR_REL = 'Qwen_vl/scripts/rres_budget_boundary/qwen3_collision.py'
POLICY = 'explicit_cap_admission_with_truncated_status_and_stock_integrity_checks'
RUN = original.RUN.with_name(original.RUN.name + '_v2')
MODULE = 'scripts.rres_roi_readout.tatdqa_selective_digit_transcribe_qwen3_v2_run'
WORKER = original.worker


def command(run, action):
    return [str(WORKER.qwen3.PYTHON), '-B', '-u', '-m', MODULE, '--run-dir', str(run), f'--{action}']


def validate_generator():
    generator = Path(WORKER.qwen3.__file__)
    flag = signature(WORKER.qwen3.generate).parameters.get('allow_truncated')
    if (sha(generator) != GENERATOR_PIN or flag is None or flag.kind is not Parameter.KEYWORD_ONLY
            or flag.default is not False or WORKER.qwen3.CAP != 2048):
        raise ValueError('Wrong stock Qwen3 cap-aware generation adapter or signature')


def panel(run):
    digest, stage, items, proof, window = original.panel(run)
    if (stage['retry_of_freeze_sha256'] != V1_PIN or stage['generation_cap_policy'] != POLICY
            or stage['qwen3_generator_source_sha256'] != GENERATOR_PIN
            or sha(run / 'snapshot' / GENERATOR_REL) != GENERATOR_PIN):
        raise ValueError('The cap-admission or source adapter identity changed')
    prev = Path(stage['input_panel'])
    if (sha(prev / 'freeze.json') != V1_PIN or sha(prev / 'processor.json') != stage['processor_report_sha256']
            or sha(prev / 'manifest.json') != stage['manifest_sha256']
            or stage['gate_fixtures'] != read(prev / 'stage.json')['gate_fixtures']):
        raise ValueError('Retry does not preserve original RGB/BF16 inputs, prompt and gate roster')
    return digest, stage, items, proof, window


def freeze(run, reference):
    validate_generator()
    if run.exists():
        raise FileExistsError(run)
    digest, prior_stage, _, _, _ = original.panel(reference)
    if digest != V1_PIN:
        raise ValueError('Expected the immutable original 144-request ordinal CPU panel')
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / n for n in ('manifest.json', 'processor.json', 'stage.json'))
    for target in (mp, pp):
        copy2(reference / target.name, target)
    save(sp, {**prior_stage, 'input_panel': str(reference), 'retry_of_freeze_sha256': V1_PIN,
              'generation_cap_policy': POLICY, 'qwen3_generator_source_sha256': GENERATOR_PIN})
    snap = run / 'snapshot'
    copytree(reference / 'snapshot', snap)
    copy2(WORKER.qwen3.__file__, snap / GENERATOR_REL)
    copy2(__file__, snap / 'Qwen_vl/scripts/rres_roi_readout' / Path(__file__).name)
    source = read(reference / 'freeze.json')['files']
    entries = {row['path']: row for row in source if not Path(row['path']).is_relative_to(reference / 'snapshot')}
    added = (mp, pp, sp, reference / 'freeze.json', *(path for path in snap.rglob('*') if path.is_file()))
    entries.update({str(path): pin(path) for path in added})
    save(run / 'freeze.json', {'files': [entries[key] for key in sorted(entries)]})
    checksum, *_ = panel(run)
    snapshot_code = snap / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=snapshot_code,
                   env=dict(environment(snapshot_code), CUDA_VISIBLE_DEVICES=''), check=True)
    print(f'Exact-input cap-aware retry freezes 144 requests and four gates: {checksum}', flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    cli.add_argument('--input-panel', type=Path, default=original.RUN)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ('freeze-only', 'cpu-entrance', 'worker', 'report', 'start-frozen'):
        flags.add_argument(f'--{flag}', action='store_true')
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run, args.input_panel.resolve(strict=True))
    elif args.cpu_entrance:
        validate_generator()
        WORKER.cpu_entrance(run, panel_loader=panel)
    elif args.worker:
        validate_generator()
        with patch.object(WORKER.qwen3, 'generate', partial(WORKER.qwen3.generate, allow_truncated=True)):
            WORKER.execute(run, panel_loader=panel)
    elif args.report:
        panel(run)
        original.report(run)
    else:
        checksum, *_ = panel(run)
        execute_bound(run, checksum, command(run, 'worker'), command(run, 'report'),
                      'Qwen3 original 12-page exact-visual ordered numeral retry', post_load_seconds=original.SECONDS)


if __name__ == '__main__':
    main()
