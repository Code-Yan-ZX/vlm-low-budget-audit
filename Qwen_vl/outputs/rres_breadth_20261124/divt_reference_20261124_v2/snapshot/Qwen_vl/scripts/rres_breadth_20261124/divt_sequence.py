"""Run the two frozen LLaVA references once their authorized GPU turn arrives."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
from subprocess import check_output, run, STDOUT
import sys
import time

from scripts.rres_repair.common import read, save, sha

from .divt_reference import SPECS, verified_checkpoint, verify_source


def empty_gpu():
    listing = check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    return not listing.strip()


def wait_turn(output, adapt_log, deadline):
    previous = None
    while time.monotonic() < deadline:
        checkpoints = all((output / f'{arm}_checkpoint.json').is_file() for arm in SPECS)
        exits = re.findall(r'AdaptVision(?: v2)? worker exit (\d+)', adapt_log.read_text(errors='replace')) if adapt_log.exists() else []
        state = (checkpoints, exits[-1] if exits else None)
        if state != previous:
            print(f'Checkpoint manifests complete={state[0]} and AdaptVision exit={state[1]}', flush=True)
            previous = state
        if checkpoints and exits and empty_gpu():
            time.sleep(5)
            if empty_gpu():
                return state[1]
        time.sleep(5)
    raise TimeoutError('The ordered LLaVA turn did not become ready inside its wait budget')


def reuse_completed(arm, output, previous):
    if previous is None or not (previous / f'{arm}_completion.json').is_file():
        return None
    completion_name = f'{arm}_completion.json'
    requests_name = f'{arm}_requests.jsonl'
    completion = read(previous / completion_name)
    old_runner = previous / 'snapshot/Qwen_vl/scripts/rres_breadth_20261124/divt_reference.py'
    plan = read(output / 'plan.json')
    if (completion['arm'] != arm or completion['source_revision'] != SPECS[arm]['source_revision']
            or completion['plan_sha256'] != sha(output / 'plan.json')
            or completion['checkpoint_manifest_sha256'] != sha(output / f'{arm}_checkpoint.json')
            or completion['request_sha256'] != sha(previous / requests_name)
            or completion['runner_sha256'] != sha(old_runner)):
        raise ValueError(f'Completed {arm} provenance changed across runs')
    with (previous / requests_name).open(encoding='utf-8') as handle:
        records = [json.loads(line) for line in handle]
    keys = {(row['kind'], row['id'], row['repeat']) for row in records}
    expected = {('warmup', plan['timing_ids'][0], 0)}
    expected.update(('timing', uid, repeat) for uid in plan['timing_ids'] for repeat in range(plan['timing_repeats']))
    expected.update(('qa', item['id'], 0) for item in plan['items'])
    if (len(records) != completion['records'] or len(records) != len(keys) or keys != expected
            or any(row['kind'] != 'qa' and row['generated_tokens'] != plan['timing_output_tokens'] for row in records)):
        raise ValueError(f'Completed {arm} output does not satisfy the original length and count contract')
    for name in (completion_name, requests_name):
        target = output / name
        if target.exists():
            raise FileExistsError(target)
        shutil.copyfile(previous / name, target)
    return {'source_run': str(previous), 'source_completion_sha256': sha(previous / completion_name),
            'source_runner_sha256': completion['runner_sha256'], 'verified_requests': len(records)}


def launch(output, adapt_log, budget, previous):
    source_root = Path(__file__).resolve().parents[2]
    freeze = output / 'runner_freeze.json'
    frozen = read(freeze)
    if any(sha(Path(record['path'])) != record['sha256'] for record in frozen['files']):
        raise ValueError('A frozen reference runner file changed')
    with (output / 'reference_sequence.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = output / 'sequence_status.json'
        save(status, {'state': 'waiting', 'pid': os.getpid(), 'freeze_sha256': sha(freeze)})
        adapt_exit = wait_turn(output, adapt_log, time.monotonic() + budget)
        print(f'AdaptVision exit {adapt_exit}; A40 empty at both preflight checks', flush=True)
        env = os.environ | {'CUDA_VISIBLE_DEVICES': '0', 'HF_HUB_OFFLINE': '1', 'PYTHONPATH': str(source_root)}
        command = [sys.executable, '-B', '-u', '-m', 'scripts.rres_breadth_20261124.divt_reference',
                   '--out', str(output)]
        exits, reused = {}, {}
        for arm in SPECS:
            verified_checkpoint(arm, output)
            verify_source(arm)
            prior = reuse_completed(arm, output, previous)
            if prior:
                reused[arm] = prior
                exits[arm] = 0
                save(output / 'cross_run_reuse.json', reused)
                print(f'{arm} reused after verified previous complete output', flush=True)
                continue
            save(status, {'state': 'running', 'arm': arm, 'pid': os.getpid(), 'exits': exits})
            with (output / f'{arm}_worker.log').open('x') as stream:
                completed = run(command + ['--action', 'run', '--arm', arm], cwd=source_root,
                                env=env, stdout=stream, stderr=STDOUT)
            exits[arm] = completed.returncode
            print(f'{arm} worker exit {completed.returncode}', flush=True)
        if all(code == 0 for code in exits.values()):
            with (output / 'summary.log').open('x') as stream:
                completed = run(command + ['--action', 'summary'], cwd=source_root,
                                env=env | {'CUDA_VISIBLE_DEVICES': ''}, stdout=stream, stderr=STDOUT)
            exits['analysis'] = completed.returncode
            print(f'Reference analysis exit {completed.returncode}', flush=True)
        save(status, {'state': 'complete' if all(code == 0 for code in exits.values()) else 'failed',
                      'pid': os.getpid(), 'exits': exits, 'adaptvision_exit': int(adapt_exit),
                      'freeze_sha256': sha(freeze), 'reused': reused})
        return 0 if all(code == 0 for code in exits.values()) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--adapt-log', type=Path, required=True)
    parser.add_argument('--wait-seconds', type=int, default=3600)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    raise SystemExit(launch(args.out.resolve(), args.adapt_log.resolve(), args.wait_seconds,
                            args.previous.resolve() if args.previous is not None else None))
