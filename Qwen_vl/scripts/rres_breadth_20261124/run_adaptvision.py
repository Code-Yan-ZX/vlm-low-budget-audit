"""Freeze and run the author AdaptVision loop on 26 preregistered breadth items."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

try:
    from .adaptvision import ARMS, MODEL_REVISION, UPSTREAM_EVAL_SHA256, UPSTREAM_REVISION, AdaptVision
except ImportError:
    from adaptvision import ARMS, MODEL_REVISION, UPSTREAM_EVAL_SHA256, UPSTREAM_REVISION, AdaptVision


COUNTS = {'text_train': 6, 'text_val': 6, 'chart_color': 6, 'chart_general': 4, 'real': 4}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def git_blob_oid(path):
    data = path.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def verify(freeze, *, full_shards=False):
    for row in freeze['files']:
        path = Path(row['path'])
        if row.get('weights') and not full_shards:
            if [path.stat().st_size, path.stat().st_mtime_ns] != row['stat']:
                raise ValueError(f'Frozen weights changed: {path}')
        elif sha(path) != row['sha256']:
            raise ValueError(f'Frozen input changed: {path}')


def prepare(run, panel_path, model, author_script, tree_path, runtime_contract=None, prior_model_freeze=None):
    if (run / 'freeze.json').exists():
        raise FileExistsError(f'AdaptVision run already frozen: {run}')
    panel = read(panel_path)
    items = {item['id']: item for item in panel['items']}
    ids = [uid for group, count in COUNTS.items() for uid in panel['groups'][group][:count]]
    if len(set(ids)) != sum(COUNTS.values()):
        raise ValueError('AdaptVision expected 26 unique frozen breadth questions')
    if Counter(items[uid]['group'] for uid in ids) != COUNTS:
        raise ValueError('AdaptVision panel group counts differ from the declared subset')
    warmup = panel['groups']['text_train'][COUNTS['text_train']]
    if warmup in ids:
        raise ValueError('AdaptVision warmup overlaps the scored panel')
    input_fields = ('id', 'image_path', 'image_sha256', 'group', 'question', 'dataset', 'parent')
    roster = [{key: items[uid][key] for key in input_fields} for uid in [warmup, *ids]]
    frozen = []
    for item in roster:
        if item['group'] == 'real':
            # RealWorldQA stores the option list in prompt, outside question.
            question = items[item['id']]['prompt'].strip()
            if not all(marker in question for marker in ('Options:\nA. ', '\nB. ')):
                raise ValueError(f'Missing RealWorldQA options: {item["id"]}')
            item['author_question'] = question
        else:
            item['author_question'] = item['question']
        path = Path(item['image_path'])
        if sha(path) != item['image_sha256']:
            raise ValueError(f'Image differs from the shared frozen panel: {item["id"]}')
        if not any(row['path'] == str(path) for row in frozen):
            frozen.append({'path': str(path), 'sha256': item['image_sha256']})

    tree = read(tree_path)
    published_shards = sorted(entry['path'] for entry in tree if entry['path'].endswith('.safetensors'))
    local_shards = sorted({*read(model / 'model.safetensors.index.json')['weight_map'].values()})
    if len(published_shards) != 4 or published_shards != local_shards:
        raise ValueError('AdaptVision requires all four official model shards')
    prior_shards = {}
    if prior_model_freeze is not None:
        prior = read(prior_model_freeze)
        if prior['model_revision'] != MODEL_REVISION or Path(prior['model_path']) != model:
            raise ValueError('Prior model verification is for a different checkpoint')
        prior_shards = {row['path']: row for row in prior['files'] if row.get('weights')}
    model_files = [entry for entry in tree if entry['path'] not in ('README.md', '.gitattributes')]
    for entry in model_files:
        path = model / entry['path']
        stat = path.stat()
        weights = path.suffix == '.safetensors'
        if stat.st_size != entry['size']:
            raise ValueError(f'AdaptVision artifact size differs from published tree: {path}')
        old_row = prior_shards.get(str(path)) if weights else None
        if old_row is not None and (not old_row.get('checks_published_tree')
                                    or old_row['stat'] != [stat.st_size, stat.st_mtime_ns]):
            raise ValueError(f'AdaptVision shard differs from prior published checksum verification: {path}')
        digest = old_row['sha256'] if old_row is not None else sha(path)
        if 'lfs' in entry:
            if digest != entry['lfs']['oid']:
                raise ValueError(f'AdaptVision LFS SHA-256 mismatch: {path}')
        elif git_blob_oid(path) != entry['oid']:
            raise ValueError(f'AdaptVision Git blob hash mismatch: {path}')
        row = {'path': str(path), 'sha256': digest, 'checks_published_tree': True}
        if weights:
            row.update(weights=True, stat=[stat.st_size, stat.st_mtime_ns], prior_verified_sha256=old_row is not None)
        frozen.append(row)

    if sha(author_script) != UPSTREAM_EVAL_SHA256:
        raise ValueError('AdaptVision evaluator does not match the pinned author source')
    contract = read(runtime_contract) if runtime_contract is not None else None
    if contract is not None and (contract.get('cpu_preflight') != 'passed' or contract['model_path'] != str(model)):
        raise ValueError('AdaptVision runtime overlay must pass CPU preflight on this checkpoint')
    snapshot = run / 'snapshot'
    snapshot.mkdir()
    for source, name in (
        (Path(__file__).resolve(), 'run_adaptvision.py'),
        (Path(__file__).with_name('adaptvision.py').resolve(), 'adaptvision.py'),
        (author_script, 'author_vllm_adaptvision.py'),
        (tree_path, 'adaptvision_hf_tree.json'),
    ):
        destination = snapshot / name
        shutil.copyfile(source, destination)
        frozen.append({'path': str(destination), 'sha256': sha(destination)})
    if contract is not None:
        for row in contract['verified_files']:
            if sha(Path(row['path'])) != row['sha256']:
                raise ValueError(f'AdaptVision runtime overlay file changed: {row["path"]}')
            frozen.append(row)
        destination = snapshot / 'runtime_lock.json'
        shutil.copyfile(runtime_contract, destination)
        frozen.append({'path': str(destination), 'sha256': sha(destination)})
    if prior_model_freeze is not None:
        destination = snapshot / 'prior_weight_verification.json'
        shutil.copyfile(prior_model_freeze, destination)
        frozen.append({'path': str(destination), 'sha256': sha(destination)})
    share = {'path': str(panel_path), 'sha256': sha(panel_path)}
    plan = {
        'scored': roster[1:], 'warmup': roster[0], 'source_panel': share, 'arms': list(ARMS),
        'question_policy': 'RealWorldQA frozen option-bearing prompt; TextVQA and ChartQA raw question',
    }
    plan_path = run / 'panel.json'
    save(plan_path, plan)
    frozen.append({'path': str(plan_path), 'sha256': sha(plan_path)})
    freeze = {'files': frozen, 'created_at': utc_now(), 'model_path': str(model), 'model_revision': MODEL_REVISION,
              'author_code_revision': UPSTREAM_REVISION, 'author_eval_sha256': UPSTREAM_EVAL_SHA256,
              'runtime_contract': 'author 1600 maximum per round, natural outputs, one or two rounds, single A40 client'}
    if runtime_contract is not None:
        freeze['runtime_lock'] = str(snapshot / 'runtime_lock.json')
    save(run / 'freeze.json', freeze)
    save(run / 'status.json', {'phase': 'prepared', 'total': 78, 'scored_images': len(ids)})
    print(f'Frozen AdaptVision panel with {len(ids)} QA inputs and 3 arms: {run}')


def processes():
    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    return {int(row.strip()) for row in raw.splitlines() if row.strip()}


def require_exclusive_gpu():
    own = {os.getpid()}
    rows = [tuple(map(int, row.split())) for row in subprocess.check_output(['ps', '-e', '-o', 'pid=,ppid='], text=True).splitlines()]
    while True:
        current = own | {pid for pid, parent in rows if parent in own}
        if own == current:
            break
        own = current
    pids = processes()
    external = pids - own
    if external:
        raise RuntimeError(f'External GPU compute processes observed: {sorted(external)}')
    return sorted(pids)


def check_runtime(contract_path):
    if contract_path is None:
        return
    contract = read(Path(contract_path))
    if Path(sys.executable).resolve() != Path(contract['python_executable']):
        raise ValueError('Python executable differs from the frozen AdaptVision runtime')
    for name, expected in contract.get('environment', {}).items():
        if os.environ.get(name) != expected:
            raise ValueError(f'Environment variable differs from the frozen AdaptVision runtime: {name}')
    for package, expected in contract['packages'].items():
        module = find_spec(expected['module'])
        if version(package) != expected['version'] or module is None or module.origin != expected['origin']:
            raise ValueError(f'Runtime origin or package version differs from the frozen overlay: {package}')


def execute(run):
    freeze = read(run / 'freeze.json')
    if Path(__file__).resolve() != run / 'snapshot/run_adaptvision.py':
        raise ValueError('Execute the new AdaptVision run from its frozen snapshot')
    verify(freeze)
    check_runtime(freeze.get('runtime_lock'))
    plan = read(run / 'panel.json')
    pids = require_exclusive_gpu()
    records = run / 'records'
    records.mkdir(exist_ok=True)
    if any(records.iterdir()):
        raise FileExistsError('AdaptVision run already contains records. Preserve it and create a new run for any retry.')
    save(run / 'status.json', {'phase': 'model_load', 'started_at': utc_now(), 'pid': os.getpid(), 'gpu_pids': pids})
    model = AdaptVision(freeze['model_path'], run / 'snapshot/author_vllm_adaptvision.py')

    def request(item, arm, index, kind):
        before = require_exclusive_gpu()
        result = model.answer(item['image_path'], item['author_question'], arm)
        measurements = result['rounds']
        result.update(kind=kind, index=index, id=item['id'], parent=item['parent'], group=item['group'],
                      dataset=item['dataset'], round_count=len(measurements),
                      generated_tokens=sum(len(row['generated_ids']) for row in measurements),
                      observed_visual_prefill_tokens=sum(row['visual_prompt_token_count'] for row in measurements),
                      gpu_pids_before=before)
        save(records / f'{index:03d}.json', result)
        after = require_exclusive_gpu()
        result['gpu_pids_after'] = after
        save(records / f'{index:03d}.json', result)
        return result

    requests = []
    request(plan['warmup'], ARMS[0], 0, 'warmup')
    for item in plan['scored']:
        order = sorted(ARMS, key=lambda arm: hashlib.sha256(f'{item["id"]}/{arm}'.encode()).digest())
        for arm in order:
            result = request(item, arm, len(requests) + 1, 'qa')
            requests.append(result)
            save(run / 'status.json', {'phase': 'qa', 'completed': len(requests), 'total': 78, 'updated_at': utc_now()})
    verify(freeze)
    if len(requests) != 78:
        raise RuntimeError(f'AdaptVision run expected 78 requests but got {len(requests)}')
    save(run / 'results.json', {'records': requests, 'warmup': read(records / '000.json')})
    save(run / 'status.json', {'phase': 'complete', 'completed': 78, 'warmup': 1, 'finished_at': utc_now()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'execute', 'verify'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--panel', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--author-script', type=Path)
    parser.add_argument('--hf-tree', type=Path)
    parser.add_argument('--runtime-contract', type=Path)
    parser.add_argument('--prior-model-freeze', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.action == 'verify':
        verify(read(run / 'freeze.json'), full_shards=True)
        print(f'AdaptVision freeze verified, including full shard SHA-256: {run}')
        return
    if args.action == 'prepare':
        if any(path is None for path in (args.panel, args.model, args.author_script, args.hf_tree)):
            parser.error('prepare requires --panel, --model, --author-script and --hf-tree')
        run.mkdir(parents=True, exist_ok=True)
    with (run / 'owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'prepare':
            prepare(run, args.panel.resolve(), args.model.resolve(), args.author_script.resolve(),
                    args.hf_tree.resolve(),
                    runtime_contract=args.runtime_contract.resolve() if args.runtime_contract else None,
                    prior_model_freeze=args.prior_model_freeze.resolve() if args.prior_model_freeze else None)
            return
        try:
            execute(run)
        except Exception:
            status_path = run / 'status.json'
            previous = read(status_path) if status_path.exists() else None
            error = {'failed_at': utc_now(), 'traceback': traceback.format_exc(), 'previous_status': previous}
            save(run / 'failure.json', error)
            save(status_path, {'phase': 'failed', 'failed_at': error['failed_at'], 'previous_status': previous})
            raise


if __name__ == '__main__':
    main()
