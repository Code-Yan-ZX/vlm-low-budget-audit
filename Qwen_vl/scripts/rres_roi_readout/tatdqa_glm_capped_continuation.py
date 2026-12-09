"""Complete capped GLM traces under a separate, prefixed-answer protocol."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback
from types import SimpleNamespace

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_glm_run as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = native.ROOT
PLAN = ROOT / 'cpu_tatdqa_glm_capped_continuation_plan_20261203'
RUN = ROOT / 'tatdqa_glm_capped_continuation_20261203'
DOC = Path(__file__).resolve().parents[3] / 'docs/rres_roi_glm_capped_continuation_20261203.md'
MODULE = 'scripts.rres_roi_readout.tatdqa_glm_capped_continuation'
OLD = {'unedited': '7a1f8249d23fa41ff0ac9d4b43fd63e3c92a021b0bc9109fb4c30a1121f0127c',
       'edited': '3bb583f610ecbab90abf2ef2f310cfe4b0d53bb2e665993bba3366726f30cb57'}
BEGIN_THINK, END_THINK, BEGIN_ANSWER, END_ANSWER = 151345, 151346, 151347, 151348
CAP, SECONDS = 24, 1000
STUDY = 'glm_retained_thinking_trace_answer_continuation'
glm, stock = native.glm, native.stock


def register(directory):
    directory.mkdir(exist_ok=False)
    code = Path(copy2(__file__, directory / Path(__file__).name))
    files = [code, Path(copy2(DOC, directory / DOC.name))]
    for role, digest in OLD.items():
        origin = native.OUT / role
        if verify_freeze(origin) != digest:
            raise ValueError('Original GLM role input changed')
        files.append(origin / 'freeze.json')
    save(directory / 'plan.json', {'native': OLD, 'model_answers_read_for_policy': 0, 'training': False,
                                    'original_cap': native.CAP, 'answer_cap': CAP,
                                    'close_think_open_answer': [END_THINK, BEGIN_ANSWER]})
    files.append(directory / 'plan.json')
    save(directory / 'freeze.json', {'files': [pin(path) for path in files]})
    print(verify_freeze(directory), flush=True)


def native_bundle(directory, role):
    freeze, stage, items, proof = native.panel(directory)
    state = read(directory / 'status.json')
    rows = [json.loads(line) for line in (directory / 'requests.jsonl').read_text().splitlines()]
    expected = list(native.schedule(stage, items))
    if (freeze != OLD[role] or state['stage'] != 'complete' or state['freeze_sha256'] != freeze
            or state['counts'] != {'gate': 4, 'probe': 132} or len(items) != 44
            or [(r['kind'], r['id'], r['arm'], r['repeat']) for r in rows] != expected):
        raise ValueError(f'Expected both technical and observational completion for GLM {role}')
    return items, proof, {(r['id'], r['arm']): r for r in rows if r['kind'] == 'probe'}


def continuation(row, image_id):
    if not row['truncated'] or not row['cap_reached'] or not row['answer_absent']:
        return None
    ids = row['generated_token_ids']
    if (len(ids) != native.CAP or ids.count(BEGIN_THINK) != 1 or any(token in ids for token in (image_id, END_ANSWER))
            or row['eos_reached']):
        return None
    if END_THINK not in ids and BEGIN_ANSWER not in ids:
        return 'close_thought', [END_THINK, BEGIN_ANSWER], []
    if ids.count(END_THINK) == 1 and ids.count(BEGIN_ANSWER) == 1 and ids.index(END_THINK) < ids.index(BEGIN_ANSWER):
        return 'existing_answer', [], ids[ids.index(BEGIN_ANSWER) + 1:]
    return None


def extended_packet(item, arm, old, prefix, config):
    _, model_config, torch, cls = config
    batch, receipt = native.pack(item, arm, config)
    if receipt != old:
        raise ValueError('Original GLM ordinal prompt no longer matches its frozen processor receipt')
    rope = SimpleNamespace(config=model_config)
    original, mask = batch.input_ids, batch.attention_mask
    base_pos, _ = cls.get_rope_index(rope, input_ids=original, image_grid_thw=batch.image_grid_thw, attention_mask=mask)
    batch['input_ids'] = torch.cat((original, torch.tensor([prefix], dtype=original.dtype)), dim=1)
    batch['attention_mask'] = torch.cat((mask, mask.new_ones((1, len(prefix)))), dim=1)
    position, delta = cls.get_rope_index(rope, input_ids=batch.input_ids, image_grid_thw=batch.image_grid_thw,
                                         attention_mask=batch.attention_mask)
    receipt = {**receipt, **stock.tensor_identities(batch, position, delta, torch)}
    if (not torch.equal(position[..., :original.shape[-1]], base_pos)
            or int((batch.input_ids == model_config.image_token_id).sum()) != item['actual_visual_k']
            or any(receipt[key] != old[key] for key in (*native.VISUAL, 'packed_vision_rows'))):
        raise ValueError('Continuation altered original position IDs or native visual bytes')
    return batch, receipt


def runtime_config(directory):
    cfg = glm.initialize(read(directory / 'processor.json'))
    cfg[2].set_num_threads(2)
    tokens = {token: cfg[0].tokenizer.decode([token], skip_special_tokens=False) for token in
              (BEGIN_THINK, END_THINK, BEGIN_ANSWER, END_ANSWER)}
    if list(tokens.values()) != ['<think>', '</think>', '<answer>', '</answer>']:
        raise ValueError('Local delimiter token IDs differ from the inherited GLM vocabulary')
    return cfg


def role_plan(directory, role, cfg):
    items, proof, rows = native_bundle(directory, role)
    restored, original = [], []
    for item in items:
        for arm in native.ARMS:
            old = rows[item['id'], arm]
            if (not all(old['runtime_integrity'].values()) or old['seed'] != proof['cases'][item['id']]['seed']
                    or old['status'] != 'complete'):
                raise ValueError('Original packet did not complete its native technical verification')
            uid = f'{role}/{item["id"]}/{arm}'
            original.append({'id': uid, 'role': role, 'original_id': item['id'], 'arm': arm,
                             'parent': item['parent'], 'group': item['source_group_id'], 'image_order': item['image_order'],
                             'k': item['actual_visual_k'], 'printed': item['printed_expected'], 'foil': item['other_printed'],
                             'native_class': native.classify(item, old)})
            branch = continuation(old, cfg[1].image_token_id)
            if branch is None:
                continue
            method, marker, answer_prefix = branch
            prefix = [*old['generated_token_ids'], *marker]
            packet = proof['cases'][item['id']]['arms'][arm]
            _, rec = extended_packet(item, arm, packet, prefix, cfg)
            seed = int.from_bytes(sha256(f'glm-answer-continuation/{uid}'.encode()).digest()[:4], 'big')
            restored.append({'id': uid, 'source': item, 'old_packet': packet, 'arm': arm, 'seed': seed,
                             'method': method, 'prefix': prefix, 'answer_prefix': answer_prefix, 'processor': rec})
    if cfg[2].cuda.is_initialized():
        raise ValueError('Continuation preparation unexpectedly touched CUDA')
    return restored, original


def prepare(run, plan):
    plan_sha = verify_freeze(plan)
    if sha(plan / Path(__file__).name) != sha(Path(__file__)):
        raise ValueError('Use the registered, pre-outcome continuation implementation')
    sources = {name: native.OUT / name for name in OLD}
    cfg = runtime_config(sources['unedited'])
    items, native_rows = [], []
    for role, path in sources.items():
        added, existing = role_plan(path, role, cfg)
        items.extend(added)
        native_rows.extend(existing)
    if len(items) < 2 or len(native_rows) != 264:
        raise ValueError('Expected two rehearsal fixtures and a complete native denominator')
    run.mkdir(exist_ok=False)
    manifest = run / 'manifest.json'
    files = [plan / 'freeze.json', manifest]
    for source in sources.values():
        files.extend(source / name for name in ('freeze.json', 'requests.jsonl', 'status.json', 'runtime.json'))
    gates = [items[0]['id'], items[-1]['id']]
    runtime = sources['unedited'] / 'processor.json'
    save(manifest, {'study_kind': STUDY, 'preregistered_plan': plan_sha, 'native_rows': native_rows, 'items': items,
                    'runtime_processor': str(runtime), 'training': False, 'cap': CAP, 'gates': gates,
                    'expected_counts': {'gate': 4, 'continuation': len(items)}})
    snapshot = run / 'snapshot'
    copytree(sources['unedited'] / 'snapshot', snapshot)
    name = Path(__file__).name
    copy2(__file__, snapshot / 'Qwen_vl/scripts/rres_roi_readout' / name)
    copy2(plan / DOC.name, snapshot / 'navigation' / DOC.name)
    pins = {row['path']: row for path in sources.values() for row in read(path / 'freeze.json')['files']
            if not Path(row['path']).is_relative_to(path / 'snapshot')}
    files.extend(path for path in snapshot.rglob('*') if path.is_file())
    pins.update({str(path): pin(path) for path in files})
    save(run / 'freeze.json', {'files': [pins[key] for key in sorted(pins)]})
    work = snapshot / 'Qwen_vl'
    subprocess.run(command(run, 'cpu-entrance'), cwd=work, env=dict(environment(work), CUDA_VISIBLE_DEVICES=''), check=True)
    print(verify_freeze(run), 'continuation inputs', len(items), flush=True)


def command(run, mode):
    return [str(glm.PYTHON), '-B', '-u', '-m', MODULE, mode, '--run-dir', str(run)]


def panel(run):
    checksum = verify_freeze(run)
    manifest = read(run / 'manifest.json')
    items = manifest['items']
    if (manifest['study_kind'] != STUDY or manifest['training'] or manifest['cap'] != CAP
            or len(manifest['native_rows']) != 264 or len({row['id'] for row in items}) != len(items)
            or manifest['expected_counts'] != {'gate': 4, 'continuation': len(items)}
            or manifest['gates'] != [items[0]['id'], items[-1]['id']]):
        raise ValueError('Continuation input contract changed')
    return checksum, manifest


def inputs(row, cfg):
    packet, expected = extended_packet(row['source'], row['arm'], row['old_packet'], row['prefix'], cfg)
    if expected != row['processor']:
        raise ValueError('Continuation stock packet differs from the frozen rehearsal')
    return packet, expected


def cpu_entrance(run):
    _, manifest = panel(run)
    cfg = runtime_config(Path(manifest['runtime_processor']).parent)
    for row in manifest['items']:
        inputs(row, cfg)
    assert not cfg[2].cuda.is_initialized()
    print('CPU replay', len(manifest['items']), flush=True)


def final_answer(row, result, processor):
    ids = result['generated_token_ids']
    if result['truncated'] or not ids or ids[-1] != END_ANSWER or set(ids[:-1]) & {BEGIN_THINK, END_THINK, BEGIN_ANSWER}:
        return '', 'remaining_missing'
    answer = processor.decode([*row['answer_prefix'], *ids[:-1]], skip_special_tokens=True,
                              clean_up_tokenization_spaces=False).strip()
    return answer, 'closed_answer' if answer else 'remaining_missing'


def worker(run):
    from transformers import Glm4vForConditionalGeneration

    digest, manifest = panel(run)
    cfg = runtime_config(Path(manifest['runtime_processor']).parent)
    processor, _, torch, _ = cfg
    counts, replays = Counter(), {}
    details = {'freeze_sha256': digest, 'training': False, 'study_kind': STUDY,
               'expected_counts': manifest['expected_counts']}
    status(run, 'loading', counts={}, **details)
    try:
        model, errors = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}, attn_implementation='sdpa',
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        model.eval().requires_grad_(False)
        if any(errors[key] for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')) or any(
                getattr(model.generation_config, key) != value for key, value in stock.DECODE.items()):
            raise RuntimeError('GLM weights or native sampler changed')
        torch.cuda.synchronize(model.device)
        deadline = time.perf_counter() + SECONDS
        lookup = {row['id']: row for row in manifest['items']}
        schedule = [('gate', lookup[uid]) for uid in manifest['gates'] for _ in range(2)]
        schedule.extend(('continuation', row) for row in manifest['items'])
        for kind, row in schedule:
            packet, expected = inputs(row, cfg)
            result = stock.generate(model, processor, torch, row['source'], row['arm'], packet, expected,
                                    row['seed'], deadline, max_new_tokens=CAP)
            if result['status'] != 'complete' or not all(result['runtime_integrity'].values()):
                raise RuntimeError('GLM answer continuation failed GPU input integrity or deadline')
            answer, outcome = final_answer(row, result, processor)
            record = {'id': row['id'], 'kind': kind, 'answer': answer, 'outcome': outcome, 'method': row['method'],
                      'actual_layout': result['actual_layout'], 'runtime_integrity': result['runtime_integrity'],
                      'generated_token_ids': result['generated_token_ids'], 'elapsed_seconds': result['elapsed_seconds']}
            replay = {key: record[key] for key in ('answer', 'generated_token_ids', 'actual_layout', 'outcome')}
            if kind == 'gate' or row['id'] in replays:
                if replay != replays.setdefault(row['id'], replay):
                    raise RuntimeError('Fixed continuation gate or its probe twin changed')
            append(run / 'requests.jsonl', record)
            counts[kind] += 1
            status(run, 'running', counts=dict(counts), **details)
        if dict(counts) != manifest['expected_counts']:
            raise ValueError('Incomplete prescribed continuation census')
        status(run, 'complete', counts=dict(counts), **details)
    except BaseException as error:
        status(run, 'failed', counts=dict(counts), error=repr(error), traceback=traceback.format_exc(), **details)
        raise


def report(run):
    digest, manifest = panel(run)
    state = read(run / 'status.json')
    if state['stage'] != 'complete' or state['counts'] != manifest['expected_counts'] or state['freeze_sha256'] != digest:
        raise ValueError('Only a terminal complete continuation can be summarized')
    ledger = [json.loads(line) for line in (run / 'requests.jsonl').read_text().splitlines()]
    mapped = {row['id']: row for row in ledger if row['kind'] == 'continuation'}
    sources = {row['id']: row for row in manifest['items']}
    if len(ledger) != len(sources) + 4 or len(mapped) != len(sources) or set(mapped) != set(sources):
        raise ValueError('Continuation result rows differ from the frozen census')
    categories, pairings = defaultdict(Counter), defaultdict(dict)
    rows = manifest['native_rows']
    for row in rows:
        uid = row['id']
        mode = 'native' if row['native_class'] not in {'truncated', 'absent'} else 'unresolved_native'
        final = row['native_class']
        if uid in mapped:
            sample = mapped[uid]
            final = native.classify(sources[uid]['source'], {'answer': sample['answer'], 'truncated': False,
                                                           'answer_absent': sample['outcome'] != 'closed_answer'})
            mode = 'continuation' if sample['outcome'] == 'closed_answer' else 'unresolved_continuation'
        row.update({'sensitivity_class': final, 'scope': mode})
        categories[f"{row['k']}/{row['role']}/{row['arm']}"][mode + '/' + final] += 1
        pairings[row['k'], row['role'], row['parent'], row['group'], row['image_order']][row['arm']] = final
    triplets = defaultdict(Counter)
    resolved = {'other_numeric', 'asked_value', 'other_value'}
    for (budget, role, _, _, order), pair in pairings.items():
        if set(pair) != set(native.ARMS):
            raise ValueError('A low/true/sham contrast lost its triplet')
        if not set(pair.values()) <= resolved:
            label = 'unresolved_triplet'
        elif pair[native.REAL] == 'other_value' and all(pair[arm] != 'other_value' for arm in (native.LOW, native.SHAM)):
            label = 'exact_rival_appears'
        else:
            label = 'no_exact_rival_appearance'
        triplets[f'{budget}/{role}/{order}'][label] += 1
    save(run / 'analysis/report.json', {'scope': STUDY, 'source_freeze': digest, 'outcomes': dict(categories),
                                      'triplet_counts': dict(triplets), 'original_and_sensitivity': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('register', 'prepare', 'cpu-entrance', 'worker', 'report', 'start-frozen'))
    cli.add_argument('--plan', type=Path, default=PLAN)
    cli.add_argument('--run-dir', type=Path, default=RUN)
    args = cli.parse_args()
    mode, run, plan = args.mode, args.run_dir.resolve(), args.plan.resolve()
    if mode == 'register':
        register(plan)
    elif mode == 'prepare':
        prepare(run, plan)
    elif mode == 'cpu-entrance':
        cpu_entrance(run)
    elif mode == 'worker':
        worker(run)
    elif mode == 'report':
        report(run)
    else:
        result, _ = panel(run)
        execute_bound(run, result, command(run, 'worker'), command(run, 'report'),
                      'GLM final answer after frozen truncated trace', post_load_seconds=SECONDS)
