"""Execute the field qualification, matched training, and paired native evaluation."""

from argparse import ArgumentParser
from collections import defaultdict
import itertools
import json
import os
from pathlib import Path
import time
import traceback
import unicodedata

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .protocol import ARMS, CONFIG, RUN, VARIANTS, VIEWS, load_manifest
from .runtime import Runtime
from .training import choose_teachers, get_teacher_targets, rank, train


def field_normalize(text):
    normalized = unicodedata.normalize('NFKC', text).casefold().strip()
    return ' '.join(normalized.rstrip('.!?').split())


def family_results(rows):
    results = defaultdict(lambda: {'native': {}, 'up': {}})
    for row in rows:
        results[row['id']][row['view']][row['variant']] = row['correct']
    if any(set(variants) != set(VARIANTS)
           for family in results.values() for variants in family.values()):
        raise ValueError('Field family lacks a full paired check')
    return dict(results)


def family_summary(families):
    values = list(families.values())
    native = [all(family['native'].values()) for family in values]
    up = [all(family['up'].values()) for family in values]
    return {
        'families': len(values), 'native_pass': sum(native), 'up_pass': sum(up),
        'rescued': sum(b and not a for a, b in zip(native, up)),
        'broken': sum(a and not b for a, b in zip(native, up)),
        'up_pass_native_base_miss': sum(b and not family['native']['base']
                                        for b, family in zip(up, values)),
    }


def records(journal, kind):
    cursor = journal.db.execute('SELECT payload_json FROM records WHERE kind=? ORDER BY record_id', (kind,))
    return [json.loads(row[0]) for row in cursor]


def export(run, journal, kind):
    rows = records(journal, kind)
    path = run / f'{kind}.jsonl'
    temporary = path.with_suffix('.jsonl.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    return rows


class Experiment:
    def __init__(self, run, journal, monitor):
        self.run = run
        self.journal = journal
        self.monitor = monitor
        self.last_training_observation = 0.
        self.manifest, self.ids = load_manifest(run)
        prior_deadline = journal.get('post_load_deadline_unix')
        if prior_deadline is not None and prior_deadline <= time.time():
            raise TimeoutError('Original post-load deadline already expired')
        self.runtime = Runtime()
        self.start = time.perf_counter()
        deadline_unix = prior_deadline or time.time() + CONFIG['post_load_seconds']
        self.deadline = self.start + deadline_unix - time.time()
        journal.put('post_load_deadline_unix', deadline_unix, immutable=True)
        save(run / 'runtime.json', self.runtime.base.metadata | {'projection': self.runtime.projection_metadata})

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError('Post-load deadline expired')

    def check_training(self):
        self.check()
        now = time.perf_counter()
        if now - self.last_training_observation >= 4.:
            if GPU.external(self.monitor.gpu.snapshot(), self.monitor.owner):
                self.wait_for_idle()
            self.last_training_observation = time.perf_counter()

    def wait_for_idle(self):
        self.check()
        wait_clear(self.monitor.gpu, owner=self.monitor.owner,
                   deadline=time.time() + self.deadline - time.perf_counter(), allow_ollama_unload=False)

    def infer(self, kind, item, arm, *, repeat=0, split=None, variant=None, view='native', field_item=None):
        cap = CONFIG['gate_cap'] if kind == 'gate' else CONFIG['timing_cap'] if kind in ('timing', 'warmup') else CONFIG['natural_cap']
        forced = kind in ('timing', 'warmup')
        key = self.journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            return
        max_attempts = CONFIG['timing_attempts'] if kind == 'timing' else 2
        for _ in range(self.journal.attempt_count(key), max_attempts):
            self.check()
            before = self.monitor.sample()
            if GPU.external(before, self.monitor.owner):
                self.wait_for_idle()
                before = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                native = self.runtime.answer(field_item or item, view=view, cap=cap, forced=forced,
                                             deadline=self.deadline)
            except BaseException as error:
                self.journal.finish(attempt, key, item, {'error': repr(error), 'traceback': traceback.format_exc()},
                                    'request_exception', False)
                raise
            after = self.monitor.sample()
            resource = self.monitor.competition(before['unix'], after['unix'])
            result = {name: item[name] for name in ('id', 'parent', 'dataset')}
            result.update(arm=arm, prediction=native['text'], repeat=repeat, cap=cap, native=native,
                          resource=resource)
            if kind == 'gate':
                target = field_item['training_answer']
                result.update(split=split, variant=variant, view=view, target=target,
                              correct=field_normalize(native['text']) == field_normalize(target))
            self.journal.finish(attempt, key, item, result, 'returned_unvalidated', False)
            if (native['status'] != 'complete' or native['deadline_exceeded_on_return']
                    or not all(native['runtime_integrity'].values()) or native['vision_encode_count'] != 1
                    or native['actual_keep_tokens'] != native['initial_visual_tokens']):
                self.journal.mark_unqualified(attempt, 'native_integrity_failure')
                raise ValueError(f'Invalid native request {kind}/{item["id"]}/{arm}')
            if kind == 'timing' and (resource['resource_competed'] or not resource['resource_sample_count']):
                self.journal.mark_unqualified(attempt, 'competed_or_unobserved_timing')
                continue
            self.journal.qualify(attempt, key, item)
            return
        raise RuntimeError(f'Request exhausted its attempts: {key}')

    def hardware_gates(self):
        path = self.run / 'gpu_gates.json'
        if path.exists() and read(path)['passed']:
            return
        rows = []
        for item in self.manifest['gate'][:2]:
            self.check_training()
            result = self.runtime.audit_gate(item, item['training_answer'], deadline=self.deadline)
            rows.append(result)
            save(path, {'passed': len(rows) == 2 and all(row['passed'] for row in rows), 'items': rows})
            if not result['passed']:
                raise ValueError(f'GPU identity gate failed: {result["checks"]}')

    def field_stage(self, split, items):
        for index, item in enumerate(items):
            for variant in VARIANTS:
                for view in VIEWS:
                    self.infer('gate', item, f'{variant}:{view}', split=split, variant=variant,
                               view=view, field_item=item['variants'][variant])
            if index % 4 == 0 or index + 1 == len(items):
                status(self.run, f'field_{split}', completed=index + 1, expected=len(items),
                       count=self.journal.counts())
        rows = [row for row in export(self.run, self.journal, 'gate') if row['split'] == split]
        paired = defaultdict(dict)
        for row in rows:
            paired[row['id'], row['variant']][row['view']] = row['native']['view_audit']
        if len(paired) != len(items) * len(VARIANTS):
            raise ValueError('Unexpected number of field variant pairs')
        for key, view in paired.items():
            if view['native']['delivered_rgb_sha256'] != view['up']['low_rgb_sha256']:
                raise ValueError(f'Native/teacher RGB ancestry mismatch: {key}')
        return family_results(rows)

    def qualify_teachers(self):
        independent = family_summary(self.field_stage('gate', self.manifest['gate']))
        result = {'independent': independent, 'train': None, 'decision': 'hold'}
        path = self.run / 'gate_summary.json'
        if (independent['up_pass'] < CONFIG['min_independent_teacher_passes']
                or independent['rescued'] < CONFIG['min_independent_rescues']):
            result['reason'] = 'insufficient_independent_field_transfer'
            save(path, result)
            return None
        save(path, result | {'decision': 'training_panel_qualification'})
        families = self.field_stage('train', [item for item in self.manifest['train'] if item.get('variants')])
        selection = choose_teachers(families)
        result['train'] = family_summary(families) | {'selection': selection}
        if len(selection['screened']) < CONFIG['min_screened_train']:
            result['reason'] = 'insufficient_screened_training_families'
        elif selection['direct'] == selection['screened']:
            result['reason'] = 'direct_and_screened_exposures_identical'
        else:
            result['decision'] = 'run_training'
        save(path, result)
        return selection if result['decision'] == 'run_training' else None

    def evaluate(self, trained):
        torch = self.runtime.torch
        weights = {'stock': self.runtime.projection_state()}
        for arm, record in trained.items():
            if sha(record['checkpoint']) != record['checkpoint_sha256']:
                raise ValueError(f'Checkpoint changed before evaluation: {arm}')
            weights[arm] = torch.load(record['checkpoint'], map_location='cpu', weights_only=True)
        ordered = tuple(itertools.permutations(ARMS))
        timing_ids = sorted(self.manifest['timing'], key=lambda uid: rank(f'timing/{uid}'))
        for arm in ARMS:
            self.runtime.load_projection(weights[arm])
            self.infer('warmup', self.ids[timing_ids[0]], arm)
        for repeat in range(CONFIG['timing_repeats']):
            for index, uid in enumerate(timing_ids):
                for arm in ordered[(repeat * len(timing_ids) + index) % len(ordered)]:
                    self.runtime.load_projection(weights[arm])
                    self.infer('timing', self.ids[uid], arm, repeat=repeat)
                status(self.run, 'timing', count=self.journal.counts())
        export(self.run, self.journal, 'timing')
        qa_items = [item for role in ('test', 'chart', 'chart_color') for item in self.manifest[role]]
        qa_items.sort(key=lambda item: rank(f'qa/{item["id"]}'))
        for arm in ARMS:
            self.runtime.load_projection(weights[arm])
            for index, item in enumerate(qa_items):
                self.infer('qa', item, arm)
                if index % 16 == 0 or index + 1 == len(qa_items):
                    status(self.run, 'qa', arm=arm, completed=index + 1, expected=len(qa_items),
                           count=self.journal.counts())
        export(self.run, self.journal, 'qa')
        counts = self.journal.counts()
        expected = {'gate': 6 * (len(self.manifest['gate']) + sum(bool(item.get('variants')) for item in self.manifest['train'])),
                    'warmup': len(ARMS), 'timing': len(ARMS) * len(timing_ids) * CONFIG['timing_repeats'],
                    'qa': len(ARMS) * len(qa_items)}
        if counts != expected:
            raise ValueError(f'Incorrect complete roster: {counts}, expected {expected}')


def run_worker(run):
    monitor = journal = experiment = None
    try:
        digest = verify_freeze(run)
        if read(run / 'protocol.json') != CONFIG:
            raise ValueError('Frozen protocol differs from executable')
        journal = Journal(run / 'requests.sqlite')
        journal.put('freeze_sha256', digest, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(GPU(), run / 'resource.jsonl', os.getpid())
        monitor.thread.start()
        status(run, 'loading', freeze_sha256=digest)
        experiment = Experiment(run, journal, monitor)
        status(run, 'gpu_gates', count=journal.counts())
        experiment.hardware_gates()
        selection = experiment.qualify_teachers()
        if selection is not None:
            teacher = get_teacher_targets(experiment.runtime, run, experiment.ids, selection, experiment.check_training)
            trained = train(experiment.runtime, run, experiment.manifest, experiment.ids,
                            teacher, selection, experiment.check_training)
            experiment.evaluate(trained)
        decision = 'hold' if selection is None else 'evaluated'
        status(run, 'gpu_complete', decision=decision, count=journal.counts(), exit_code=0,
               post_load_seconds=time.perf_counter() - experiment.start)
    except BaseException as error:
        status(run, 'failed', count=journal.counts() if journal else {}, error=repr(error),
               traceback=traceback.format_exc())
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    run_worker(parser.parse_args().run.resolve())
