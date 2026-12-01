"""Run the three frozen experiments and retain every request attempt."""

from argparse import ArgumentParser
import hashlib
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.resources import GPU, wait_clear
from scripts.hawk_full.storage import Journal
from scripts.rres_repair.common import read, save, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .protocol import CONFIG, DEPLOY, RUN, SCOPES_ARMS, STOCK, expected, order, read_roster
from .report import check_stroke_pair, inputs_match
from .runtime import Runtime


class Experiment:
    def __init__(self, run, journal, monitor):
        self.run, self.journal, self.monitor = run, journal, monitor
        self.manifest, self.items = read_roster(run)
        self.runtime = Runtime()
        self.started = time.perf_counter()
        absolute = journal.get('post_load_deadline_unix', time.time() + CONFIG['post_load_seconds'])
        self.deadline = self.started + absolute - time.time()
        journal.put('post_load_deadline_unix', absolute, immutable=True)
        save(run / 'runtime.json', self.runtime.engine.metadata)

    def check(self):
        if time.perf_counter() >= self.deadline:
            raise TimeoutError('Original post-load deadline expired')

    def wait_idle(self):
        self.check()
        wait_clear(self.monitor.gpu, owner=self.monitor.owner,
                   deadline=time.time() + self.deadline - time.perf_counter(), allow_ollama_unload=False)

    def invoke(self, kind, item, arm, repeat=0):
        forced = kind in ('gate', 'timing', 'warmup')
        cap = CONFIG['timing_cap'] if forced else CONFIG['qa_cap']
        key = self.journal.key(kind, item, arm, repeat, cap)
        if self.journal.has(key):
            return self.read_record(key)
        attempts = CONFIG['timing_attempts'] if kind in ('timing', 'gate') else 2
        for _ in range(self.journal.attempt_count(key), attempts):
            self.check()
            pre = self.monitor.sample()
            if GPU.external(pre, self.monitor.owner):
                self.wait_idle()
                pre = self.monitor.sample()
            attempt = self.journal.begin(key)
            try:
                result, view = self.runtime.answer(item, arm, cap, forced=forced,
                                                   identity=kind == 'gate', deadline=self.deadline)
                first = result.pop('first_logits_cpu', None)
                if first is not None:
                    data = first.contiguous().view(self.runtime.torch.uint8).numpy().tobytes()
                    view['first_logits_sha256'] = hashlib.sha256(data).hexdigest()
                    view['first_logits_finite'] = bool(self.runtime.torch.isfinite(first).all())
            except BaseException as error:
                self.journal.finish(attempt, key, item,
                                    {'error': repr(error), 'traceback': traceback.format_exc()},
                                    'request_exception', False)
                raise
            post = self.monitor.sample()
            resource = self.monitor.competition(pre['unix'], post['unix'])
            record = {field: item[field] for field in ('id', 'parent', 'dataset', 'role')}
            record.update(arm=arm, repeat=repeat, cap=cap, prediction=result['text'], native=result,
                          view=view, resource=resource)
            self.journal.finish(attempt, key, item, record, 'returned_unvalidated', False)
            if (result['status'] != 'complete' or result['deadline_exceeded_on_return']
                    or not all(result['runtime_integrity'].values()) or result['keep_ratio'] != 1.
                    or result['actual_keep_tokens'] != result['initial_visual_tokens']
                    or view['vision_calls'] != 1 or view.get('first_logits_finite') is False):
                self.journal.mark_unqualified(attempt, 'native_integrity_failure')
                raise ValueError(f'Native integrity failed for {item["id"]}/{arm}')
            if kind in ('timing', 'gate') and (resource['resource_competed'] or not resource['resource_sample_count']):
                self.journal.mark_unqualified(attempt, 'competed_or_unobserved')
                continue
            self.journal.qualify(attempt, key, item)
            return record
        raise RuntimeError(f'Request exhausted attempts: {key}')

    def read_record(self, key):
        import json

        result = self.journal.db.execute('SELECT payload_json FROM records WHERE kind=? AND id=? AND arm=? AND repeat=? AND cap=?', key)
        return json.loads(result.fetchone()[0])

    def gates(self):
        path = self.run / 'gpu_gates.json'
        gates = []
        for item in (self.manifest['text'][0], self.manifest['chart'][0]):
            results = {arm: self.invoke('gate', item, arm) for arm in (*DEPLOY, 'up2', 'pos_identity')}
            stock, identity = results[STOCK], results['pos_identity']
            for arm, result in results.items():
                inputs_match(arm, result, stock)
                if arm.startswith('pos_'):
                    audit = result['view']['operator']
                    if (audit['global_block_indices'] != audit['invoked_global_blocks']
                            or audit['window_index_calls'] != 1 or audit['llm_position_overrides']):
                        raise ValueError('Position intervention touched the wrong stages')
            if (identity['view']['first_logits_sha256'] != stock['view']['first_logits_sha256']
                    or identity['native']['raw_generated_ids'] != stock['native']['raw_generated_ids']
                    or identity['native']['runtime'] != stock['native']['runtime']):
                raise ValueError('Stock position identity failed')
            fused = results['fused']['view']
            if not fused['projection_gate']['passed'] or fused['operator']['calls'] != 1:
                raise ValueError('Fused projection does not match the explicit reference')
            check_stroke_pair(results['strokes'], results['stroke_control'])
            self.check()
            gates.append({'id': item['id'], 'arm_count': len(results), 'passed': True,
                          'views': {arm: row['view'] for arm, row in results.items()}})
            save(path, gates)
        if self.journal.counts().get('gate') != 24:
            raise ValueError('Expected 24 qualified GPU gates')

    def timing(self):
        manifest = self.manifest
        identities = order(manifest['timing'], 'request-order/timing')
        up = set(manifest['up_timing'])
        for arm in (*DEPLOY, 'up2'):
            self.invoke('warmup', self.items[identities[0]], arm)
        for repeat in range(CONFIG['timing_repeats']):
            for index, uid in enumerate(identities):
                arms = DEPLOY if uid not in up else (*DEPLOY, 'up2')
                offset = index % len(arms)
                arms = arms[offset:] + arms[:offset]
                if repeat % 2:
                    arms = tuple(reversed(arms))
                for arm in arms:
                    self.invoke('timing', self.items[uid], arm, repeat)
                status(self.run, 'timing', count=self.journal.counts(), expected=expected(manifest))

    def quality(self):
        up = set(self.manifest['up_new'])
        for role in ('mechanism', 'text', 'chart', 'chart_color'):
            uids = order((row['id'] for row in self.manifest[role]), f'request-order/{role}')
            for index, uid in enumerate(uids, 1):
                arms = SCOPES_ARMS[role]
                if uid in up:
                    arms = (*arms, 'up2')
                records = {arm: self.invoke('qa', self.items[uid], arm) for arm in order(arms, f'qa/{uid}')}
                for arm, result in records.items():
                    inputs_match(arm, result, records[STOCK])
                if 'stroke_control' in records:
                    check_stroke_pair(records['strokes'], records['stroke_control'])
                if index % 4 == 0 or index == len(uids):
                    status(self.run, f'qa_{role}', complete_questions=index, expected_questions=len(uids),
                           count=self.journal.counts(), expected=expected(self.manifest))


def execute(run):
    journal = monitor = None
    try:
        digest = verify_freeze(run)
        if read(run / 'protocol.json') != CONFIG:
            raise ValueError('Frozen experiment contract changed')
        journal = Journal(run / 'requests.sqlite')
        journal.put('freeze_sha256', digest, immutable=True)
        journal.interrupt_orphans()
        monitor = Monitor(GPU(), run / 'resource.jsonl', os.getpid())
        monitor.thread.start()
        status(run, 'loading', freeze_sha256=digest)
        experiment = Experiment(run, journal, monitor)
        status(run, 'gpu_gates', expected=expected(experiment.manifest))
        experiment.gates()
        status(run, 'timing', count=journal.counts(), expected=expected(experiment.manifest))
        experiment.timing()
        experiment.quality()
        required = expected(experiment.manifest) | {'gate': 24}
        counts = journal.counts()
        if counts != required:
            raise ValueError(f'Incomplete frozen roster: {counts}, expected {required}')
        status(run, 'gpu_complete', count=counts, exit_code=0, post_load_seconds=time.perf_counter()-experiment.started)
    except BaseException as error:
        status(run, 'failed', count=journal.counts() if journal else {}, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        if monitor:
            monitor.close()
        if journal:
            journal.close()


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=RUN)
    execute(parser.parse_args().run.resolve())
