"""CPU integration contracts for native Rres training and durable evaluation.

No pretrained model, NVML handle, CUDA device, or benchmark answer is loaded.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

QWEN = Path(__file__).resolve().parents[2]
if str(QWEN) not in sys.path:
    sys.path.insert(0, str(QWEN))

from scripts.rres_repair import common, runtime as runtime_module, training, worker
from scripts.rres_repair.qk_adapter import install, matched_random_units
from scripts.rres_repair.test_qk_adapter import Model
from scripts.hawk_full.storage import Journal


def native_result(cap=16):
    """Use the real Engine.answer names, especially output_token_ids."""
    prompt_ids = [1] + [99] * 256 + [2]
    return dict(status='complete', budget_interrupted=False,
                deadline_exceeded_on_return=False, runtime_integrity={'cache_ok': True},
                initial_visual_tokens=256, actual_keep_tokens=256,
                resolution_reference={'native_visual_tokens_without_encoding': 1280},
                generated_tokens=cap, output_token_ids=[3] * cap,
                raw_generated_ids=prompt_ids + [3] * cap,
                original_prompt_tokens=len(prompt_ids), kept_prompt_tokens=len(prompt_ids),
                input_ids_shape=[1, len(prompt_ids)], image_grid_thw=[[1, 32, 32]],
                pixel_values_shape=[1024, 1176], source_image_size=[1120, 896],
                source_image_mode='RGB', min_pixels=256 * 784, max_pixels=256 * 784,
                elapsed_seconds=.05, first_logits_seconds=.02,
                first_token_seconds=.025, text='test')


class Batch(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        if str(device) != 'cpu':
            raise AssertionError('CPU test attempted a non-CPU transfer')
        return self


class OfflineProcessor:
    def __init__(self):
        self.messages = None
        class Tokenizer:
            def __call__(self, answer, **kwargs):
                assert kwargs == {'add_special_tokens': False}
                return SimpleNamespace(input_ids=[6, 7] if answer != 'too_long' else list(range(129)))

            def convert_tokens_to_ids(self, token):
                assert token == '<|im_end|>'
                return 9
        self.tokenizer = Tokenizer()

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == {'tokenize': False, 'add_generation_prompt': True}
        self.messages = messages
        return ['rendered user prompt']

    def __call__(self, **kwargs):
        assert kwargs['text'] == ['rendered user prompt']
        return Batch(input_ids=torch.tensor([[1, 99, 99, 2]]),
                     attention_mask=torch.ones(1, 4, dtype=torch.long),
                     image_grid_thw=torch.tensor([[1, 32, 32]]),
                     pixel_values=torch.ones(4, 3))


class RuntimeContracts(unittest.TestCase):
    def new_runtime(self):
        value = runtime_module.Runtime.__new__(runtime_module.Runtime)
        value.torch = torch
        value.processor = OfflineProcessor()
        value.base = SimpleNamespace(device='cpu', smart_resize=lambda *args, **kwargs: (896, 1120),
                                     Image=SimpleNamespace(open=lambda path: nullcontext(SimpleNamespace(size=(200, 100)))),
                                     process_vision_info=lambda messages: (['image'], None))
        value.bank = value.frequency = value.frequency_hook = None
        value.active_arm = 'rres20'
        value._training_controls = False
        return value

    def test_prepare_preserves_prompt_and_appends_only_explicit_offline_targets(self):
        value = self.new_runtime()
        item = {'image_path': '/tmp/example.png', 'prompt': 'Read the label'}
        low = value.prepare(item, 'answer')
        self.assertEqual(low['prompt_length'], 4)
        self.assertEqual(low['native_visual_tokens'], 1280)
        self.assertEqual(low['targets'].tolist(), [[6, 7, 9]])
        self.assertEqual(low['inputs'].input_ids.tolist(), [[1, 99, 99, 2, 6, 7, 9]])
        self.assertEqual(low['inputs'].attention_mask.tolist(), [[1] * 7])
        image, text = value.processor.messages[0][0]['content']
        self.assertEqual(image['min_pixels'], 256 * 784)
        self.assertEqual(image['max_pixels'], 256 * 784)
        self.assertEqual(text['text'], item['prompt'])
        high = value.prepare(item, high=True)
        self.assertIsNone(high['targets'])
        image = value.processor.messages[0][0]['content'][0]
        self.assertEqual((image['min_pixels'], image['max_pixels']), (common.MIN_PIXELS, common.MAX_PIXELS))
        self.assertEqual(high['inputs'].input_ids.shape[1], 4)
        with self.assertRaises(ValueError):
            value.prepare(item, '')
        with self.assertRaises(ValueError):
            value.prepare(item, 'too_long')

    def test_answer_loss_projects_correct_causal_positions_and_keeps_gradients(self):
        value = self.new_runtime()
        hidden = torch.randn(1, 8, 5, requires_grad=True)
        head = nn.Linear(5, 13, bias=False)
        projected = []
        hook = head.register_forward_pre_hook(lambda module, args: projected.append(args[0]))
        calls = []
        value.model = SimpleNamespace(model=lambda **kwargs: (
            calls.append(kwargs) or SimpleNamespace(last_hidden_state=hidden)), lm_head=head)
        value.reset_hawk = lambda: calls.append('reset')
        targets = torch.tensor([[3, 4, 9]])
        inputs = Batch(input_ids=torch.arange(8).reshape(1, 8))
        prepared = dict(inputs=inputs, targets=targets, prompt_length=5)
        loss = value.loss(prepared)
        self.assertTrue(torch.equal(projected[0], hidden[:, 4:7]))
        expected = nn.functional.cross_entropy(head(hidden)[:, 4:7].float().reshape(-1, 13), targets.reshape(-1))
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        self.assertGreater(float(hidden.grad[:, 4:7].abs().sum()), 0)
        self.assertEqual(float(hidden.grad[:, :4].abs().sum() + hidden.grad[:, 7:].abs().sum()), 0)
        self.assertEqual(calls[0], 'reset')
        self.assertFalse(calls[1]['use_cache'])
        self.assertTrue(calls[1]['return_dict'])
        self.assertNotIn('labels', calls[1])
        hook.remove()
        with self.assertRaises(ValueError):
            value.loss({**prepared, 'targets': None})

    def test_answer_delegates_native_clock_deadline_and_schema_without_gold(self):
        value = self.new_runtime()
        events, captured = [], {}
        @contextmanager
        def context(item):
            events.append('context_enter')
            yield
            events.append('context_exit')
        def answer(*args, **kwargs):
            events.append('engine_answer')
            captured.update(args=args, kwargs=kwargs)
            return native_result(16)
        value.context = context
        value.base.answer = answer
        value.active_arm = 'qk_targeted'
        item = {'image_path': '/tmp/example.png', 'prompt': 'Read', 'training_answer': 'private'}
        result = value.answer(item, 16, True, gate=True, first=True, deadline=1234.5)
        self.assertEqual(events, ['context_enter', 'engine_answer', 'context_exit'])
        self.assertEqual(captured['args'], (item['image_path'], item['prompt']))
        self.assertEqual(captured['kwargs'], dict(variant='rres20', max_new_tokens=16,
            force_length=True, seed=20261118, gate_mode=True, return_first_logits=True, deadline=1234.5))
        self.assertEqual(result['repair_arm'], 'qk_targeted')
        self.assertIn('output_token_ids', result)

    def test_clear_adapter_restores_native_base_and_random_controls_match(self):
        value = self.new_runtime()
        value.model = Model()
        x = torch.randn(1, 4, 24)
        original = value.model(x).detach().clone()
        units = [(0, 0), (1, 2), (2, 1), (3, 3)]
        first = value.install_arm('qk_targeted', units=units)
        target_count = sum(p.numel() for p in first)
        for name, parameter in value.bank.named_parameters():
            if name.endswith('.B'):
                with torch.no_grad():
                    parameter.normal_(std=.1)
        value.bank.merge()
        old_bank = value.bank
        value.clear_adapter()
        self.assertTrue(old_bank.closed)
        self.assertIsNone(value.bank)
        self.assertTrue(torch.equal(original, value.model(x)))
        self.assertTrue(all(not p.requires_grad for p in value.model.parameters()))
        control = matched_random_units(value.model, units, common.SEED)
        second = value.install_arm('qk_random', units=control)
        self.assertEqual(target_count, sum(p.numel() for p in second))
        self.assertEqual(sorted(layer for layer, _ in units), sorted(layer for layer, _ in control))
        state = value.adapter_state()
        self.assertTrue(all(t.device.type == 'cpu' for t in state['parameters'].values()))
        value.clear_adapter()

    def test_validation_uses_merged_deployment_and_restores_on_failure(self):
        value = self.new_runtime()
        value.model = Model()
        value.bank = install(value.model, [(0, 0)], rank=8)
        value.model.train()
        item = dict(id='v', image_path='unused', prompt='unused')
        targets = {'v': {'training_answer': 'gold'}}
        value.prepare = lambda item, answer: {'targets': torch.tensor([[1, 2]])}
        value.context = lambda *args: nullcontext()
        seen = []
        def loss(prepared):
            seen.append((value.bank.merged, value.model.training, torch.is_grad_enabled()))
            return torch.tensor(2.)
        value.loss = loss
        mean, rows = training.validation(value, [item], targets, lambda: None)
        self.assertEqual((mean, rows[0]['answer_tokens']), (2., 2))
        self.assertEqual(seen, [(True, False, False)])
        self.assertFalse(value.bank.merged)
        self.assertTrue(value.model.training)
        def failure(prepared):
            raise RuntimeError('test validation failure')
        value.loss = failure
        with self.assertRaisesRegex(RuntimeError, 'test validation failure'):
            training.validation(value, [item], targets, lambda: None)
        self.assertFalse(value.bank.merged)
        self.assertTrue(value.model.training)
        value.bank.close()

    def test_validate_answer_accepts_real_fields_and_rejects_incomplete_results(self):
        item = {'native_visual_tokens': 1280}
        worker.validate_answer(item, native_result(), 16, True)
        for field, invalid in [('status', 'budget_interrupted'), ('budget_interrupted', True),
                               ('deadline_exceeded_on_return', True), ('runtime_integrity', {}),
                               ('actual_keep_tokens', 255), ('generated_tokens', 15)]:
            with self.subTest(field=field):
                result = native_result()
                result[field] = invalid
                with self.assertRaises((AssertionError, RuntimeError)):
                    worker.validate_answer(item, result, 16, True)
        result = native_result()
        result['resolution_reference']['native_visual_tokens_without_encoding'] = 1279
        with self.assertRaises(AssertionError):
            worker.validate_answer(item, result, 16, True)


class ToyTrainingRuntime:
    """A real optimizer/loss with an independently frozen base parameter."""
    def __init__(self):
        self.torch, self.base = torch, SimpleNamespace(device='cpu')
        self.model = nn.Linear(1, 1, bias=False).requires_grad_(False)
        self.bank = self.frequency = None
        self.model.weight.data.fill_(.25)

    def install_arm(self, arm, units=None):
        self.frequency = nn.Linear(1, 1, bias=False)
        nn.init.zeros_(self.frequency.weight)
        return list(self.frequency.parameters())

    def training_mode(self, enabled):
        self.model.train(enabled)

    def prepare(self, item, answer):
        return {'targets': torch.tensor([[int(answer)]]), 'target': float(answer)}

    def context(self, *args):
        return nullcontext()

    def loss(self, prepared):
        return (self.frequency(torch.ones(1, 1)) - prepared['target']).square().mean()

    def adapter_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.frequency.state_dict().items()}

    def clear_adapter(self):
        self.frequency = None


class PersistenceContracts(unittest.TestCase):
    def test_freeze_detects_bytes_and_prehashed_weight_stat_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            source, weight = run / 'source.py', run / 'weight.bin'
            source.write_text('original')
            weight.write_bytes(b'weights')
            stat = weight.stat()
            freeze = {'files': [dict(path=str(source), sha256=common.sha(source)),
                                 dict(path=str(weight), verified_weight_stat=True,
                                      size=stat.st_size, mtime_ns=stat.st_mtime_ns)]}
            common.save(run / 'freeze.json', freeze)
            expected = common.verify_freeze(run)
            self.assertEqual(expected, common.sha(run / 'freeze.json'))
            source.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Frozen dependency changed'):
                common.verify_freeze(run)
            source.write_text('original')
            weight.write_bytes(b'new weights')
            with self.assertRaisesRegex(ValueError, 'Previously hashed weight changed'):
                common.verify_freeze(run)

    def test_raw_return_is_durable_before_qualification_and_resume_is_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'results.sqlite'
            item = dict(id='q1', dataset='toy', parent='p1')
            journal = Journal(path)
            key = Journal.key('qa', item, 'rres20', 0, 2048)
            attempt = journal.begin(key)
            result = {**native_result(), **item, 'arm': 'rres20'}
            journal.finish(attempt, key, item, result, 'returned_unvalidated', False)
            self.assertFalse(journal.has(key))
            journal.close()
            journal = Journal(path)
            body = journal.db.execute('SELECT payload_json FROM attempts WHERE attempt_id=?', (attempt,)).fetchone()[0]
            self.assertIn('output_token_ids', body)
            journal.qualify(attempt, key, item)
            self.assertTrue(journal.has(key))
            with self.assertRaises(ValueError):
                journal.qualify(attempt, key, item)
            orphan = journal.begin(Journal.key('qa', {**item, 'id': 'q2'}, 'rres20', 0, 2048))
            self.assertEqual(journal.interrupt_orphans(), [orphan])
            journal.close()

    def test_real_optimizer_resume_matches_uninterrupted_and_preserves_initial_loss(self):
        fit = [dict(id=f'f{i}') for i in range(22)]
        val = [dict(id='v')]
        splits = dict(fit=fit, val=val)
        targets = {item['id']: {'training_answer': str(1 + i % 3)} for i, item in enumerate(fit)}
        targets['v'] = {'training_answer': '2'}
        def setup(path):
            common.save(path / 'data/protocol.json', {'test': 'tiny CPU optimizer contract'})
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(training, 'seed_everything', lambda lib: lib.manual_seed(common.SEED)), \
             patch.object(torch.cuda, 'get_rng_state_all', return_value=[]), \
             patch.object(torch.cuda, 'set_rng_state_all'):
            root = Path(directory)
            uninterrupted, resumed = root / 'full', root / 'resumed'
            setup(uninterrupted)
            setup(resumed)
            full = training.train_one(ToyTrainingRuntime(), uninterrupted, 'frequency_hf', splits, targets, {}, lambda: None)
            updates = resumed / 'training/frequency_hf/updates.jsonl'
            def interrupt():
                if updates.exists() and len(updates.read_text().splitlines()) >= 64:
                    raise InterruptedError('simulate owner interruption after durable step 64')
            with self.assertRaises(InterruptedError):
                training.train_one(ToyTrainingRuntime(), resumed, 'frequency_hf', splits, targets, {}, interrupt)
            latest = torch.load(resumed / 'training/frequency_hf/latest.pt', weights_only=False)
            self.assertEqual(latest['step'], 64)
            result = training.train_one(ToyTrainingRuntime(), resumed, 'frequency_hf', splits, targets, {}, lambda: None)
            full_state = torch.load(full['checkpoint'], weights_only=False)['adapter']
            resumed_state = torch.load(result['checkpoint'], weights_only=False)['adapter']
            self.assertTrue(torch.equal(full_state['weight'], resumed_state['weight']))
            self.assertEqual(full['validation_loss'], result['validation_loss'])
            initial = common.read(resumed / 'training/frequency_hf/validation_initial.json')['loss']
            self.assertEqual(result['initial_validation_loss'], initial)
            self.assertEqual(len(updates.read_text().splitlines()), 66)
            again = training.train_one(ToyTrainingRuntime(), resumed, 'frequency_hf', splits, targets, {}, lambda: None)
            self.assertEqual(result, again)
            Path(result['checkpoint']).write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'Completed training checkpoint changed'):
                training.train_one(ToyTrainingRuntime(), resumed, 'frequency_hf', splits, targets, {}, lambda: None)


class WorkerGateContracts(unittest.TestCase):
    def test_native_engine_output_schema_supports_all_zero_adapter_gates(self):
        # Imports remain CPU-only: do not construct the old Engine or GPU.
        engine_ast = ast.parse((QWEN / 'scripts/hawk_full/engine.py').read_text())
        result_keys = set()
        for node in ast.walk(engine_ast):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'result' for t in node.targets):
                if isinstance(node.value, ast.Dict):
                    result_keys.update(k.value for k in node.value.keys if isinstance(k, ast.Constant))
        self.assertTrue(set(native_result()) <= result_keys | {'runtime_integrity'})
        calls = []
        class FakeGPU:
            @staticmethod
            def external(observed):
                return []
        class FakeMonitor:
            def __init__(self, *args):
                self.thread = SimpleNamespace(start=lambda: None)
            def sample(self):
                return {'compute': []}
            def competition(self, *args):
                return {'resource_competed': False}
            def close(self):
                pass
        class FakeRuntime:
            def __init__(self):
                self.model = Model()
                self.torch = torch
                self.base = SimpleNamespace(metadata={})
                self.bank = None
            def install_arm(self, arm, checkpoint=None, units=None):
                self.arm = arm
                self.bank = SimpleNamespace(merge=lambda: None) if arm.startswith('qk_') else None
            def clear_adapter(self):
                self.bank = None
            def answer(self, item, cap, forced, **kwargs):
                self.assertions = kwargs
                calls.append((self.arm, kwargs))
                # NumPy cannot directly export BF16. Exercise the production
                # audit through actual BF16 logits, not a float32 stand-in.
                logits = torch.tensor([0., 1., -2., 3.5], dtype=torch.bfloat16)
                return {**native_result(cap), 'first_logits_cpu': logits}
        class GateComplete(Exception):
            pass
        resources = importlib.import_module('scripts.hawk_full.resources')
        telemetry = importlib.import_module('scripts.rres_repair.telemetry')
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            item = dict(id='q1', dataset='toy', parent='p1', native_visual_tokens=1280,
                        image_path='unused', prompt='unused')
            common.save(run / 'freeze.json', {'files': []})
            common.save(run / 'runtime_config.json', {'worker_wall_seconds': 1000})
            common.save(run / 'data/manifest.json', {'items': [item]})
            common.save(run / 'data/timing_manifest.json', {'items': [item]})
            with patch.object(telemetry, 'Monitor', FakeMonitor), \
                 patch.object(resources, 'GPU', FakeGPU), \
                 patch.object(runtime_module, 'Runtime', FakeRuntime), \
                 patch.object(training, 'train_all', side_effect=GateComplete), \
                 patch.object(worker, 'COUNTS', {'toy': 1}):
                with self.assertRaises(GateComplete):
                    worker.main(run)
            journal = Journal(run / 'results.sqlite')
            self.assertTrue(journal.get('initial_gates_passed'))
            self.assertEqual(journal.counts()['gate'], len(common.ARMS))
            started = journal.get('started_unix')
            self.assertTrue(all(call[1]['gate'] and call[1]['first'] for call in calls))
            self.assertTrue(all(call[1]['deadline'] > 0 for call in calls))
            journal.close()
            audit = [json.loads(line) for line in (run / 'gates/zero_identity.jsonl').read_text().splitlines()]
            self.assertEqual(len(audit), len(common.ARMS) - 1)
            # IEEE BF16 bit patterns, independently specified in little-endian
            # bytes: +0, +1, -2, +3.5. Casting to FP32 before hashing differs.
            expected_digest = hashlib.sha256(bytes.fromhex('0000803f00c06040')).hexdigest()
            for row in audit:
                self.assertEqual(row['first_logits_dtype'], 'torch.bfloat16')
                self.assertEqual(row['first_logits_shape'], [4])
                self.assertEqual(row['reference_logits_sha256'], expected_digest)
                self.assertEqual(row['actual_logits_sha256'], expected_digest)
                self.assertEqual(row['image_grid_thw'], [[1, 32, 32]])
                self.assertEqual(row['initial_visual_tokens'], 256)
            # Resuming does not reset the registered wall clock or reload a
            # model once the persisted worker deadline has been exhausted.
            common.save(run / 'runtime_config.json', {'worker_wall_seconds': -1})
            with patch.object(telemetry, 'Monitor', FakeMonitor), \
                 patch.object(resources, 'GPU', FakeGPU), \
                 patch.object(runtime_module, 'Runtime', side_effect=AssertionError('must not load')), \
                 patch.object(worker, 'COUNTS', {'toy': 1}):
                with self.assertRaisesRegex(TimeoutError, 'worker wall budget exhausted'):
                    worker.main(run)
            journal = Journal(run / 'results.sqlite')
            self.assertEqual(journal.get('started_unix'), started)
            self.assertEqual(journal.counts()['gate'], len(common.ARMS))
            journal.close()


if __name__ == '__main__':
    unittest.main()
