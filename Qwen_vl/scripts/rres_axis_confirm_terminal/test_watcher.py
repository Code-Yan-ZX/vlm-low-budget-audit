import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).with_name('watcher.py')
spec = importlib.util.spec_from_file_location('axis_terminal_watcher', SOURCE)
watcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watcher)


class WatcherTest(unittest.TestCase):
    def fixture(self, root, status):
        run = root / 'run'
        run.mkdir()
        (run / 'freeze.json').write_text('{}')
        digest = hashlib.sha256((run / 'freeze.json').read_bytes()).hexdigest()
        (run / 'launch.json').write_text(json.dumps({'pid': 123, 'freeze_sha256': digest}))
        (run / 'stage.json').write_text(json.dumps({'expected_counts': {'qa': 4}}))
        (run / 'status.json').write_text(json.dumps(status))
        return run, root / 'monitor'

    def test_status_gates(self):
        expected = {'qa': 4096}
        self.assertEqual(watcher.classify({'stage': 'qa'}, expected, True), 'running')
        self.assertEqual(watcher.classify({'stage': 'qa'}, expected, False), 'orphaned')
        self.assertEqual(watcher.classify({'stage': 'failed'}, expected, True), 'failed')
        complete = {'stage': 'inference_complete', 'counts': expected}
        self.assertEqual(watcher.classify(complete, expected, True), 'waiting_worker_exit')
        self.assertEqual(watcher.classify(complete, expected, False), 'ready')
        self.assertEqual(watcher.classify({'stage': 'inference_complete', 'counts': {}},
                                          expected, False), 'invalid_complete_counts')

    def test_atomic_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'monitor'
            watcher.record(output, 'failed', detail='reason')
            self.assertEqual(watcher.read_json(output / 'status.json')['state'], 'failed')
            self.assertFalse((output / 'status.json.tmp').exists())

    def test_worker_pid_identity(self):
        class FakePath:
            def read_bytes(self):
                return b'python\0-m\0scripts.rres_axis_confirm.worker\0--run-dir\0/tmp/run\0'
        with patch.object(watcher, 'Path', return_value=FakePath()):
            self.assertTrue(watcher.process_is_worker(1, '/tmp/run'))
            self.assertFalse(watcher.process_is_worker(1, '/tmp/other'))

    def test_report_uses_cpu_and_frozen_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, out = root / 'run', root / 'monitor'
            (run / 'snapshot/Qwen_vl').mkdir(parents=True)
            (run / 'analysis').mkdir()
            out.mkdir()
            def fake_run(command, **kwargs):
                self.assertEqual(kwargs['cwd'], run / 'snapshot/Qwen_vl')
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(command[2:4], ['-m', 'scripts.rres_axis_confirm.report'])
                (run / 'analysis/report.json').write_text('{}')
                return type('Result', (), {'returncode': 0})()
            with patch.object(watcher.subprocess, 'run', side_effect=fake_run):
                self.assertEqual(watcher.run_report(run, out, '/python'), 0)
            self.assertEqual(watcher.read_json(out / 'status.json')['state'], 'report_complete')

    def test_failure_never_runs_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run, out = self.fixture(Path(directory), {'stage': 'failed', 'error': 'budget expired'})
            with patch.object(watcher, 'process_is_worker', return_value=False), \
                 patch.object(watcher, 'run_report') as report:
                self.assertEqual(watcher.main(['--run-dir', str(run), '--out-dir', str(out)]), 1)
                report.assert_not_called()
            self.assertEqual(watcher.read_json(out / 'status.json')['worker_status']['error'],
                             'budget expired')

    def test_only_clean_complete_runs_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run, out = self.fixture(Path(directory), {'stage': 'inference_complete', 'counts': {'qa': 4}})
            with patch.object(watcher, 'process_is_worker', return_value=False), \
                 patch.object(watcher, 'run_report', return_value=0) as report:
                self.assertEqual(watcher.main(['--run-dir', str(run), '--out-dir', str(out)]), 0)
                report.assert_called_once()

    def test_timeout_never_runs_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run, out = self.fixture(Path(directory), {'stage': 'qa'})
            with patch.object(watcher, 'process_is_worker', return_value=True), \
                 patch.object(watcher, 'run_report') as report:
                self.assertEqual(watcher.main(['--run-dir', str(run), '--out-dir', str(out),
                                               '--poll-seconds', '0.01', '--timeout-seconds', '0.02']), 1)
                report.assert_not_called()
            self.assertEqual(watcher.read_json(out / 'status.json')['state'], 'monitor_timeout')


if __name__ == '__main__':
    unittest.main()
