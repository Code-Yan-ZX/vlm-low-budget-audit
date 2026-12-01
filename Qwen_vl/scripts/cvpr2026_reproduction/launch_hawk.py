"""Wait a bounded time for an idle compute GPU, then run the frozen panel once."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'Qwen_vl/outputs/cvpr2026_reproduction/run_20261118'


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def main():
    state = RUN / 'gpu_launch_v1.json'
    if state.exists():
        raise FileExistsError('Do not start a second owner or silently repeat a launch')
    start = time.monotonic()
    stable = 0
    write(state, {'stage': 'waiting_gpu', 'pid': os.getpid(), 'max_wait_seconds': 900,
                  'started_unix': time.time()})
    while time.monotonic() - start < 900:
        lines = subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader'], text=True).strip()
        free_mib = int(subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
        observation = {'unix': time.time(), 'wait_seconds': time.monotonic() - start,
                       'compute_processes': lines, 'free_mib': free_mib}
        with (RUN / 'gpu_wait_v1.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(observation) + '\n')
            f.flush()
        stable = stable + 1 if not lines and free_mib >= 24576 else 0
        if stable >= 2:
            break
        time.sleep(15)
    else:
        write(state, {'stage': 'blocked_gpu_busy', 'wait_seconds': time.monotonic() - start,
                      'last_observation': observation, 'finished_unix': time.time(),
                      'GPU_model_loads': 0, 'QA': 0,
                      'queue': 'No future launch remains after this bounded wait'})
        return
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = [sys.executable, '-B', str(Path(__file__).with_name('run_hawk_v2.py'))]
    write(state, {'stage': 'running', 'pid': os.getpid(), 'wait_seconds': time.monotonic() - start,
                  'command': command, 'started_unix': time.time()})
    with (RUN / 'hawk_gpu_v1.log').open('x', encoding='utf-8') as log:
        child = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        write(state, {'stage': 'running', 'pid': os.getpid(), 'worker_pid': child.pid,
                      'command': command, 'started_unix': time.time()})
        try:
            code = child.wait(timeout=4200)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            code = -1
    write(state, {'stage': 'worker_finished', 'exit_code': code,
                  'finished_unix': time.time(), 'no_followup_queue': True})


if __name__ == '__main__':
    main()
