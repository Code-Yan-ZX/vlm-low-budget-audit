"""Record an owned research worker and read-only SMI observations.

Exit status reports the worker process, never scientific completion. This
launcher neither terminates nor changes any other process. No model imports.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone


def query(command):
    try:
        row = subprocess.run(command, capture_output=True, text=True, timeout=5)
        return dict(exit_code=row.returncode, stdout=row.stdout, stderr=row.stderr)
    except Exception as exc:
        return dict(error=repr(exc))


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--workdir', required=True)
    p.add_argument('--cost-classification', required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        p.error('Provide a worker command after --')
    out = Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    shutil.copy2(source, out / 'launcher.py')
    gpu = ['nvidia-smi', '--query-gpu=timestamp,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw', '--format=csv,noheader']
    compute = ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']
    before = query(compute)
    write(out / 'preflight.json', dict(compute=before, gpu=query(gpu)))
    if before.get('exit_code') != 0 or before.get('stdout', '').strip():
        raise RuntimeError('No launch: compute ownership unavailable or another compute process present; no process changed')
    launch = dict(command=command, cwd=str(Path(a.workdir).resolve()), utc=datetime.now(timezone.utc).isoformat(),
        env={key: os.environ.get(key) for key in ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        launcher_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), cost_classification=a.cost_classification,
        git_head=query(['git', '-C', a.workdir, 'rev-parse', 'HEAD']),
        launcher_pid=os.getpid(), ownership='Only this child is launched; no other process is signalled')
    write(out / 'launch.json', launch)
    started = time.perf_counter()
    with (out / 'console.log').open('x') as console, (out / 'hardware_samples.jsonl').open('x') as samples:
        worker = subprocess.Popen(command, cwd=a.workdir, stdout=console, stderr=subprocess.STDOUT)
        write(out / 'worker.json', dict(pid=worker.pid, command=command))
        try:
            while True:
                sample = dict(utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started,
                    worker_pid=worker.pid, gpu=query(gpu), compute=query(compute))
                samples.write(json.dumps(sample, ensure_ascii=False)+'\n')
                samples.flush()
                code = worker.poll()
                if code is not None:
                    break
                time.sleep(1)
        except BaseException as exc:
            write(out / 'monitor_failure.json', dict(error=repr(exc), worker_pid=worker.pid,
                elapsed_seconds=time.perf_counter()-started, worker_not_signalled=True))
            raise
    result = dict(exit_code=code, launcher_wall_seconds=time.perf_counter()-started,
        worker_pid=worker.pid, monitoring_overhead='Included in launcher wall, overlaps child; not separately estimated or subtracted',
        scientific_completion='Must inspect worker result and audit exact planned keys; process exit alone is insufficient')
    write(out / 'resource.json', result)
    print(json.dumps(result), flush=True)
    sys.exit(code if code >= 0 else 128-code)


if __name__ == '__main__':
    main()
