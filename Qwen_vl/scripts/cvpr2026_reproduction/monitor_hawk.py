"""Read-only GPU telemetry; never load CUDA or signal any process."""
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parents[2] / 'outputs/cvpr2026_reproduction/run_20261118'
owner = json.loads((RUN / 'hawk_attempt1/owner.json').read_text())['pid']
out = RUN / 'gpu_telemetry_v1.jsonl'
if out.exists():
    raise FileExistsError(out)
with out.open('x') as stream:
    for _ in range(300):
        try:
            os.kill(owner, 0)
        except ProcessLookupError:
            stream.write(json.dumps({'unix': time.time(), 'owner_pid': owner, 'owner_exited': True}) + '\n')
            stream.flush()
            break
        row = {'unix': time.time(), 'owner_pid': owner}
        for label, args in [
            ('gpu', ['--query-gpu=name,memory.used,memory.free,utilization.gpu,temperature.gpu', '--format=csv,noheader']),
            ('compute', ['--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader']),
        ]:
            try:
                row[label] = subprocess.check_output(['nvidia-smi', *args], text=True, timeout=5).strip()
            except Exception as exc:
                row[label + '_error'] = str(exc)
        stream.write(json.dumps(row) + '\n')
        stream.flush()
        time.sleep(15)
