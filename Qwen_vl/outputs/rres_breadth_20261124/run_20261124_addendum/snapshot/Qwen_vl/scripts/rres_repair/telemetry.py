"""NVML sampling; never stops or changes any other GPU process."""
from collections import deque
import json
import os
from pathlib import Path
import threading
import time


class Monitor:
    def __init__(self, gpu, path, owner):
        self.gpu, self.owner = gpu, owner
        self.rows = deque(maxlen=10000)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.stream = Path(path).open('a', encoding='utf-8')
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        row = self.gpu.snapshot()
        with self.lock:
            self.rows.append(row)
            self.stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            self.stream.flush()
        return row

    def loop(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as error:
                with self.lock:
                    self.stream.write(json.dumps({'unix': time.time(), 'error': repr(error)}) + '\n')
                    self.stream.flush()
            self.stop.wait(1)

    def competition(self, begin, end):
        with self.lock:
            rows = [r for r in self.rows if begin <= r['unix'] <= end]
        foreign = [{'unix': r['unix'], 'processes': [p for p in r['compute'] if p['pid'] != self.owner]}
                   for r in rows if any(p['pid'] != self.owner for p in r['compute'])]
        return {'resource_competed': bool(foreign), 'resource_sample_count': len(rows),
                'external_compute_observations': foreign, 'sampling_only': True}

    def close(self):
        self.stop.set()
        self.thread.join(timeout=10)
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
