"""Read-only NVML observations plus the already authorized Ollama unload."""
from __future__ import annotations

import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import time


class ProcessV2(C.Structure):
    _fields_ = [('pid', C.c_uint), ('usedGpuMemory', C.c_ulonglong),
                ('gpuInstanceId', C.c_uint), ('computeInstanceId', C.c_uint)]


class Memory(C.Structure):
    _fields_ = [('total', C.c_ulonglong), ('free', C.c_ulonglong), ('used', C.c_ulonglong)]


class Utilization(C.Structure):
    _fields_ = [('gpu', C.c_uint), ('memory', C.c_uint)]


class GPU:
    def __init__(self):
        self.lib = C.CDLL('libnvidia-ml.so.1')
        self._check(self.lib.nvmlInit_v2())
        self.handle = C.c_void_p()
        self._check(self.lib.nvmlDeviceGetHandleByIndex_v2(C.c_uint(0), C.byref(self.handle)))

    @staticmethod
    def _check(code):
        if code:
            raise RuntimeError('NVML return code ' + str(code))

    def processes(self):
        count = C.c_uint(0)
        fn = self.lib.nvmlDeviceGetComputeRunningProcesses_v2
        code = fn(self.handle, C.byref(count), None)
        if code not in (0, 7):
            self._check(code)
        if not count.value:
            return []
        # A spare margin also tolerates a new process between both calls.
        entries = (ProcessV2 * (count.value + 16))()
        count.value += 16
        self._check(fn(self.handle, C.byref(count), entries))
        result = []
        for p in entries[:count.value]:
            buf = C.create_string_buffer(4096)
            code = self.lib.nvmlSystemGetProcessName(C.c_uint(p.pid), buf, C.c_uint(len(buf)))
            name = buf.value.decode(errors='replace') if code == 0 else None
            result.append({'pid': int(p.pid), 'name': name,
                           'used_memory_bytes': None if p.usedGpuMemory == 2**64 - 1 else int(p.usedGpuMemory)})
        return result

    def snapshot(self):
        memory, util, temp, power = Memory(), Utilization(), C.c_uint(), C.c_uint()
        self._check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, C.byref(memory)))
        self._check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, C.byref(util)))
        self._check(self.lib.nvmlDeviceGetTemperature(self.handle, C.c_uint(0), C.byref(temp)))
        power_code = self.lib.nvmlDeviceGetPowerUsage(self.handle, C.byref(power))
        return {'unix': time.time(), 'compute': self.processes(), 'memory_free_bytes': int(memory.free),
                'memory_used_bytes': int(memory.used), 'gpu_util_percent': int(util.gpu),
                'temperature_C': int(temp.value), 'power_mW': int(power.value) if not power_code else None}

    @staticmethod
    def external(snapshot, owner=None):
        owner = os.getpid() if owner is None else owner
        # Even a listed 0-byte process is external competition.
        return [p for p in snapshot['compute'] if p['pid'] != owner]


def unload_authorized_ollama(snapshot):
    """Unload only qwen3:32b; do not stop the server or signal other jobs."""
    if not any('ollama' in (p.get('name') or '').lower() for p in snapshot['compute']):
        return None
    observed = subprocess.run(['ollama', 'ps'], text=True, capture_output=True, timeout=15)
    if observed.returncode or not any(line.split() and line.split()[0] == 'qwen3:32b' for line in observed.stdout.splitlines()[1:]):
        return {'action': 'none', 'reason': 'authorized model not found', 'ollama_ps': observed.stdout}
    action = subprocess.run(['ollama', 'stop', 'qwen3:32b'], text=True, capture_output=True, timeout=30)
    return {'action': 'ollama stop qwen3:32b', 'exit_code': action.returncode,
            'observed_unix': time.time(), 'stdout': action.stdout, 'stderr': action.stderr}


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def wait_clear(gpu, *, owner=None, deadline, minimum_free_bytes=0, on_observation=None,
               allow_ollama_unload=True):
    clear = 0
    while time.time() < deadline:
        sample = gpu.snapshot()
        if on_observation:
            on_observation(sample)
        external = GPU.external(sample, owner)
        if external and allow_ollama_unload:
            action = unload_authorized_ollama(sample)
            if action and on_observation:
                on_observation({'unix': time.time(), 'authorized_action': action})
        if not external and sample['memory_free_bytes'] >= minimum_free_bytes:
            clear += 1
            if clear >= 2:
                return sample
        else:
            clear = 0
        time.sleep(5)
    raise TimeoutError('Bounded wait for GPU resources expired')
