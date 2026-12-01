"""Continue GPU work after priority-0 while later queue stages are prepared."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import traceback

from scripts.paired_pruning.artifacts import atomic_json
from . import runtime
from .screen import SOURCE,load_models
from .storage import Store,freeze_phase,verify_phase,now


def run(run_dir):
    run=Path(run_dir);state={}
    def progress(**kw):
        state.update(kw,updated=now(),pid=os.getpid());atomic_json(run/'bootstrap_status.json',state)
    while True:
        p0=json.loads((run/'p0_status.json').read_text())
        if p0['status']=='failed':raise RuntimeError('Priority-0 failed; dependent work cannot proceed')
        if p0['status']=='complete':break
        progress(status='waiting_p0',phase=p0.get('phase'));time.sleep(15)
    from . import features,annotations,resolution,student,sampling_extra
    from scripts.paired_pruning import runtime as native
    paths=[Path(m.__file__) for m in (runtime,features,annotations,resolution,student,sampling_extra)]
    paths+=[Path(__file__),Path(__file__).with_name('storage.py'),Path(__file__).with_name('screen.py'),run/'manifest.json']+native.source_paths()
    frozen=freeze_phase(run,'bootstrap',paths,dict(scope='all-seed medium inputs and fit/val teacher caches'))
    manifest=json.loads((run/'manifest.json').read_text())
    protocol=json.loads((SOURCE/'protocol.json').read_text())
    from scripts.detail_allocation.run import wait_for_gpu
    wait_for_gpu(progress)
    lock=(run/'gpu.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    store=Store(run/'results.sqlite')
    try:
        progress(status='running',phase='model_load')
        engine=runtime.load_engine(protocol['model_path']);models=load_models(engine)
        verify_phase(frozen)
        sampling_extra.run_extra(engine,manifest,models,store,progress)
        progress(phase='fit_val_cache')
        features.build_cache(engine,run,manifest,models)
        verify_phase(frozen)
        progress(status='complete',phase='complete')
    except Exception:
        progress(status='failed',error=traceback.format_exc());raise
    finally:store.close();lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',required=True)
    run(parser.parse_args().run_dir)
