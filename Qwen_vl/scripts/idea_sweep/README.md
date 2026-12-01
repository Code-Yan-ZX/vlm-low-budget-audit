# Thirty-candidate experiment queue

Read `docs/project_handoff.md` and `docs/idea_sweep_30_prereg.md` before using
this package. Old student code, data and experiment outputs are frozen inputs.
The numbered hypotheses in `catalog.py` retain the original thirty identities.

The current run is
`/media/disk2/YZX/research/EADP/Qwen_vl/outputs/idea_sweep/run_20261115`.
It uses the installed `qwen3vl_clean` environment and one A40. Its TRAIN-source
manifest contains independent dev/fit/val/screen/confirm parents, original human
answers and source hashes. Source shards are convenience panels, not random
samples of entire benchmark populations.

The GPU queue runs in this order:

1. P0 input variants, original students and all three intermediate-size seeds.
2. Complete TRAIN input/teacher caches; freeze inputs before learning.
3. Fresh missing timing controls; eligible P0 confirmation, actual multi-Q
   visual caching and independent crop/context screens.
4. Validated coordinate/edit/prompt interventions and synthetic MCQ views;
   priority1 student training, real QA, timing, eligible confirmation and
   original AI2D option-role diagnostics.
5. Remaining student/teacher ideas, OCR/path/negative structures and routers.
6. Batch, early-ViT and sparse-FFN mechanism screens; native differentiable
   input-adapter/resizer pilots and eligible confirmation.

The first student sweep uses 900 updates, input pilots 300 updates, seeds
11/23/37 and matched controls. Role/options training uses declared synthetic
TRAIN MCQs; original AI2D evaluation preserves its native prompt/options.
OCR readability/fields and generated rivals are silver surrogates. Active
acquisition matches label count and reports actual label time. Early-depth and
batch-oracle screens use answers offline and are not deployment results.
The current resizer pilot runs baseline then adapted visual encoding in
inference; its reported time includes both and is not an optimized latency
bound. Numeric-margin coverage is mostly InfoVQA (FIT/VAL: Doc3/2, Text2/2,
Info25/6); conclusions must retain this coverage limitation.

The commands, from repository root, are:

```bash
export PYTHONPATH=/media/disk2/YZX/research/EADP/Qwen_vl
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m pytest -q Qwen_vl/scripts/idea_sweep
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -u -m scripts.idea_sweep.run \
  --run-dir /media/disk2/YZX/research/EADP/Qwen_vl/outputs/idea_sweep/run_20261115
```

`run.py` waits for `bootstrap_status.json` to complete, checks prior freezes,
requires the persisted CPU PASS artifact, freezes queue sources and takes the
single GPU lock. It never terminates another compute job. Completed generation
calls and checkpoints resume from SQLite/ledgers after checksum verification.
Failed stages retain tracebacks and independent stages proceed; dependent
training requires its actual intervention cache. Changes to frozen code or
training inputs require preserving the old attempt and creating a new phase
or run. Do not delete a freeze to accept changed code silently.

The first queue attempt exposed VLMEvalKit's import-time global autograd
disable. Its failed first-backward jobs, sources and freeze are preserved in
`attempts/queue_01_grad_disabled/`. Student/router training now enters explicit
gradient-enabled, non-inference contexts and restores its caller's state;
regression tests cover all three ambient modes. Completed QA/intervention
artifacts are reused; failed training jobs restart from their original seeds.

Inspect `status.json`, `bootstrap_status.json`, `cache/index.json`,
`training/ledger.json`, `input_training/ledger.json`, `systems_summary.json` and
`results.sqlite`. `report.md`/`report.json` distinguish implementation, trained
weights, generated QA, mechanism diagnostics, failures, pending inputs and
confirmation. `queue_executed` means stages have been attempted; it does not
mean every hypothesis is validated. Timing includes image SHA verification
inside current preparation. The explicit multi-Q experiment shares only V/DS;
each question starts with fresh prompt/KV and both baselines get caching.

Discovery promotion requires every registered seed and all paired outputs,
fresh dev timing, >=2pp equal-dataset gain, no dataset below -2pp and both
latencies <=105% of control. The engineering alternative requires mean >=0,
no dataset below -2pp, TTFT <=85% and fixed16 <=100%. All prerequisite controls
must pass. Plans are persisted before reading confirmation predictions; only
promoted methods and controls use confirmation. Previously observed public
AI2D/POPE panels are explicitly diagnostic and never select a checkpoint.

The 2026-11-16 execution phase uses a GPU-resident main feature cache. The
frozen trainer, data, batch size, seeds and update counts are unchanged. Six
representative learners passed exact placement comparisons, and full-roster
900-update reruns of all three baseline seeds matched their original weights,
training histories and validation selection exactly. Existing checkpoints are
reused. Serial and two-worker execution are available, with one ledger writer
and spawned workers joined before native QA or timing. On this host the full
three-job benchmark took 122.3 seconds serial versus 161.6 seconds with two
workers, so the selected execution policy is one worker:

```bash
PYTHONPATH=/media/disk2/YZX/research/EADP/Qwen_vl CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -u -m scripts.idea_sweep.accelerated_run \
  --run-dir /media/disk2/YZX/research/EADP/Qwen_vl/outputs/idea_sweep/run_20261115 --workers 1
```

Run only this coordinator for the live ledger. Benchmark evidence is under
`analysis/execution_benchmark/` and `analysis/full_execution_benchmark/`;
the previous serial phase is preserved in `attempts/queue_02_serial_execution/`.
Execution provenance is separate from the frozen four-file algorithm source
hash in `accelerated_execution_protocol.json` and per-job staging receipts.
