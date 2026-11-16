# E17 frozen retrieval diagnostic

This is an observer of the original `i17_dynamic` path, not a new compression
method or performance result. The original decoder source must retain SHA256
`1067af394dd5de64c3167fc999926479624bfaddb2101970116675053c4ded45`.

Run CPU fixtures from `Qwen_vl`:

```bash
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m unittest scripts.research20_followups.test_e17_diagnostic -v
```

After the original supervisor reports
`all_planned_queues_complete_requires_analysis`, and the GPU is free:

```bash
CUDA_VISIBLE_DEVICES=0 /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m scripts.research20_followups.e17_diagnostic --original-run /media/disk2/YZX/research/EADP/Qwen_vl/outputs/research20/run_20261116 --output /media/disk2/YZX/research/EADP/Qwen_vl/outputs/research20/run_20261116/followups/e17_v1 --execute
```

Omitting `--execute` only prints a plan and does not load a model or query the
GPU. Missing supervisor status fails closed for execution. The first three
bundle parents follow the original manifest order. Three more are added only
when the first three have fewer than 1,000 eligible head-steps. First scans are
mandatory, and the natural forward producing EOS is included. No post-EOS
continuation is forced.

Each layer/head has a shadow anchor and an independent previous-query state.
Only a failed frozen certificate updates that head's shadow anchor. Every
actual dynamic scan is observed, but does not itself refresh the anchor. The
wrapper returns the original score tensor unchanged; set construction matches
the frozen `topk(K+1)` and strict boundary condition. Every certified set must
match the actually scanned set, including for the previous-query diagnostic.

Each accepted parent's natural tokens, decoded text, truncation, scan count,
and eligible count must match its saved `i17_dynamic` row. Failed identity
attempts remain on disk and are excluded. Each layer's head records are flushed
and fsynced to JSONL; completed parent checkpoints are immutable and validated
on resume. Sources, input manifests, raw-payload SHA, model metadata/weight stat
identity, failures, and process-resource records are retained in a separate
output directory. Base weight bytes are not rehashed beyond the inherited
model identity contract.

`head_steps.jsonl` stores current boundary scores and safety flags, plus both
references' set identity/Jaccard, anchor age, stored gap, B/E terms, observed
maximum/centered score drift, old-set current margin, and unsafe reasons.
Nonfinite numbers are explicit strings. Joint predicate counts do not assume
that the oracle and no-rounding conditions are nested. Per-head observations
are correlated; statistical uncertainty should be clustered by parent image.

Capture includes full scans, copies, extra arithmetic, synchronizations, and
durable serialization. Its process cost is diagnostic overhead. Neither the
captured `elapsed_ms` nor oracle hit rates are deployed method performance.
