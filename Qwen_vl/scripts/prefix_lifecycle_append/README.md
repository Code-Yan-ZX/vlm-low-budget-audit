# Append remaining questions on the same three documents

This new orchestration package imports the frozen original `prefix_lifecycle.core`.
It leaves all previous source, results and manifests unchanged. It adds no method,
training, new document selection, question filtering or candidate search.

The supplemental manifest contains the remaining 17 official questions (5/6/6)
on the same three complete PDFs: 68 new natural answers, 68 separate fixed-16
cost calls, and 17 text-only controls. Parent manifest SHA, excluded previous
question IDs and the full source PDF/page identity are verified before execution.
The data preparation separately checks old 6 plus new 17 equals all 23 official
questions on these three PDFs. These are extra questions, not independent new
documents or a blind confirmation panel.

The four references and native processing are unchanged. All question packets
must have the same image-prefix ID/mRoPE identity. Each document first receives
stock full-model versus reused-prefix checks on its first min(2, N) supplemental
questions, with greedy natural cap 8 and maximum absolute logit difference 0.5.

Before any supplemental QA, four additional stock `model.generate` calls on the
old second and third documents check complete cap-128 outputs against frozen
previous full-BF16-prefix token sequences. These fixed interface checks are
stored separately from new QA and never select or remove a supplemental question.
The previous events SHA and four expected targets are snapshotted before GPU
loading. Raw stock outputs are saved before EOS-normalized comparison. Any
disagreement stops the append run before its 68 new QA. The total diagnostic
generation count is 33: 4 old stock checks + 17 text-only + 12 short checks.

All calls share a post-load wall budget of at most 900 seconds. Stock generate
paths check the wall budget and `STOP_REQUESTED` at every generated token.
The frozen native decoder checks its wall budget each token; owner stop is also
checked at every query/stage boundary. Raw answers, exact lengths, EOS/cap flags,
separate compute/audit timing, persistent state and GPU peaks use the original
event schema. There is no external model judge or official benchmark-score claim.

The new freeze includes this package, original run/core dependencies, previous
manifest/events/status/freeze, and four expected identity targets. Quanto source
files are frozen; mutable JIT `build/` products are listed separately in
`jit_artifacts_before.json`, with their actual paths and SHA, outside the
scientific source-immutability contract. Navigation is copied into snapshots.

CPU-only validation:

```bash
PYTHONPATH=Qwen_vl/outputs/prefix_lifecycle/run_20261116/runtime_deps:Qwen_vl \
  /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m pytest -q \
  Qwen_vl/scripts/prefix_lifecycle_append/test_append.py
```

Invoke `python -m scripts.prefix_lifecycle_append.run` with `--manifest`, a new
`--run-dir`, local `--model`, `--prior-manifest`, and completed `--prior-attempt`.
Its default is CPU auditing only; the research owner supplies `--execute` only
after review. Use the same isolated Quanto installation and CUDA 12.6 toolchain
as the original successful attempt. Prior failures remain preserved.
