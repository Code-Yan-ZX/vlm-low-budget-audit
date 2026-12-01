# Multi-page prefix lifecycle qualification

This package compares existing simple references. It is not a proposed learned
method and does not resume any previous queue. All source PDFs and all rendered
pages are used; future questions and answers do not enter reusable banks.

The frozen input panel is the official GitHub **1082-question** MMLongBench-Doc
version, rendered at 144 dpi. The small qualification selects three complete
PDFs under 20,000 native visual tokens, with two preselected questions each.
The 1091-question Hugging Face version is not mixed into this panel. The input
manifest contains public questions; gold is in a separate file which the runner
never opens. Selection and native processor checks are in the parent run's
`data/` directory.

Four references receive the same reusable causal-prefix opportunity:

1. `full_bf16_prefix`: complete native vision and three DeepStacks; BF16 prefix.
2. `full_quanto4_prefix`: the same full image prefix stored by the installed
   Transformers `QuantizedCache` using real Optimum Quanto 4-bit storage,
   group size 64, residual length 128, key/value axis 0. Its attention fully
   dequantizes KV before native SDPA. It is **not fused low-bit attention** and
   is not claimed to reproduce the official KIVI recipe.
3. `rres_prefix`: resize every complete page to half width/height before the
   native processor. Native rounding/minimum-size rules remain; actual grids
   and tokens are reported, rather than claiming exact matched K.
4. `feature_spatial_mean_prefix`: complete native encoding, then the same 2x2
   merged-grid mean for main V and all three DS streams; edge cells use their
   actual counts. The representative mRoPE is the original top-left cell.
   Original row-major positions are verified before pooling. Build its compact
   prefix once, then release the original full feature bank.

All pages are prefetched in document order, in **one causal text-model pass**.
They are not independently encoded into page KV banks and concatenated. The
prefix boundary includes the final vision-end token, strictly before the unknown question.
Every query uses its native full-prompt 3D positions. Compacted physical cache
coordinates and original mRoPE coordinates remain separate.

Branches shallow-copy stock Cache/layer metadata while sharing read-only prefix
tensors. The audited DynamicLayer and QuantizedLayer update via concatenation
and field reassignment. They allocate the branch's appended KV without mutating
the saved prefix. This gives BF16 the same sharing opportunity and avoids the
unsupported `deepcopy` operation on Quanto wrapper tensors. It does not add a
quantization kernel. CPU tests verify actual native branch equivalence, bank
immutability and independent query branches.

The installed clean environment is Transformers 4.57.6 / Torch 2.10.0. Its global
packages are unchanged. Optimum Quanto 0.2.7 was installed **without dependencies**
into an isolated target, then copied durably to
`Qwen_vl/outputs/prefix_lifecycle/run_20261116/runtime_deps`; all required dependencies already existed.
The wheel is pinned by PyPI SHA256:
`1369b1d9a4a197f88c0d1c67e8d950694e5b86ce4c9f3878e178d5be35339f61`.
Use the isolated path explicitly, or the quantized arm is reported unavailable.
No fake quantization stands in for real packed storage or speed.

From the repository root, CPU checks:

```bash
PYTHONPATH=Qwen_vl/outputs/prefix_lifecycle/run_20261116/runtime_deps:Qwen_vl \
  /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -m pytest -q \
  Qwen_vl/scripts/prefix_lifecycle/test_core.py
```

`run` defaults to **CPU input/backend auditing**. It does not allocate a model
or use GPU unless `--execute` is explicitly supplied:

```bash
PYTHONPATH=Qwen_vl/outputs/prefix_lifecycle/run_20261116/runtime_deps:Qwen_vl \
  /home/dell/miniconda3/envs/qwen3vl_clean/bin/python \
  -m scripts.prefix_lifecycle.run \
  --manifest /absolute/run/data/manifest.json \
  --run-dir /absolute/new/attempt \
  --model /absolute/local/Qwen3-VL-8B-Instruct-snapshot
```

The research owner decides whether GPU qualification has passed its CPU gate.
For that bounded run only, add `--execute --documents 3 --postload-seconds 3600`.
The runtime emits 24 natural QA records and 24 separate fixed-16-token cost
records. Ten extra diagnostic generations comprise six predeclared text-only
controls and two questions x (fresh stock full model / reused full prefix),
capped at eight tokens with normal EOS stopping. Identity requires exact greedy
tokens and maximum absolute BF16 logit difference at most 0.5; RMSE/KL and actual
differences are saved. This bounded numerical/output check is not bitwise equality.
All count against the post-load wall budget.
Text-only results cannot change the selected panel.

`events.jsonl` is flushed/fsynced for each event and `status.json` is atomically
updated. A previous GPU attempt cannot be overwritten: choose a new attempt
directory and retain failures. Source and model metadata copies, installed
cache/Qwen/Quanto Python source, and weight-file stat records are frozen before
GPU loading. Navigation is copied into a snapshot, not bound as mutable live
inference dependencies. This is not an exhaustive freeze of Torch/CUDA binaries;
weights use local revision/stat identity, not a new bytewise weight hash.
An owner can write `STOP_REQUESTED` in the attempt directory to stop at the next
stage/query boundary. The runner never terminates foreign processes.

Accounting records preprocessing, complete encoder work, pooling, prefix build,
branch-copy metadata, query prefill and decode. Persistent tensor bytes traverse
real packed data, scales, shifts and dense residuals with storage deduplication.
The source feature bank is released after prefix construction. GPU allocator
current/peak allocated and reserved bytes cover dense temporary dequantization
and branch materialization, separately from packed bank capacity. Copying to a
CPU external bank is not used. Initial/cold lifecycle cost must add feature and
prefix construction; warm query records alone cannot claim complete savings.
Natural answer lengths are retained and never pooled with fixed-length timing.
Prefix identity hashing is audited outside query compute time; wall time including
that audit is recorded separately. Raw answers are durably emitted before
fallible storage/peak audits, with explicit EOS/cap termination fields.
The serial single-pass timings are a small feasibility screen, not formal
throughput or latency benchmark measurements.

The experiment stores raw answers. This package does not invoke the benchmark's
external model-based answer extraction and does not report official scores.
Any literal raw-answer metric or later blinded human check must be labeled as
such. Strong fused low-bit cache kernels, OCR/RAG references, larger PDFs and
multiple concurrent sessions remain unmeasured limitations.
