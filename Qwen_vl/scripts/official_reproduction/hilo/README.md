# Hi-Lo official implementation qualification

The fixed author release is commit
`29265e3b13ef89ecfd2cbd8803f1678a2ce1bdb6`, retained under
`Qwen_vl/outputs/research_reassessment/run_20261117/upstream/Hi-Lo_Prune/`.
No file in that release is rewritten. The model-source SHA is checked before
the adapter compiles a separately named module.

`adapter.py` preserves the first minimal repair: an undefined `top_index_1`
guard around a redundant LongTensor cast is replaced by the unconditional
cast. Its v1 diff and evidence remain in `records_v1/` and the new run's
`hilo_setup/cpu_integration_v1/`.

`adapter_v2.py` adds one causal compatibility repair. In the author's active
`Qwen3VLTextFlashAttentionPrePrune`, softmax over a subset of wholly future
keys under a finite-minimum causal mask is uniform rather than zero. The
repair zeroes strictly future boost contributions after the author's original
top-k, threshold and strength operations. It does not renormalize, change
selected tokens, re-rank candidates or change already-legal edge weights.
The active author attention class supports configurable main-path attention;
the separate eager-only `Qwen3VLTextAttentionPrePrune` is not the decoder's
bound class. Only explicit eager attention is qualified for the v2 loader.

CPU evidence is in
`Qwen_vl/outputs/official_reproduction/run_20261117/hilo_setup/`:

- `selective_boost_causal_edge_v1.json`: the local causal counterexample.
- `cpu_integration_v1/`: first real tiny-model integration and original fix.
- `cpu_integration_v2/`: v2 diff, rationale and six checks, including the v1
  counterexample, its v2 repair, bit-exact legal rows, real tiny vision plus
  three DeepStack streams, prefill/cache/generation, keep-all stock identity,
  individually live DeepStack streams and the 10%/20% configurations.

These models have tiny random weights. No pretrained checkpoint or GPU was
loaded for these checks. The runtime uses the exact author Transformers
commit `e2e8dbed13c6a8455fd85c15c9fa91c99d609010` (5.0.0.dev0) plus isolated
`huggingface-hub==1.0.0rc6`, while sharing the existing torch2.10.0+cu128.
That torch version differs from the author's 2.6.0. FA2 and author efficiency
numbers are not reproduced. The dependencies live outside this source tree.

From the repository root, repeat CPU qualification with a fresh output path:

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
PYTHONPATH=Qwen_vl/outputs/official_reproduction/run_20261117/hilo_setup/runtime_deps:Qwen_vl/scripts \
/home/dell/miniconda3/envs/qwen3vl_clean/bin/python \
  -m official_reproduction.hilo.cpu_qualification_v2 \
  --output /absolute/new/attempt/directory
```

The parent GPU owner can import the standard pretrained interface:

```python
from official_reproduction.hilo.adapter_v2 import load_model

model = load_model(
    local_qwen3_8b_snapshot,
    keep_ratio=0.1,
    candidate_ratio=0.3,
    prune_layer=2,
    attn_implementation="eager",
    dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
).eval()
# model.forward(...) and model.generate(...) retain the author's signatures.
# Inputs also need image_tensor from the official patches helper.
```

`prepare_image` is an optional wrapper around the author's native image and
patch processing; a preloaded processor can be supplied. The registered
max-token cap is a local resource adaptation, not a recovered paper setting.
All image decoding, processing and patch construction must be counted.

The unified worker interface is `engine_v2.Engine(model_path,
processor_path, stock=False, attn_implementation="eager", ...)`.
`Engine.answer(...)` uses installed qwen-vl-utils0.0.14 with the unchanged
single-image example defaults, applies the resource cap on the native
processor, creates patch features only for the custom arm and returns actual
kept-token counts observed at the last decoder layer. It restores per-request
keep-ratio and fusion toggles even if generation fails. GPU identity may use
`keep_ratio=1.0, fusion=False` against `stock=True`; root owns that GPU gate.
`hilo_setup/cpu_engine_v1/report.json` verifies this production answer wrapper
with the real local processor and tiny random vision/language weights,
including identical stock/custom full-keep inputs and output IDs, fixed-length
generation and repeated pruned requests with restored state. It does not
load pretrained weights or qualify the pretrained constructor on A40.

The release publishes only a single-image example, accepting an external
prompt and defaulting to 128 new tokens. It does not publish a complete task
evaluator, explicit quality-evaluation image cap or all task prompts. Its
example follows the checkpoint's generation configuration. Therefore the
registered task-matched small panel is an evaluation adaptation, and v2
results must be labelled **author implementation with minimal causal repair**,
not unmodified official results or an exact reproduction of paper tables.

Before any pretrained QA, the GPU owner must still check real weight loading,
keep-all stock identity, normal 10%/20% generation, cache and actual positions,
plus the run's frozen data/source and budget requirements. A further problem
requiring a changed method definition stops this method rather than starting
another repair chain. This directory does not launch GPU work or training.
