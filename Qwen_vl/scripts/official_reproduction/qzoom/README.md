# Official Q-Zoom evaluation adapter

Fixed upstream source: `ff84b1188933a75b8b49b3dc4a7c8cffdf602329`, read directly from
`Qwen_vl/outputs/research_reassessment/run_20261117/upstream/Q-Zoom` without edits
or an editable install. No stock fallback is permitted for the Q-Zoom model.

The independent environment is `/media/disk2/YZX/research/envs/qzoom_repro`.
It is a Python 3.10.20 venv with its own installed packages. Its interpreter and
standard library originate from the existing `qwen3vl_clean` Python; that source
environment is not modified. `setup_env.sh` installs only evaluation imports,
including the author's torch 2.4.0 / torchvision 0.19.0 / Transformers 4.57.1 /
FlashAttention 2.7.3 pins. Downloads and temporary files live on disk2.
Installation logs, failures and package freezes are retained in the new run's
`qzoom_setup/` directory. There is no training dependency or training entrypoint.

## Calling interface

```python
from adapter import Engine
engine = Engine(
    model_path='/media/disk2/YZX/research/model/official_reproduction/Q-Zoom-Qwen3VL-4B',
    processor_path='/media/disk2/YZX/research/model/official_reproduction/Qwen3-VL-4B-Instruct',
    two_stage_roi=True,
    min_pixels=256 * 32 * 32, max_pixels=576 * 32 * 32,
)
result = engine.answer(image_path, question, max_new_tokens=128,
                       two_stage_roi=True, force_length=False,
                       stopping_criteria=None)
```

`stock=True, two_stage_roi=False` selects the unmodified Transformers stock class
for the original base checkpoint. The same trained custom checkpoint can switch
ROI on/off per request. Pixel budgets can also be supplied to `answer`; processors
are cached separately per budget. A new processor's construction is inside that
first answer unless the caller prepares the budget before timing.

The result retains final text and output token IDs, generated/input token counts,
initial visual tokens/grid, the actual prompt, observed gate scores and ROI
grid/boxes where available, and the post-ROI token count. `metadata()` contains
model class, source SHA and the complete `from_pretrained` loading information.
Missing TWIG, high-resolution-gate or ROI weights stop loading. `force_length=True`
uses `min_new_tokens=max_new_tokens` and checks the actual output length; an
external stopping criterion that ends it sooner causes a visible error.

The caller owns the sole GPU process, synchronization before an overall request
timer, first-logits hooks, budget stopping, peak-memory measurement and immediate
durable output storage. The adapter opens the image and runs all preprocessing
inside `answer`. It synchronizes CUDA after generation. No generated answer is
hidden in a separate preliminary decode: the fixed official custom model gates
within prefill, conditionally encodes/inserts the crop and replays tokens with
KV reuse, then performs the final decode. The complete path must be measured.

## Exact chat recipe and declared differences

The official `--model qwen3_vl` resolves to `chat/qwen3_vl.py` by default.
Task-specific text is passed unchanged except that the official chat wrapper
appends `Answer the question using a single word or phrase.` unless already
present. Thus a ChartQA task's existing single-word instruction is followed by
this additional sentence. Text generation defaults to 128 tokens; task YAML
overrides (DocVQA 32, ChartQA 16) must be supplied by the caller.

The author loads the processor/tokenizer from original `Qwen3-VL-4B-Instruct`,
not from the trained Q-Zoom checkpoint. The still-image chat path calls the
fixed repository's `process_vision_info` followed by processor resizing; this
adapter retains that path even though the simple evaluator differs.

By default the official chat wrapper inserts `You are a helpful assistant.`
only when ROI is enabled. This is a prompt difference between faithful on/off
conditions. Setting `system_prompt='You are a helpful assistant.'` explicitly
applies a common system message to every arm for a separately labeled sensitivity
check; it must not silently replace the faithful conditions. Neither mode uses
answers for routing or threshold selection.

Each request clears transient positional/generation and observation state and
uses a fresh generation KV cache. All learned parameters and the official
forward implementation remain unchanged. Local input/model files are required;
the adapter does not silently fetch weights.

## CPU gate

`cpu_gate.py --output ... [--processor-path BASE_PATH]` disables visible CUDA,
checks exact dependency imports, source resolution, both stock and custom
classes, prompt construction, and optionally the original processor on a
synthetic image. It loads no model weights and is not a native GPU or QA gate.
