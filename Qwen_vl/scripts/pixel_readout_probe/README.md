# Bounded pixel/readout diagnostic

This package uses 32 already exposed TextVQA parents and the unchanged native
Qwen3-VL-8B/three-DeepStack/mRoPE recipe. There is no student, new method,
training, answer-driven selection, or broad search. The source panel is fixed
before new inference; its quality strata stay outside the GPU model manifest.

Five conditions are full1024, native R-res512, the **actual native 512 RGB**
upsampled by fixed BICUBIC to1024, native512 plus a fixed generic localization
instruction, and native512 plus a fixed neutral instruction. Both insertions
precede the unchanged concise suffix. Their actual tokenizer lengths are saved.

The CPU proxy intercepts real FixedRes processor ingress after qwen_vl_utils
smart resizing, square padding and final resize. It saves each native512 RGB
losslessly and proves that explicit no-resize reentry gives identical IDs,
grid and BF16 normalized encoder pixels. It also checks generic/neutral pixels
are identical, and full/LRup IDs and original mRoPE positions are identical.
This replaces the earlier approximate visualization panels. RGB is captured
before normalization; BF16 normalized tensors are not inverted into RGB.

Default execution performs this CPU proof without loading model weights or
starting GPU. Only `--execute` loads the frozen 8B. On two fixed items, full and
native512 each compare the new native decoder, stock complete-model generation,
and the old frozen answer's first eight tokens with normal EOS. These eight
diagnostic generations and all-retained V/DS/prefill checks precede new QA.

Original full/Rres natural answers are reused only after those identity gates.
The three new conditions generate 96 new natural answers, cap128 greedy EOS.
Eight fixed timing parents x five conditions x three fixed16 repetitions gives
120 timing calls; natural and fixed lengths remain separate. Preprocessing,
upsampling, encoder, prefill and decode are recorded. Pixel audit hashing occurs
after the compute timer, and TTFT is labeled logits-ready rather than delivery.

Raw outputs are flushed and fsynced before fallible audits. Runtime normalized
pixels are compared with the frozen CPU proof. STOP and the 900-second postload
budget are checked per generated token. A stopped attempt is never overwritten.
Existing source/results remain untouched; the run snapshots source, exact pixel
assets, metadata and old targets. Navigation is copied as a snapshot.

The 32-parent strata are exploratory historical exposures, not confirmation or
a population accuracy estimate. Upsampling can change ViT tokens, positions,
DeepStack and LLM sequence length. Recovery is evidence that low-resolution
information remains usable under this intervention; it does not isolate LLM
readout or establish a new efficient deployment method. Failure does not prove
irreversible information loss.
