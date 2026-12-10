# R-res: An End-to-End Audit of Vision-Language Models under Low Visual Budgets

This repository asks a measurement question: **when a VLM is given a small visual
budget, how should the whole image actually be fed?** On one fixed backbone we pit
four practices against each other — native whole-image downscaling (*R-res*),
question-triggered whole-image upscaling, local re-sharpening / ROI crops, and
cross-question visual-feature caching — under **real end-to-end wall-clock** and
**real question-answering accuracy**.

Backbone Qwen2.5-VL-7B-Instruct (partial controls on Qwen3-VL-8B), a single NVIDIA
A40. Headline comparisons cover TextVQA VAL (5,000), ChartQA TEST (2,500) and
RealWorldQA (765) in full, with targeted diagnostics on TextOCR, ST-VQA, VizWiz,
HierText, DocVQA-style documents and 4K GUI (ScreenSpot-Pro).

**Entries:** [current research state `docs/RESEARCH_CURRENT.md`](docs/RESEARCH_CURRENT.md) ·
[evidence index `docs/EVIDENCE_ARCHIVE.md`](docs/EVIDENCE_ARCHIVE.md) ·
[full experiment history `docs/RRES_EXPERIMENT_HISTORY.md`](docs/RRES_EXPERIMENT_HISTORY.md) ·
[canonical result tables `results/canonical_tables/`](results/canonical_tables/README.md) ·
[中文 README](README_zh.md)

## Three findings

### 1 · The cost blind spot: encode-high-then-prune buys neither cost nor accuracy

Render at full resolution, prune afterwards — the bookkeeping token count looks
attractive. On identical full benchmarks, HAWK-20 beats native R-res by **5.94 pp**
on TextVQA (R-res − HAWK: −5.94 pp, 95% paired CI [−6.95, −4.97]) but loses **6.00 pp**
on ChartQA ([+4.53, +7.49] for R-res), and RealWorldQA differs by 3 net questions
(−0.39 pp [−3.28, +2.48]). At fixed 16 output tokens, HAWK's end-to-end request time
is **1.99 / 1.99 / 2.24×** R-res's (1,650 / 1,643 / 2,060 ms vs 830 / 826 / 921 ms):
about twice as slow on the wall clock, and HAWK's speedup over full resolution is
only ~1.14×. Token-retention ratios are not costs.

> [HAWK full results](docs/hawk_full_results_20261120.md) · [preregistration](docs/hawk_full_prereg_20261118.md) · [table](results/canonical_tables/three_domain_full_reference.csv)

**Cross-backbone check (Qwen3-VL-8B, 2026-12-10).** The same frozen manifest
(8,265 questions), trigger regex, official metrics and timing protocol were rerun
on a second backbone ([preregistration](docs/qwen3_three_domain_anchor_prereg_20261209.md),
[amendment](docs/qwen3_three_domain_anchor_amendment_20261209.md),
[table](results/canonical_tables/qwen3_three_domain_anchor.csv)). The
question-triggered control again beats its native R-res baseline: TextVQA **71.648%
vs 70.570** (+1.08 pp [+0.35, +1.80], n=5,000) and ChartQA **62.480% vs 61.160**
(+1.32 pp [+0.71, +1.97], n=2,500); RealWorldQA stays effectively flat (+0.26 pp
[0.00, +0.65]; two net gains, n=765). Two caveats temper the generalisation.
First, this backbone reacts far more strongly to whole-image area: the uniform
+18% arm reaches **70.360% on ChartQA** (+9.20 pp [+7.46, +10.96]) while the
question trigger captures only 62.480%, so *trigger only what is asked* does not
dominate *upscale everything* here (TextVQA −0.63 pp [−1.20, −0.05], ChartQA
−7.88 pp [−9.50, −6.27]). Second, the pruning arm — EADP-facility, encode at
native resolution and keep ⌈0.2N⌉; HAWK has no validated Qwen3 port, so the
registered substitute stands in — reproduces the encode-then-prune signature:
+1.74 pp [+0.45, +3.01] on TextVQA but −5.80 pp [−8.01, −3.55] on ChartQA and
−1.83 pp [−4.70, +1.18] on RealWorldQA, at a **+13.5% fixed-16 wall-clock cost**
(861.6 vs 759.3 ms, TextVQA timing panel) and a **1.9× first-token latency**
(227.6 vs 122.4 ms). Absolute scores are much lower than Qwen2.5-VL's (70.57 vs
77.26 on TextVQA; 61.16 vs 83.16 on ChartQA), so the two tables are compared
only through their internal contrasts.

### 2 · The perception blind spot: much low-resolution error is readout, not missing source pixels

The informative control is not high-vs-low resolution but **upscaling the pixels the
model already received**. Among 210 TextVQA questions that +18% whole-image area
strictly wins (0 → full score), **184** (166 bicubic, 144 nearest-neighbour, 126
both) **reproduce the full score from the low-resolution RGB alone**, with no new
source information. On 48 independent project parents with single-digit edits,
swapping the target inside the upscaled sequence flips answers in both directions on
**26/48** pairs (+33.33 pp [+20.83, +45.83]). The blanket reading "the information is
simply gone from the low-resolution input" therefore does not survive: there is a
**scale-dependent readout bottleneck**. The same experiments record their own limits:
the misplaced-pixel control perturbs too weakly, and localisation and dose are not
yet fully separated.

> [same-pixel probe, 2026-11-16](docs/pixel_readout_probe_results_20261116.md) · [design](docs/rres_uniform18_same_pixel_prereg_20261124.md) · [table](results/canonical_tables/same_pixel_upscale_probe.csv)

### 3 · The double gap in local re-sharpening: the spatial gain is real; automation does not capture it

With positions known, the gain is large and budget-honest. 160 **independent**
TextVQA parents, four arms, both crop arms staying within the native per-question
visual-token budget (ten-vote consensus):

| arm (same backbone, same budget rule) | consensus |
| --- | ---: |
| native whole image | 74.00% |
| question-triggered +18% | 78.19% |
| whole image + same-box **low-quality** crop | 85.19% |
| whole image + same-box **source** crop | 92.94% |

Source-vs-low-quality crops: **+7.75 pp** ([+3.12, +12.75]; 15 gains / 2 losses);
versus the question-triggered control **+14.75 pp** ([+8.56, +21.06]). The
source-pixel effect grows as native glyph height shrinks (interaction +14.65 pp
[+0.87, +28.89]). Two walls block deployment.

**(a) The low-resolution localisation paradox.** Locating *what needs
re-sharpening* requires the very details low resolution destroyed. Of 15
historical-gain questions, the automatic candidate pool covered the target word in
**0/15**; the detector's own score map contained **no above-threshold pixel inside
the target box in 14/15** cases; raising the detection preview to 640 px made only
3/15 pools usable, and the final selection stayed **0/15**. On the official full
VAL, the automatic arm lands at 76.810% against native 77.260%
(−0.450 pp [−0.94, +0.03]).

**(b) Field crosstalk.** Even when a field is re-sharpened into readability, the
answer can still land on a competing field — **readable ≠ bound**. Across 13
project-unanswered InfographicVQA parents (two image orders, three target doses),
zero-dose conditions in which both controls were correct produced exactly **1**
strict correct-to-rival switch, with **0** double-order reproductions: a mechanism
witness, not yet a prevalence claim.

**(c) 4K resolution phase transition (ScreenSpot-Pro, 2026-12-10).** A 600-task
frozen roster (357 Windows / 231 macOS / 12 Linux apps) was scanned from 256 to
4,096 requested visual tokens ([preregistration](docs/screenspot_resolution_phase_prereg_20261209.md),
[amendments](docs/screenspot_resolution_phase_amendment_20261210.md),
[table](results/canonical_tables/screenspot_resolution_phase.csv)). Whole-image
grounding is a slow phase transition: **9.0%** at 256 tokens, 19.7% at 512,
34.8% at 1024, 47.5% at 2048 and 50.3% at 4096 — the last doubling buys +2.8 pp
for +1,104 ms. A 256-token global view plus the known box's source crop reaches
**95.2% already at 512 requested tokens** (748 ms), 75.5 pp above the whole-image
arm at the same budget and 6 ms cheaper; the accuracy advantage (+60.8 / +47.7 /
+45.3 pp at 1024 / 2048 / 4096) never reverses inside the scanned range, so there
is no accuracy crossing — the only crossing is on cost (latency parity near
K≈1024). The ROI arm is an **oracle-localized ceiling**: the crop is the gold box
expanded 15% symmetrically, so a constant crop-centre point scores 100% by
construction; the metric quantifies re-pointing inside an already localized
region, not unbiased localization.

> [four-arm table](results/canonical_tables/roi_readout_160_and_auto_locator.csv) (raw ledger local-only: `Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/`) · [design](docs/rres_roi_operational_confirm_design_20261202.md) · [auto-locator protocol](docs/rres_textvqa_auto_locator_diagnostic_20261203.md) · [crosstalk table](results/canonical_tables/field_confusion_infovqa.csv) · [binding decision](docs/rres_roi_native_field_binding_decision_20261203.md)

## Negative results are first-class

The audit's value is here. These are walls we hit ourselves:

- **VizWiz transfer failed.** The same-box source-crop gain on VizWiz is
  **−3.12 pp** (CI −7.81 to 0.00; 0 gains / 2 losses), clearly below our own +5 pp
  gate. Source-pixel effects do not generalise across datasets.
- **Automatic ROI on the full TextVQA VAL** trails native by 0.450 pp
  (−0.94 to +0.03); a one-encoder learned selector keeps the full thumbnail on all
  768 held-out images and still trails the question-triggered control by 0.79 pp
  (−2.71 to +1.09).
- **Cross-question caching barely pays.** Measured four-arm costs (8 pages, fixed 16
  tokens) show a warm high-resolution cache serving an otherwise-cold low request
  saves ~127.6 ms per substitution, but the equal-capacity replay projects a net
  gain of only **0.26% (~2 ms/question)**, and six-question natural author EM moves
  9.03% → 8.33% (−0.69 pp [−3.47, +2.08]). Parked as a method claim.
- Multiple candidate lines stopped at their own preregistered gates: frontend local
  sampling, shallow dense encoding, late re-localisation, matched-effect
  distillation, CRAFT-for-PP-OCR replacement, chunked prompt outputs, multi-frame
  glyph fusion, WebSRC/ExtractBench routing screens. No post-hoc rescue.
- **No deployment method in this repository has passed both an independent quality
  confirmation and an online end-to-end confirmation.**

## Measurement conventions

| item | convention |
| --- | --- |
| Cost | Real end-to-end wall clock (image loading, preprocessing, visual encoding, first token, generation). Token counts are never substituted for cost. |
| Claim tiers | Formal comparison / oracle-with-known-box upper bound / exposed-figure post-hoc selection / interface failure / unexecuted plan — labelled per record. |
| Numbers | Every comparison carries sample size N and a 95% paired interval (parent-cluster bootstrap); post-hoc selection is quoted only as an upper bound. |
| Budget | Crop arms must stay within the native per-question visual-token budget; actual token counts come from processor grids, never nominal resolutions. |
| Process | Preregister first; protocol changes go into amendments, never silent edits. |

[`results/canonical_tables/`](results/canonical_tables/README.md) publishes these
records as JSON/CSV with per-record provenance and interval status (published /
recomputed / not published). Links in `docs/` that used to point at non-published
raw ledgers now resolve to these tables or carry the local archive path inline.

## Figures

Publication PDFs live in [`assets/figures/`](assets/figures/README.md), rendered
by [`scripts/plot_paper_figures.py`](scripts/plot_paper_figures.py) directly from
the canonical tables (every plotted number resolves from a record id):

1. `fig1_tokens_vs_wallclock.pdf` — measured K vs real wall clock, the seven
   pruning/whole-image arms;
2. `fig2_same_pixel_readout.pdf` — the same-pixel upscaling decomposition;
3. `fig3_roi_to_auto_funnel.pdf` — known-ROI gain vs the automatic-localization
   funnel;
4. `fig4_resolution_phase.pdf` — the ScreenSpot-Pro 1K→4K phase transition.

## Repository layout

| directory | contents |
| --- | --- |
| `docs/` | preregistrations, result reports, evidence index, research entry |
| `results/canonical_tables/` | machine-readable canonical result tables (this README's numbers) |
| `Qwen_vl/` | main experiment module (Qwen2.5-VL / Qwen3-VL + VLMEvalKit); `scripts/rres_*` per experiment; `baselines/question_triggered_rres.py` reference baseline |
| `LLaVA/` | LLaVA-1.5/1.6 image VQA evaluation and efficiency analysis |
| `LLaVA_Video/` | LLaVA-Video-7B-Qwen2 video evaluation |
| `tools/` | canonical-table extraction (`build_canonical_tables.py`) and link hygiene |
| `assets/` · `reports/` | figures and summary reports |

Method controls covered inside `Qwen_vl/`: no-pruning baselines, HAWK, Foveated,
AttWarp, Glance-ETD, Q-Zoom, SFPruner, CDPruner, DivPrune, HiPrune, plus the
inherited EADP implementation. Usage: [`Qwen_vl/README.md`](Qwen_vl/README.md).

## Reproducing the headline comparisons

```bash
conda env create -f Qwen_vl/environment.yml && conda activate qwen-vl
pip install -e Qwen_vl/VLMEvalKit
export LMUData=$HOME/LMUData GPU_IDS="0" DATASETS="TextVQA_VAL" TOKENS="256"

bash Qwen_vl/scripts/run_baseline.sh        # stock low-budget baseline arms
```

The question-triggered control is also inspectable **without a GPU** (routing
decision and actual processor grid only):

```bash
python Qwen_vl/baselines/question_triggered_rres.py \
  --image poster.jpg --question "What is written on the sign?" --route-only
```

Full-suite reruns of the archived experiments additionally need the datasets and,
for specific arms, the frozen launch scripts under `Qwen_vl/scripts/rres_*`; each
experiment's preregistration is linked from its report in `docs/`.

## The inherited EADP implementation

![](assets/pipeline.png)

This repository also ships the official implementation of **Combating Textual Noise
and Redundancy: Entropy-Aware Dense Visual Token Pruning** (EADP): entropy-aware
dense instruction scoring filters noisy text tokens, and a facility-location-style
submodular objective selects structured token subsets. It is **one of the audited
subjects**, not the method this README argues for. Details:
[`idea.detail.en.md`](idea.detail.en.md).

## Data availability

Published here: reports, run states, audit JSON/JSONL, and freeze manifests. Not
included: per-request SQLite ledgers, raw logs, source images, weights, and feature
caches, excluded under the archive policy recorded in `docs/EVIDENCE_ARCHIVE.md`;
links to them carry the local archive path inline. The archive README
(local-only: `Qwen_vl/outputs/research_archive/20261115/README.md`) lists sizes and
SHA256 digests for every included and excluded path. No benchmark images or
annotations are redistributed — obtain datasets through their official entries. If
you need a specific raw ledger, open an issue and describe the verification purpose.

## License

Our code is released under the **MIT** license ([`LICENSE`](LICENSE)). Inherited
third-party components — `LLaVA/` (upstream LLaVA-VL/LLaVA, Apache-2.0),
`Qwen_vl/VLMEvalKit/` (Apache-2.0), two submodules, and assorted upstream document
snapshots — keep their own licenses, **not** covered by MIT; the per-item list is in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Related repository

This is **Route A (anti-consensus empirical audit)**, scoped to the 1K
single-image regime. Route B (the methods paper — high-resolution local
re-sharpening with label-connected fields, at 4K/8K, 4K GUI and dense multi-page
documents, turning findings 2–3 above into method motivation) lives in
[`label-connected-zoom`](https://github.com/Code-Yan-ZX/label-connected-zoom).
The two operate at different scales; their conclusions do not transfer between them.
