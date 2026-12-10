# Paper figures

Publication-ready vector figures rendered from the canonical result tables. All
numbers drawn here are read from `results/canonical_tables/*.json` at render
time — the plotting script hard-codes only `record_id`s, labels and style.

Regenerate everything (idempotent; fig4 auto-skips while its table is absent):

```bash
python3 scripts/plot_paper_figures.py
```

| Figure | Message | Data table(s) |
| --- | --- | --- |
| [`fig1_tokens_vs_wallclock.pdf`](fig1_tokens_vs_wallclock.pdf) | Measured visual-token budget vs fixed-16-token wall clock: HAWK/EADP pruning keeps ~20% of K but buys only ≈1.15× over Full and runs ≈2× slower than native R-res | `three_domain_full_reference` |
| [`fig2_same_pixel_readout.pdf`](fig2_same_pixel_readout.pdf) | Upscaling already-delivered low-quality pixels: average +1.83 pp [0.98, 2.67]; the 210-question strict-gain stratum is a historical-selection ceiling, not an unbiased gain | `same_pixel_upscale_probe` |
| [`fig3_roi_to_auto_funnel.pdf`](fig3_roi_to_auto_funnel.pdf) | Known-ROI crop gains (+7.75 pp over low-res pixels, +14.75 pp over Q-triggered +18%) do not survive automatic localization: 0/15 historical-gain questions reach a usable selection at 384 px, and the official full-VAL automatic arm is −0.45 pp [−0.94, +0.03] | `roi_readout_160_and_auto_locator` |
| [`fig4_resolution_phase.pdf`](fig4_resolution_phase.pdf) | 1K→4K resolution phase transition: whole-image@K vs low-res-global + known-ROI frontier | `screenspot_resolution_phase` (32 records; run_20261210, amendment-2 normalized-coordinate convention; ROI is an oracle-localized ceiling — see the table's `geometry_note`) |

## Record provenance

- **fig1 (a)** — `hawk.<arm>.<panel>` (`arm_quality`: `estimate` → point label,
  `extra.mean_visual_k` → x) and `hawk.lat.<arm>.<panel>` (`latency_arm`:
  `estimate` → y) for arms `full, hawk20, hawk_entropy20, hawk_facility20,
  hawk_entropy_facility20, eadp20, rres20` × panels `TextVQA_VAL,
  ChartQA_TEST, RealWorldQA`; whole-image anchors `anchors.lat.{question_uniform118,
  uniform118}.TextVQA_VAL` (`estimate` → y, `extra.mean_visual_tokens` → x) with
  scores from `anchors.{question_uniform118, uniform118}.TextVQA_VAL`; realized/
  nominal budget ratio from the table-level `budget_note`. R-res points draw as
  green stars.
- **fig1 (b)** — all ratios computed from the same `hawk.lat.*` medians
  (`t_R-res / t_arm` per benchmark).
- **fig2 (a)** — `u18.arm.A`, `u18.arm.C` (bars), `u18.paired.C-A` (bracket,
  published paired CI; whisker anchored on A's bar top at true scale). Arm B
  has **no full-VAL score row in the table** (only strata contrasts and a timing
  row; the `u18.timing.*` notes state this) → hatched "not measured" placeholder.
- **fig2 (b)** — `u18.strict.gain` `estimate` (bicubic full) + `extra`
  (`nearest N full`, `both full`, `at_least_one_full`, `zero_zero`), N from `n`.
- **fig3 (a)** — bars `oc160.arm.{native, question_uniform118, context_lowcrop,
  context_sourcecrop}` with recomputed absolute 95% CIs (`ci95_low/high`,
  `ci_status=recomputed`) and `extra.visual_k_mean` budget line; brackets
  `oc160.consensus.context_sourcecrop_minus_context_lowcrop` and
  `..._minus_question_uniform118` (published paired CIs).
- **fig3 (b)** — funnel stages `pool_covers → pool_usable → top8_usable →
  top1_usable → selected_usable` from `extra` of `locator.all160.384` (n=160
  census), `locator.pos15.384` (n=15; every stage 0 → highlighted `× 0/15`) and
  `locator.pos15.640`; note box from `locator.pos15.heatmap.384` (14/15) and
  `autroi.val.auto-native` (−0.45 pp [−0.94, 0.03]).
- **fig4** — over `screenspot_resolution_phase.json`: accuracy rows
  `whole{K}.accuracy` / `roi{K}.accuracy` (x = realized tokens of the paired
  `*.latency` row's `extra.mean_actual_tokens`, CI whiskers from recorded
  intervals), latency sub-panel from the `*.latency` rows, and a dashed marker
  at the `crossover` record's `accuracy_crossing` (first scanned budget whose
  paired ROI advantage is significant). The footer states the oracle geometry:
  the ROI crop is the gold box +15% margin, so a constant centre click scores
  100% by construction.

## Measurement-basis caveats baked into the figures

1. **fig1 mixes two latency panels — never read as one mean.** The HAWK points
   are per-parent medians over 8 parents × 3 repeats (`hawk.lat.*`, descriptive
   only); the black/yellow X anchors are 48-request means on TextVQA VAL only
   (`anchors.lat.*`). The five same-budget pruned variants share realized K per
   domain, so their stacks are dodged horizontally and their quality numbers are
   left unlabeled to avoid overplotting (they are labeled in panel b and live in
   the table).
2. **fig1 y is a fixed 16-output-token protocol wall clock** (single A40,
   batch 1), not interactive latency; nominal 20% budgets realize at
   92.36/96.03/96.31% of K (table `budget_note`).
3. **fig2's strict-gain stratum (N=210) was selected on historical A-zero →
   C-full outcomes**: the bicubic-166 / nearest-144 replication counts are a
   mechanism ceiling, not an unbiased estimate of the +18% same-pixel policy;
   the average effect is only the +1.83 pp paired contrast. The B condition's
   accuracy was never measured on the full run (dashed placeholder, no bar).
4. **fig3's 160-question panel is a TextVQA-TRAIN independent-parent, ten-vote
   consensus protocol** (not the VAL consensus scale of fig2), so its absolute
   scores are not comparable to 77.26/79.088; comparisons are only within-panel
   paired contrasts. The auto-locator funnel is a CPU geometry census (no GPU
   re-readout) plus the one official full-VAL automatic-arm contrast.
5. Quality axes are metric-specific (TextVQA: ten-vote consensus; ChartQA:
   relaxed accuracy; RealWorldQA: official match) — no cross-task average.
