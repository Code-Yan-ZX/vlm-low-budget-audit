# Canonical result tables

Machine-readable extracts of the five result sets the repository cites most often.
Each table ships as `.json` (full metadata per record) and `.csv` (same records, flat).

| Table | Covers | Records |
| --- | --- | ---: |
| [`three_domain_full_reference`](three_domain_full_reference.csv) · [json](three_domain_full_reference.json) | Three complete benchmarks (TextVQA VAL 5,000; ChartQA TEST 2,500; RealWorldQA 765): HAWK/EADP pruning arms vs Full and native R-res (hawk_full run), plus the whole-image policy anchors native R-res / question-triggered +18% / all-questions +18% (rres_evidence_full run), with fixed-16 token latency | 107 |
| [`same_pixel_upscale_probe`](same_pixel_upscale_probe.csv) · [json](same_pixel_upscale_probe.json) | Upscaling the *already delivered low-quality pixels* (no new source information): the 2026-11-16 strata probe and the 2026-11-24 full-5,000-question +18% same-pixel replay (bicubic vs nearest neighbour, timing) | 40 |
| [`roi_readout_160_and_auto_locator`](roi_readout_160_and_auto_locator.csv) · [json](roi_readout_160_and_auto_locator.json) | Independent 160-parent four-arm same-budget crop confirmation, the official full-VAL automatic-ROI run, and the CPU geometry/heatmap diagnostics of why auto-localization loses the known-box gain | 61 |
| [`field_confusion_infovqa`](field_confusion_infovqa.csv) · [json](field_confusion_infovqa.json) | InfographicVQA author-question field crosstalk: 13 project-unanswered parents × 2 image orders × 3 target doses, strict correct-to-rival events, control accuracy deltas | 40 |
| [`cross_question_cache_calibration`](cross_question_cache_calibration.csv) · [json](cross_question_cache_calibration.json) | Same-image multi-question cache costs: four-arm measured calibration (8 pages × 16 tokens), six-question pilot sessions (cost ratio, author EM), equal-capacity calibrated replay projection | 27 |
| [`qwen3_three_domain_anchor`](qwen3_three_domain_anchor.csv) · [json](qwen3_three_domain_anchor.json) | Cross-backbone anchors on Qwen3-VL-8B (same A40, same 8,265-question manifest, metrics, trigger): native R-res / question-triggered +18% / uniform +18% / EADP-facility pruning; 33,060/33,060 natural QA, parent-bootstrap intervals, fixed-16 wall clock. Key contrasts: question−native +1.08 pp on TextVQA, +1.32 on ChartQA, +0.26 on RealWorldQA; pruning +1.74 TextVQA / −5.80 ChartQA at +13.5% wall clock | 55 |
| [`screenspot_resolution_phase`](screenspot_resolution_phase.csv) · [json](screenspot_resolution_phase.json) | ScreenSpot-Pro 1K→4K phase transition (600-task roster, 5,400 requests): whole-image@K vs 256-token global + known-ROI crop; accuracy and end-to-end latency per K with the measured crossing record. Whole-image 9.0→50.3% over 256→4096 tokens; ROI 95.2% at 512 (oracle-localized ceiling, see `geometry_note`) | 32 |

## Record schema

Every record carries `n` + `n_unit` (sample size), `estimate` (point estimate), and
`ci95_low` / `ci95_high` (95% interval) with `ci_status` marking where the interval
came from:

- `published` — verbatim from the frozen raw report (paired percentile bootstrap on
  parent images unless `ci_method` says otherwise);
- `recomputed` — percentile parent bootstrap run by
  [`tools/build_canonical_tables.py`](../../tools/build_canonical_tables.py)
  (seed 20261209) on the frozen per-parent rows, because the source publishes only
  means or only contrast intervals;
- `not_published` — the frozen source legitimately has no sampling interval for this
  quantity (absolute arms whose intervals live in the paired contrast records,
  descriptive count strata, deterministic CPU replays). Paired contrasts carry the
  published intervals in those cases.

`source_path` is relative to `Qwen_vl/outputs/` (paths starting with `docs/` are in the
repository). Each record's `ledger` field says whether that raw file ships in this
repository (`in-repo`) or exists only on the authors' machine (`local-only`; see
[Data availability](../../README.md#data-availability) and `docs/EVIDENCE_ARCHIVE.md`).
For local-only sources these tables are the published record; docs links that used to
point at them now resolve here.

## Regenerating

```bash
python3 tools/build_canonical_tables.py   # requires the local Qwen_vl/outputs/ ledgers
```
