# Same-region crop diagnostic

Complete: 92/92 QA; 72/72 fixed16 timing records.

| Dataset | n | R-res % | Low-RGB crop % | Original crop % | Uniform % | HR−LR pp (95% parent CI) | Gain / harm |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| ChartQA_TEST | 8 | 37.500 | 37.500 | 37.500 | 62.500 | +0.000 [+0.000, +0.000] | 0 / 0 |
| RealWorldQA | 4 | 50.000 | 50.000 | 50.000 | 75.000 | +0.000 [+0.000, +0.000] | 0 / 0 |
| TextVQA_VAL | 11 | 27.273 | 81.818 | 100.000 | 81.818 | +18.182 [+0.000, +45.455] | 2 / 0 |

| Timing dataset | Arm | Fixed16 ms | First token ms |
| --- | --- | ---: | ---: |
| ChartQA_TEST | rres | 833.62 | 266.38 |
| ChartQA_TEST | crop_lr | 897.34 | 329.40 |
| ChartQA_TEST | crop_hr | 900.29 | 332.36 |
| ChartQA_TEST | uniform | 873.66 | 308.15 |
| RealWorldQA | rres | 940.61 | 367.80 |
| RealWorldQA | crop_lr | 994.07 | 419.10 |
| RealWorldQA | crop_hr | 991.14 | 416.28 |
| RealWorldQA | uniform | 993.37 | 416.78 |
| TextVQA_VAL | rres | 838.12 | 273.58 |
| TextVQA_VAL | crop_lr | 923.27 | 352.93 |
| TextVQA_VAL | crop_hr | 916.74 | 349.79 |
| TextVQA_VAL | uniform | 897.52 | 328.79 |

Uniform observed latency matching across the timed panel:

| Compared crop | Fixed16 uniform/crop | Within ±10% | First-token uniform/crop | Within ±10% |
| --- | ---: | --- | ---: | --- |
| crop_lr | 0.972 | True | 0.932 | True |
| crop_hr | 0.978 | True | 0.940 | True |

Expected-token total absent on 0 records; actual grids/counts are retained in report.json.
Per-item native scores, every dataset/role contrast, paired timing and expected/actual token records are in the JSON files.

| Dataset | Arm | Expected total token range | Actual total token range |
| --- | --- | --- | --- |
| ChartQA_TEST | rres | 247–255 | 247–255 |
| ChartQA_TEST | crop_lr | 297–315 | 297–315 |
| ChartQA_TEST | crop_hr | 297–315 | 297–315 |
| ChartQA_TEST | uniform | 294–323 | 294–323 |
| RealWorldQA | rres | 345–345 | 345–345 |
| RealWorldQA | crop_lr | 393–422 | 393–422 |
| RealWorldQA | crop_hr | 393–422 | 393–422 |
| RealWorldQA | uniform | 400–416 | 400–416 |
| TextVQA_VAL | rres | 234–256 | 234–256 |
| TextVQA_VAL | crop_lr | 306–334 | 306–334 |
| TextVQA_VAL | crop_hr | 306–334 | 306–334 |
| TextVQA_VAL | uniform | 300–336 | 300–336 |

- Oracle, outcome-selected regions from already explored public data; no independent confirmation, learned ROI, deployment selector or novelty claim.
- Original crop versus actual-low-RGB crop is the primary contrast; shared full-image context and source/ROI construction require the separate runtime gates.
- Matching source crop grids controls tokens, not available source detail. Expected and actual token fields are reported separately; absent expected totals remain unknown.
- Uniform cost matching is measured, not assumed: fixed16 and first-token ratios plus per-parent variability are reported, using an observed ±10% rule.
- Native scores retain annotation, numeric-format and alias limitations; TextVQA gains/harms include fractional consensus-score changes.
- Small selected panels/roles and paired bootstrap intervals do not establish population effects, causality or statistical robustness; intervals are unadjusted.
- No cross-task quality macro average. Timing pools are cost summaries only, not a shared accuracy metric or full benchmark throughput.
- Three repeats are aggregated per question before parent-image aggregation. Sampling cannot rule out competition between observations; arm/block clock drift may remain.
- Natural cap2048 truncations stay in the quality denominator; natural latency depends on answer length. Failed/extra attempts are separate from qualified records.
