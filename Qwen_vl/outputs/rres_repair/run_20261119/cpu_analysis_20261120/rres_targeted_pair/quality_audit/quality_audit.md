# R-res versus targeted QK: complete paired quality

Frozen metric/targets; raw read-only WAL-aware SQLite snapshot. Both arms are complete across all registered questions.

| Dataset | Questions | R-res % | targeted QK % | Δ pp | Parent-paired 95% CI | Repair / harm |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| TextVQA_VAL | 5000 | 77.260 | 76.834 | -0.426 | [-0.952, +0.099] | 137 / 157 |
| ChartQA_TEST | 2500 | 83.160 | 83.920 | +0.760 | [+0.203, +1.313] | 34 / 15 |
| RealWorldQA | 765 | 64.837 | 65.229 | +0.392 | [-0.784, +1.569] | 12 / 9 |

10,000 parent-cluster paired bootstrap replicates; original per-parent question counts retained. Unadjusted descriptive intervals.
TextVQA repair/harm counts include fractional score changes. Random-head control remains necessary to attribute benefit to the targeting rule.
Input geometry/prompt/token hashes matched between arms on all8265 questions. Historical R-res output IDs: 8265 identical, 0 different.
