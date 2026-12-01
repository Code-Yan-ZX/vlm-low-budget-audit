# Independent raw-QA quality audit

All 57,855 original QA responses rescored from read-only SQLite and private native targets.
Latest report per-question and aggregate mismatches: 0

| Dataset | Full | HAWK | entropy | facility | both | EADP | R-res |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TextVQA_VAL | 85.3360 | 83.2000 | 83.3580 | 81.7660 | 81.6460 | 71.8240 | 77.2600 |
| ChartQA_TEST | 86.7600 | 77.1600 | 76.9600 | 74.9600 | 74.5200 | 65.1200 | 83.1600 |
| RealWorldQA | 68.8889 | 65.2288 | 64.9673 | 65.3595 | 64.4444 | 61.3072 | 64.8366 |

| Dataset | Candidate−reference | Δ pp | Parent-paired 95% CI | Repairs | Harms |
| --- | --- | ---: | --- | ---: | ---: |
| TextVQA_VAL | hawk20_minus_full | -2.1360 | [-2.7128, -1.5527] | 117 | 236 |
| TextVQA_VAL | hawk_entropy20_minus_hawk20 | +0.1580 | [-0.2233, +0.5365] | 77 | 76 |
| TextVQA_VAL | hawk_facility20_minus_hawk20 | -1.4340 | [-2.1320, -0.7476] | 199 | 291 |
| TextVQA_VAL | hawk_entropy_facility20_minus_hawk20 | -1.5540 | [-2.2400, -0.8551] | 202 | 295 |
| TextVQA_VAL | eadp20_minus_hawk20 | -11.3760 | [-12.4563, -10.2827] | 247 | 912 |
| TextVQA_VAL | rres20_minus_hawk20 | -5.9400 | [-6.9476, -4.9662] | 281 | 625 |
| TextVQA_VAL | rres20_minus_full | -8.0760 | [-9.0278, -7.1157] | 196 | 653 |
| TextVQA_VAL | hawk_entropy_facility20_minus_hawk_facility20 | -0.1200 | [-0.5272, +0.2836] | 84 | 84 |
| TextVQA_VAL | hawk_entropy_facility20_minus_hawk_entropy20 | -1.7120 | [-2.4096, -1.0156] | 201 | 298 |
| TextVQA_VAL | entropy_facility_interaction | -0.2780 | [-0.8114, +0.2570] | — | — |
| ChartQA_TEST | hawk20_minus_full | -9.6000 | [-10.9600, -8.2454] | 36 | 276 |
| ChartQA_TEST | hawk_entropy20_minus_hawk20 | -0.2000 | [-1.0032, +0.6298] | 54 | 59 |
| ChartQA_TEST | hawk_facility20_minus_hawk20 | -2.2000 | [-3.7882, -0.6349] | 164 | 219 |
| ChartQA_TEST | hawk_entropy_facility20_minus_hawk20 | -2.6400 | [-4.1833, -1.0946] | 160 | 226 |
| ChartQA_TEST | eadp20_minus_hawk20 | -12.0400 | [-13.9824, -10.1047] | 152 | 453 |
| ChartQA_TEST | rres20_minus_hawk20 | +6.0000 | [+4.5253, +7.4849] | 251 | 101 |
| ChartQA_TEST | rres20_minus_full | -3.6000 | [-4.6951, -2.5142] | 54 | 144 |
| ChartQA_TEST | hawk_entropy_facility20_minus_hawk_facility20 | -0.4400 | [-1.4689, +0.6034] | 73 | 84 |
| ChartQA_TEST | hawk_entropy_facility20_minus_hawk_entropy20 | -2.4400 | [-3.9364, -0.8870] | 154 | 215 |
| ChartQA_TEST | entropy_facility_interaction | -0.2400 | [-1.5274, +1.0672] | — | — |
| RealWorldQA | hawk20_minus_full | -3.6601 | [-6.1278, -1.1780] | 31 | 59 |
| RealWorldQA | hawk_entropy20_minus_hawk20 | -0.2614 | [-1.5707, +1.0472] | 13 | 15 |
| RealWorldQA | hawk_facility20_minus_hawk20 | +0.1307 | [-2.3560, +2.6178] | 49 | 48 |
| RealWorldQA | hawk_entropy_facility20_minus_hawk20 | -0.7843 | [-3.2681, +1.7016] | 46 | 52 |
| RealWorldQA | eadp20_minus_hawk20 | -3.9216 | [-6.9372, -0.7874] | 56 | 86 |
| RealWorldQA | rres20_minus_hawk20 | -0.3922 | [-3.2765, +2.4837] | 63 | 66 |
| RealWorldQA | rres20_minus_full | -4.0523 | [-6.5531, -1.5666] | 35 | 66 |
| RealWorldQA | hawk_entropy_facility20_minus_hawk_facility20 | -0.9150 | [-2.0970, +0.2614] | 7 | 14 |
| RealWorldQA | hawk_entropy_facility20_minus_hawk_entropy20 | -0.5229 | [-3.1291, +1.9660] | 48 | 52 |
| RealWorldQA | entropy_facility_interaction | -0.6536 | [-2.4837, +1.1765] | — | — |

10,000 parent-cluster percentile bootstrap replicates, seed20261120; descriptive, unadjusted intervals.
TextVQA counts any positive/negative native fractional-score change. No pooled cross-task metric.
See quality_audit.json for split scores, provenance and limitations.
