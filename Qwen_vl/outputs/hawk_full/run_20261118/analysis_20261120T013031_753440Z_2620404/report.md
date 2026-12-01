# Full three-task HAWK study

Run state: **complete**. Accepted QA: 57855/57855. Fixed timing keys: 1008/1008.

Official full/HAWK reproduction, experimental combinations, EADP and resolution references are labelled separately. Partial observations retain the original full task denominators and are not reported as full benchmark results. No cross-task macro average is calculated.

## Native quality

| Dataset | Arm | Family | Observed/expected | Full benchmark % | Observed-only % | Empty | Truncated | Failed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | official_release | 5000/5000 | 85.34 | 85.34 | 0 | 0 | 0 |
| TextVQA_VAL | hawk20 | official_release | 5000/5000 | 83.20 | 83.20 | 0 | 0 | 0 |
| TextVQA_VAL | hawk_entropy20 | experimental_combination | 5000/5000 | 83.36 | 83.36 | 0 | 0 | 0 |
| TextVQA_VAL | hawk_facility20 | experimental_combination | 5000/5000 | 81.77 | 81.77 | 0 | 0 | 0 |
| TextVQA_VAL | hawk_entropy_facility20 | experimental_combination | 5000/5000 | 81.65 | 81.65 | 0 | 0 | 0 |
| TextVQA_VAL | eadp20 | EADP_reference | 5000/5000 | 71.82 | 71.82 | 0 | 2 | 0 |
| TextVQA_VAL | rres20 | resolution_reference | 5000/5000 | 77.26 | 77.26 | 0 | 0 | 0 |
| ChartQA_TEST | full | official_release | 2500/2500 | 86.76 | 86.76 | 0 | 0 | 0 |
| ChartQA_TEST | hawk20 | official_release | 2500/2500 | 77.16 | 77.16 | 0 | 0 | 0 |
| ChartQA_TEST | hawk_entropy20 | experimental_combination | 2500/2500 | 76.96 | 76.96 | 0 | 0 | 0 |
| ChartQA_TEST | hawk_facility20 | experimental_combination | 2500/2500 | 74.96 | 74.96 | 0 | 0 | 0 |
| ChartQA_TEST | hawk_entropy_facility20 | experimental_combination | 2500/2500 | 74.52 | 74.52 | 0 | 0 | 0 |
| ChartQA_TEST | eadp20 | EADP_reference | 2500/2500 | 65.12 | 65.12 | 0 | 0 | 0 |
| ChartQA_TEST | rres20 | resolution_reference | 2500/2500 | 83.16 | 83.16 | 0 | 0 | 0 |
| RealWorldQA | full | official_release | 765/765 | 68.89 | 68.89 | 0 | 0 | 0 |
| RealWorldQA | hawk20 | official_release | 765/765 | 65.23 | 65.23 | 0 | 0 | 0 |
| RealWorldQA | hawk_entropy20 | experimental_combination | 765/765 | 64.97 | 64.97 | 0 | 0 | 0 |
| RealWorldQA | hawk_facility20 | experimental_combination | 765/765 | 65.36 | 65.36 | 0 | 0 | 0 |
| RealWorldQA | hawk_entropy_facility20 | experimental_combination | 765/765 | 64.44 | 64.44 | 0 | 0 | 0 |
| RealWorldQA | eadp20 | EADP_reference | 765/765 | 61.31 | 61.31 | 0 | 0 | 0 |
| RealWorldQA | rres20 | resolution_reference | 765/765 | 64.84 | 64.84 | 0 | 0 | 0 |

ChartQA test_human/test_augmented scores, native fractional TextVQA scores, and paired repair/harm versus full (plus versus HAWK for combinations) are in report.json and paired_scores.jsonl. Native question weights are preserved.

## Paper Table3 reference: original arms only

| Dataset | Arm | Paper % | Completed full-run % | Difference pp |
|---|---|---:|---:|---:|
| TextVQA_VAL | full | 85.20 | 85.34 | 0.14 |
| TextVQA_VAL | hawk20 | 83.00 | 83.20 | 0.20 |
| ChartQA_TEST | full | 86.20 | 86.76 | 0.56 |
| ChartQA_TEST | hawk20 | 76.80 | 77.16 | 0.36 |
| RealWorldQA | full | 67.70 | 68.89 | 1.19 |
| RealWorldQA | hawk20 | 65.00 | 65.23 | 0.23 |

Reference: [HAWK Table3](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_HAWK_Head_Importance-Aware_Visual_Token_Pruning_in_Multimodal_Models_CVPR_2026_paper.pdf). Combinations have no paper replication target. Numerical agreement does not prove historical binary equivalence; numerical disagreement alone does not diagnose implementation failure.

## Natural-answer costs

All accepted natural responses are summarized here; sampled-resource-clear subsets are separate in JSON. Generated length, early EOS and truncation affect natural latency.

| Dataset | Arm | Requests | Parent images | Request ms median across parent medians | First logits ms | First token ms | Mean generated tokens per question |
|---|---|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | 5000 | 3166 | 1403.30 | 1300.18 | 1301.66 | 3.85 |
| TextVQA_VAL | hawk20 | 5000 | 3166 | 1218.59 | 1121.86 | 1123.36 | 3.85 |
| TextVQA_VAL | hawk_entropy20 | 5000 | 3166 | 1220.73 | 1122.81 | 1124.28 | 3.85 |
| TextVQA_VAL | hawk_facility20 | 5000 | 3166 | 1313.19 | 1214.33 | 1215.89 | 3.81 |
| TextVQA_VAL | hawk_entropy_facility20 | 5000 | 3166 | 1313.98 | 1217.94 | 1219.43 | 3.80 |
| TextVQA_VAL | eadp20 | 5000 | 3166 | 1304.82 | 1211.40 | 1212.92 | 4.51 |
| TextVQA_VAL | rres20 | 5000 | 3166 | 357.10 | 270.78 | 272.15 | 3.78 |
| ChartQA_TEST | full | 2500 | 1509 | 1430.28 | 1282.25 | 1283.70 | 4.42 |
| ChartQA_TEST | hawk20 | 2500 | 1509 | 1242.16 | 1105.96 | 1107.50 | 4.48 |
| ChartQA_TEST | hawk_entropy20 | 2500 | 1509 | 1245.79 | 1108.66 | 1110.09 | 4.44 |
| ChartQA_TEST | hawk_facility20 | 2500 | 1509 | 1333.22 | 1196.16 | 1197.56 | 4.48 |
| ChartQA_TEST | hawk_entropy_facility20 | 2500 | 1509 | 1338.92 | 1199.82 | 1201.29 | 4.47 |
| ChartQA_TEST | eadp20 | 2500 | 1509 | 1333.03 | 1195.23 | 1196.68 | 4.59 |
| ChartQA_TEST | rres20 | 2500 | 1509 | 399.89 | 267.35 | 268.77 | 4.44 |
| RealWorldQA | full | 765 | 762 | 1923.12 | 1763.42 | 1764.97 | 9.15 |
| RealWorldQA | hawk20 | 765 | 762 | 1665.80 | 1518.49 | 1519.93 | 9.08 |
| RealWorldQA | hawk_entropy20 | 765 | 762 | 1665.39 | 1517.37 | 1518.93 | 9.28 |
| RealWorldQA | hawk_facility20 | 765 | 762 | 1817.92 | 1671.24 | 1672.71 | 9.34 |
| RealWorldQA | hawk_entropy_facility20 | 765 | 762 | 1818.64 | 1673.30 | 1674.66 | 9.43 |
| RealWorldQA | eadp20 | 765 | 762 | 1814.56 | 1669.18 | 1670.70 | 9.39 |
| RealWorldQA | rres20 | 765 | 762 | 518.58 | 362.84 | 364.14 | 8.67 |

## Independent fixed-length timings

Only complete three-repeat groups with runner-sampled resource clearance enter this table. Per-question repeat medians precede parent-image aggregation. Missing boundaries remain unmeasured.

| Dataset | Arm | Cap | Complete items/8 | Request ms | First logits ms | First token ms | Prefill ms | Scorer ms | Selection ms | Peak allocated MiB | Reserved MiB (allocator state) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | 1 | 8/8 | 1283.15 | 1281.35 | 1282.63 | — | — | — | 16323.54 | 34342.00 |
| TextVQA_VAL | full | 16 | 8/8 | 1891.37 | 1291.58 | 1292.94 | — | — | — | 16323.54 | 34342.00 |
| TextVQA_VAL | hawk20 | 1 | 8/8 | 1107.09 | 1105.18 | 1106.52 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk20 | 16 | 8/8 | 1650.28 | 1091.68 | 1092.97 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_entropy20 | 1 | 8/8 | 1114.57 | 1113.08 | 1114.24 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_entropy20 | 16 | 8/8 | 1683.73 | 1128.30 | 1129.68 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_facility20 | 1 | 8/8 | 1183.57 | 1181.69 | 1182.99 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_facility20 | 16 | 8/8 | 1754.33 | 1192.69 | 1193.96 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_entropy_facility20 | 1 | 8/8 | 1195.98 | 1194.03 | 1195.46 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | hawk_entropy_facility20 | 16 | 8/8 | 1759.30 | 1197.04 | 1198.31 | — | — | — | 16093.86 | 34342.00 |
| TextVQA_VAL | eadp20 | 1 | 8/8 | 1199.73 | 1197.69 | 1199.18 | — | — | — | 16093.98 | 34342.00 |
| TextVQA_VAL | eadp20 | 16 | 8/8 | 1756.95 | 1192.96 | 1194.10 | — | — | — | 16093.98 | 34342.00 |
| TextVQA_VAL | rres20 | 1 | 8/8 | 269.31 | 267.77 | 268.89 | — | — | — | 15932.77 | 34342.00 |
| TextVQA_VAL | rres20 | 16 | 8/8 | 830.04 | 266.36 | 267.43 | — | — | — | 15932.77 | 34342.00 |
| ChartQA_TEST | full | 1 | 8/8 | 1252.52 | 1250.87 | 1252.09 | — | — | — | 16316.40 | 34342.00 |
| ChartQA_TEST | full | 16 | 8/8 | 1865.66 | 1266.27 | 1267.41 | — | — | — | 16316.40 | 34342.00 |
| ChartQA_TEST | hawk20 | 1 | 8/8 | 1078.47 | 1076.51 | 1077.95 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk20 | 16 | 8/8 | 1643.21 | 1082.27 | 1083.55 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_entropy20 | 1 | 8/8 | 1082.28 | 1080.13 | 1081.68 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_entropy20 | 16 | 8/8 | 1654.19 | 1090.05 | 1091.19 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_facility20 | 1 | 8/8 | 1190.58 | 1188.80 | 1190.03 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_facility20 | 16 | 8/8 | 1749.24 | 1185.06 | 1186.31 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_entropy_facility20 | 1 | 8/8 | 1169.53 | 1167.86 | 1169.02 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | hawk_entropy_facility20 | 16 | 8/8 | 1738.04 | 1174.56 | 1176.05 | — | — | — | 16087.77 | 34342.00 |
| ChartQA_TEST | eadp20 | 1 | 8/8 | 1166.79 | 1165.17 | 1166.30 | — | — | — | 16087.93 | 34342.00 |
| ChartQA_TEST | eadp20 | 16 | 8/8 | 1742.45 | 1174.65 | 1176.03 | — | — | — | 16087.93 | 34342.00 |
| ChartQA_TEST | rres20 | 1 | 8/8 | 264.55 | 262.85 | 264.06 | — | — | — | 15934.84 | 34342.00 |
| ChartQA_TEST | rres20 | 16 | 8/8 | 825.61 | 260.72 | 261.96 | — | — | — | 15934.84 | 34342.00 |
| RealWorldQA | full | 1 | 8/8 | 1721.38 | 1719.47 | 1720.86 | — | — | — | 16498.67 | 34342.00 |
| RealWorldQA | full | 16 | 8/8 | 2338.16 | 1726.73 | 1727.88 | — | — | — | 16498.67 | 34342.00 |
| RealWorldQA | hawk20 | 1 | 8/8 | 1482.58 | 1480.74 | 1482.03 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk20 | 16 | 8/8 | 2059.83 | 1490.61 | 1491.89 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_entropy20 | 1 | 8/8 | 1475.28 | 1473.41 | 1474.73 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_entropy20 | 16 | 8/8 | 2042.84 | 1475.38 | 1476.61 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_facility20 | 1 | 8/8 | 1621.44 | 1619.62 | 1620.93 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_facility20 | 16 | 8/8 | 2201.04 | 1634.04 | 1635.25 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_entropy_facility20 | 1 | 8/8 | 1652.85 | 1651.20 | 1652.35 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | hawk_entropy_facility20 | 16 | 8/8 | 2186.34 | 1618.23 | 1619.43 | — | — | — | 16203.56 | 34342.00 |
| RealWorldQA | eadp20 | 1 | 8/8 | 1635.70 | 1633.98 | 1635.20 | — | — | — | 16203.82 | 34342.00 |
| RealWorldQA | eadp20 | 16 | 8/8 | 2208.66 | 1639.28 | 1640.53 | — | — | — | 16203.82 | 34342.00 |
| RealWorldQA | rres20 | 1 | 8/8 | 360.24 | 358.68 | 359.76 | — | — | — | 15975.90 | 34342.00 |
| RealWorldQA | rres20 | 16 | 8/8 | 921.50 | 355.66 | 356.72 | — | — | — | 15975.90 | 34342.00 |

Scorer, selection and individual variant CUDA-event stages are retained with their source names in JSON. They are not summed into wall time. First logits are not substituted for first token. All attempts, including failed/contaminated retries and unfinished attempts, are accounted separately from accepted records.

## Integrity and scope

Detected anomalies: 0; missing QA keys: 0; missing fixed timing keys: 0.

- Only full and hawk20 reproduce the current official HAWK release. Entropy/facility combinations are experimental variants; EADP and direct resizing are additional references.
- The current official release postdates CVPR and includes per-head L2 normalization, ceil retention and generation-state fixes. Original CVPR experiment binaries and the full original head-ablation procedure are not reconstructed.
- Local TSV bytes match pinned ms-vlmeval0.0.18 MD5, but identical materialization/prompt/metric versions in every historical author run are not established.
- Partial observations always retain the full expected8265 questions per arm across tasks; full-run benchmark scores and paper deltas are withheld until completion. No cross-task macro average is computed.
- Native quality is averaged over questions, preserving multiple questions on the same image. Cost medians additionally aggregate within parent images to avoid extra image weight.
- Natural-answer elapsed time depends on generated length and is separate from cap1/fixed16 timing probes. First logits, first emitted token and prefill are different boundaries; absent measurements remain missing.
- Component stage durations may be CUDA-event durations and are not added to wall-clock time. Scorer/selection stage names and their source fields are retained explicitly.
- Peak allocated includes model tensors. Reserved is allocator state and is not an independent or incremental method-memory claim.
- All failed/contaminated/retried attempts remain in attempts accounting; accepted records alone do not represent total work or experiment cost.
- Resource qualification uses the runner's captured observations and telemetry. It cannot rule out activity between samples or graphics contexts.
- Full public benchmarks include prior exposure and any explicitly disclosed reserved-identity overlap; they are not an independent confirmation set.
- No automatic significance, SOTA, or universal-superiority conclusion follows from component combinations or numerical paper differences.
