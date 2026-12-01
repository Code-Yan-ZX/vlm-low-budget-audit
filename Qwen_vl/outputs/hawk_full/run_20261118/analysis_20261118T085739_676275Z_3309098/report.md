# Full three-task HAWK study

Run state: **partial**. Accepted QA: 0/57855. Fixed timing keys: 30/1008.

Official full/HAWK reproduction, experimental combinations, EADP and resolution references are labelled separately. Partial observations retain the original full task denominators and are not reported as full benchmark results. No cross-task macro average is calculated.

## Native quality

| Dataset | Arm | Family | Observed/expected | Full benchmark % | Observed-only % | Empty | Truncated | Failed |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | official_release | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | hawk20 | official_release | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | hawk_entropy20 | experimental_combination | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | hawk_facility20 | experimental_combination | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | hawk_entropy_facility20 | experimental_combination | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | eadp20 | EADP_reference | 0/5000 | — | — | 0 | 0 | 0 |
| TextVQA_VAL | rres20 | resolution_reference | 0/5000 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | full | official_release | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | hawk20 | official_release | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | hawk_entropy20 | experimental_combination | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | hawk_facility20 | experimental_combination | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | hawk_entropy_facility20 | experimental_combination | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | eadp20 | EADP_reference | 0/2500 | — | — | 0 | 0 | 0 |
| ChartQA_TEST | rres20 | resolution_reference | 0/2500 | — | — | 0 | 0 | 0 |
| RealWorldQA | full | official_release | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | hawk20 | official_release | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | hawk_entropy20 | experimental_combination | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | hawk_facility20 | experimental_combination | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | hawk_entropy_facility20 | experimental_combination | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | eadp20 | EADP_reference | 0/765 | — | — | 0 | 0 | 0 |
| RealWorldQA | rres20 | resolution_reference | 0/765 | — | — | 0 | 0 | 0 |

ChartQA test_human/test_augmented scores, native fractional TextVQA scores, and paired repair/harm versus full (plus versus HAWK for combinations) are in report.json and paired_scores.jsonl. Native question weights are preserved.

## Paper Table3 reference: original arms only

| Dataset | Arm | Paper % | Completed full-run % | Difference pp |
|---|---|---:|---:|---:|
| TextVQA_VAL | full | 85.20 | — | — |
| TextVQA_VAL | hawk20 | 83.00 | — | — |
| ChartQA_TEST | full | 86.20 | — | — |
| ChartQA_TEST | hawk20 | 76.80 | — | — |
| RealWorldQA | full | 67.70 | — | — |
| RealWorldQA | hawk20 | 65.00 | — | — |

Reference: [HAWK Table3](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_HAWK_Head_Importance-Aware_Visual_Token_Pruning_in_Multimodal_Models_CVPR_2026_paper.pdf). Combinations have no paper replication target. Numerical agreement does not prove historical binary equivalence; numerical disagreement alone does not diagnose implementation failure.

## Natural-answer costs

All accepted natural responses are summarized here; sampled-resource-clear subsets are separate in JSON. Generated length, early EOS and truncation affect natural latency.

| Dataset | Arm | Requests | Parent images | Request ms median across parent medians | First logits ms | First token ms | Mean generated tokens per question |
|---|---|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | 0 | 0 | — | — | — | — |
| TextVQA_VAL | hawk20 | 0 | 0 | — | — | — | — |
| TextVQA_VAL | hawk_entropy20 | 0 | 0 | — | — | — | — |
| TextVQA_VAL | hawk_facility20 | 0 | 0 | — | — | — | — |
| TextVQA_VAL | hawk_entropy_facility20 | 0 | 0 | — | — | — | — |
| TextVQA_VAL | eadp20 | 0 | 0 | — | — | — | — |
| TextVQA_VAL | rres20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | full | 0 | 0 | — | — | — | — |
| ChartQA_TEST | hawk20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | hawk_entropy20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | hawk_facility20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | hawk_entropy_facility20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | eadp20 | 0 | 0 | — | — | — | — |
| ChartQA_TEST | rres20 | 0 | 0 | — | — | — | — |
| RealWorldQA | full | 0 | 0 | — | — | — | — |
| RealWorldQA | hawk20 | 0 | 0 | — | — | — | — |
| RealWorldQA | hawk_entropy20 | 0 | 0 | — | — | — | — |
| RealWorldQA | hawk_facility20 | 0 | 0 | — | — | — | — |
| RealWorldQA | hawk_entropy_facility20 | 0 | 0 | — | — | — | — |
| RealWorldQA | eadp20 | 0 | 0 | — | — | — | — |
| RealWorldQA | rres20 | 0 | 0 | — | — | — | — |

## Independent fixed-length timings

Only complete three-repeat groups with runner-sampled resource clearance enter this table. Per-question repeat medians precede parent-image aggregation. Missing boundaries remain unmeasured.

| Dataset | Arm | Cap | Complete items/8 | Request ms | First logits ms | First token ms | Prefill ms | Scorer ms | Selection ms | Peak allocated MiB | Reserved MiB (allocator state) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TextVQA_VAL | full | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | full | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_entropy20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_entropy20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_entropy_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | hawk_entropy_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | eadp20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | eadp20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | rres20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| TextVQA_VAL | rres20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | full | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | full | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_entropy20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_entropy20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_entropy_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | hawk_entropy_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | eadp20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | eadp20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | rres20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| ChartQA_TEST | rres20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | full | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | full | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_entropy20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_entropy20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_entropy_facility20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | hawk_entropy_facility20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | eadp20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | eadp20 | 16 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | rres20 | 1 | 0/8 | — | — | — | — | — | — | — | — |
| RealWorldQA | rres20 | 16 | 0/8 | — | — | — | — | — | — | — | — |

Scorer, selection and individual variant CUDA-event stages are retained with their source names in JSON. They are not summed into wall time. First logits are not substituted for first token. All attempts, including failed/contaminated retries and unfinished attempts, are accounted separately from accepted records.

## Integrity and scope

Detected anomalies: 2; missing QA keys: 57855; missing fixed timing keys: 978.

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
