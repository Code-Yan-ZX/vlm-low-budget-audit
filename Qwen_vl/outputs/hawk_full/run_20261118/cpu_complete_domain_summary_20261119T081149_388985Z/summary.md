# Complete RealWorldQA and fixed-length costs

Whole run remains partial. RealWorldQA is complete; ChartQA249 per arm (facility250), TextVQA0. Raw SQLite recomputation agrees with saved scores and all timing summaries.

|Arm|Correct/765|Accuracy %|Repair/harm vs HAWK|Repair/harm vs Full|
|---|---:|---:|---:|---:|
|full|527/765|68.889|59/31|—|
|hawk20|499/765|65.229|—|31/59|
|hawk_entropy20|497/765|64.967|13/15|33/63|
|hawk_facility20|500/765|65.359|49/48|26/53|
|hawk_entropy_facility20|493/765|64.444|46/52|26/60|
|eadp20|469/765|61.307|56/86|31/89|
|rres20|496/765|64.837|63/66|35/66|

Fixed cost: within-item3-repeat median, then median over8 distinct parents. Request wall includes opening image, processing, vision, scoring, generation, text decoding and synchronization.

|Dataset|Arm|cap1 ms|fixed16 ms|First logits16 ms|First token16 ms|N→K (median)|Allocated16 GiB|
|---|---|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|full|1283.2|1891.4|1291.6|1292.9|1315.5→1315.5|15.941|
|TextVQA_VAL|hawk20|1107.1|1650.3|1091.7|1093.0|1315.5→263.5|15.717|
|TextVQA_VAL|hawk_entropy20|1114.6|1683.7|1128.3|1129.7|1315.5→263.5|15.717|
|TextVQA_VAL|hawk_facility20|1183.6|1754.3|1192.7|1194.0|1315.5→263.5|15.717|
|TextVQA_VAL|hawk_entropy_facility20|1196.0|1759.3|1197.0|1198.3|1315.5→263.5|15.717|
|TextVQA_VAL|eadp20|1199.7|1756.9|1193.0|1194.1|1315.5→263.5|15.717|
|TextVQA_VAL|rres20|269.3|830.0|266.4|267.4|247→247|15.559|
|ChartQA_TEST|full|1252.5|1865.7|1266.3|1267.4|1290→1290|15.934|
|ChartQA_TEST|hawk20|1078.5|1643.2|1082.3|1083.5|1290→258|15.711|
|ChartQA_TEST|hawk_entropy20|1082.3|1654.2|1090.0|1091.2|1290→258|15.711|
|ChartQA_TEST|hawk_facility20|1190.6|1749.2|1185.1|1186.3|1290→258|15.711|
|ChartQA_TEST|hawk_entropy_facility20|1169.5|1738.0|1174.6|1176.0|1290→258|15.711|
|ChartQA_TEST|eadp20|1166.8|1742.5|1174.7|1176.0|1290→258|15.711|
|ChartQA_TEST|rres20|264.5|825.6|260.7|262.0|247→247|15.561|
|RealWorldQA|full|1721.4|2338.2|1726.7|1727.9|1768→1768|16.112|
|RealWorldQA|hawk20|1482.6|2059.8|1490.6|1491.9|1768→354|15.824|
|RealWorldQA|hawk_entropy20|1475.3|2042.8|1475.4|1476.6|1768→354|15.824|
|RealWorldQA|hawk_facility20|1621.4|2201.0|1634.0|1635.2|1768→354|15.824|
|RealWorldQA|hawk_entropy_facility20|1652.8|2186.3|1618.2|1619.4|1768→354|15.824|
|RealWorldQA|eadp20|1635.7|2208.7|1639.3|1640.5|1768→354|15.824|
|RealWorldQA|rres20|360.2|921.5|355.7|356.7|345→345|15.601|

Stage times below are separate overlapping measurements, not additive. Missing = not applicable/unmeasured.

|Dataset|Arm|vision ms|pruning total ms|HAWK score ms|entropy ms|similarity ms|facility ms|EADP importance ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|full|922.409|0.405|—|—|—|—|—|
|TextVQA_VAL|hawk20|908.169|4.310|0.997|—|—|—|—|
|TextVQA_VAL|hawk_entropy20|933.353|6.827|1.015|0.976|—|—|—|
|TextVQA_VAL|hawk_facility20|909.138|94.572|0.998|—|1.007|87.046|—|
|TextVQA_VAL|hawk_entropy_facility20|909.426|95.378|1.010|0.974|1.015|87.033|—|
|TextVQA_VAL|eadp20|911.705|90.204|—|—|0.847|86.591|1.325|
|TextVQA_VAL|rres20|166.998|0.408|—|—|—|—|—|
|ChartQA_TEST|full|909.616|0.404|—|—|—|—|—|
|ChartQA_TEST|hawk20|896.328|4.419|0.996|—|—|—|—|
|ChartQA_TEST|hawk_entropy20|901.041|6.801|1.014|0.989|—|—|—|
|ChartQA_TEST|hawk_facility20|914.266|92.517|0.996|—|1.002|85.168|—|
|ChartQA_TEST|hawk_entropy_facility20|904.175|94.107|1.017|0.989|1.002|84.494|—|
|ChartQA_TEST|eadp20|898.971|88.548|—|—|0.839|84.777|1.331|
|ChartQA_TEST|rres20|164.860|0.405|—|—|—|—|—|
|RealWorldQA|full|1204.492|0.406|—|—|—|—|—|
|RealWorldQA|hawk20|1204.121|4.679|1.013|—|—|—|—|
|RealWorldQA|hawk_entropy20|1192.736|7.132|0.853|0.913|—|—|—|
|RealWorldQA|hawk_facility20|1193.948|156.543|1.011|—|1.618|148.026|—|
|RealWorldQA|hawk_entropy_facility20|1184.781|155.793|0.854|0.960|1.616|146.439|—|
|RealWorldQA|eadp20|1198.917|152.580|—|—|1.455|148.247|1.316|
|RealWorldQA|rres20|209.446|0.406|—|—|—|—|—|

Exact source JSON paths are saved under each arm/cost cell in summary.json. Complete original values, ranges, first-token boundaries, memory and stage details remain there.

- The original report suppresses full_benchmark_score_percent for every domain while the seven-arm three-domain run remains partial. Independently, all765 RealWorldQA questions and all seven arms are complete and valid; their observed_only_score_percent is the complete native domain score.
- ChartQA has only249 questions per arm, except hawk_facility20 with250; TextVQA has no natural QA. Neither task has a complete quality result here.
- RealWorldQA uses pinned ms-vlmeval0.0.18 exact_matching via can_infer option/text fallback; unresolved/Z counts wrong, no external judge.
- Original full/HAWK use the current released native Qwen2.5-VL-7B implementation and supplied head weights. Full-paper/head-calibration reproduction and historical author execution-tree equivalence are not established.
- EADP20 calls unchanged project EADP helper functions with alpha=.5,beta=2, exact facility greedy and native smoothing on the shared Qwen2.5-VL backbone. It is a same-backbone reference, not replication of the EADP paper tables.
- Fixed costs measure8 prespecified parents per domain, each with3 repeats; use within-item median then parent median. They are not full-benchmark throughput. Cap1 and forced16 differ from natural answer length.
- Stage CUDA intervals can be nested, including pruning_total and its components. Stage values must not be summed into request wall. Prefill is not separately measured.
- Peak allocated includes model tensors. Reserved reflects allocator history, not an independent incremental method-memory claim.
- These public benchmarks have prior project exposure; this is not a new independent confirmation set. Descriptive point estimates and paired churn do not establish significance.
