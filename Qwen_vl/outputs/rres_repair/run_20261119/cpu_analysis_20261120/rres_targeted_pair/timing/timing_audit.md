# Rres与targeted QK：已完成两臂计时独立审查

只读SQLite逻辑快照；两臂三域全部完成，其他臂继续运行。本审查不打开targets、不评分、不加载GPU。

## 固定16 token：父图中位数（ms）

|任务|Rres 请求/首token|targeted 请求/首token|配对请求差均值 [95%CI] ms|targeted/Rres请求比|
|---|---:|---:|---:|---:|
|TextVQA_VAL|829.90/265.90|835.99/270.45|+6.24 [+2.86,+9.82]|1.0073|
|ChartQA_TEST|830.21/265.36|834.30/268.68|+4.40 [+3.37,+5.68]|1.0049|
|RealWorldQA|928.15/360.59|935.20/364.81|+8.15 [+4.21,+12.88]|1.0076|

固定长度下targeted比Rres慢约0.5–0.8%；差异很小且执行臂分时块，不能据此判定因果开销或加速。cap1、完整配对差、原生N/K及vision事件统计见JSON。

## 全量自然回答（保留真实长度）

|任务|Rres父图中位请求ms|targeted父图中位请求ms|Rres/targeted平均输出token|
|---|---:|---:|---:|
|TextVQA_VAL|355.78|353.69|3.7806/3.7204|
|ChartQA_TEST|397.16|401.83|4.4380/4.4332|
|RealWorldQA|518.19|521.61|8.6680/8.1425|

计时288条、自然QA16530条；接口/长度/原生几何/成对输入违规合计0；资源竞争flag 0条。已登记两臂attempt全部qualified。

- Two arms were evaluated in separate sequential time blocks; image pairing and three within-block repeats cannot remove thermal/clock/session drift.
- Fixed timing: eight parent images per dataset, three repeats; paired CIs condition on this small panel and are unadjusted for multiple comparisons.
- Natural latency includes output-length and EOS changes; a faster natural mean is not a compute-speed gain.
- First-token and full-request boundaries are separate; CUDA-event vision stages are not additive to wall time or an independent LLM/prefill measurement.
- Resource telemetry is sampled and cannot prove continuous/graphics isolation; zero flagged competition is a sampled qualification.
- Peak allocated includes resident model and adapter state; it is not incremental adapter memory.
- Public full benchmarks were previously observed; this completed-arm comparison is authorized interim analysis, not final evidence for the still-running five-arm study.
