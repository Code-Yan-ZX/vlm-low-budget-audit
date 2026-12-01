# HAWK全量计时独立CPU审查

原SQLite只读复算；未打开评测答案，未加载模型/GPU，未改原结果。

正式计时1008/1008，336组各3重复；资格/长度/结构违规=0，与正式报告差异=0。自然QA57855/57855，与报告重算差异=0。

## 固定16输出token：父图中位数（ms）

|任务|Full 请求/首token|HAWK 请求/首token|Rres 请求/首token|Full/HAWK 请求倍数|HAWK/Rres 请求倍数|
|---|---:|---:|---:|---:|---:|
|TextVQA_VAL|1891.37/1292.94|1650.28/1092.97|830.04/267.43|1.146×|1.988×|
|ChartQA_TEST|1865.66/1267.41|1643.21/1083.55|825.61/261.96|1.135×|1.990×|
|RealWorldQA|2338.16/1727.88|2059.83/1491.89|921.50/356.72|1.135×|2.235×|

## 固定16的原始vision CUDA-event中位数（ms）

|任务|Full|HAWK|Rres|
|---|---:|---:|---:|
|TextVQA_VAL|922.41|908.17|167.00|
|ChartQA_TEST|909.62|896.33|164.86|
|RealWorldQA|1204.49|1204.12|209.45|

LLM/prefill独立时长未采集，不把墙钟减去CUDA-event当纯LLM时长。HAWK的vision输入N不变，Rres同时减少编码成本。

## 全量实际K差异：Rres K减HAWK目标K（按题加权）

|任务|题数|负/零/正|差值 min / median / p95 / max|Rres/HAWK K均值|
|---|---:|---:|---:|---:|
|TextVQA_VAL|5000|5000/0/0|-63/-18.0/-10.0/-1|0.9236|
|ChartQA_TEST|2500|2304/0/196|-36/-11.0/13.0/34|0.9603|
|RealWorldQA|765|765/0/0|-32/-9.0/-9.0/-4|0.9631|
|ALL|8265|8069/0/196|-63/-17.0/-8.0/34|0.9384|

JSON保存完整整数差值直方图、均值/分位数和按独立父图重算。Rres没有严格同K，禁止写成同token预算已精确匹配。

## 自然QA全量：请求长尾与生成长度

所有条目保留真实生成长度和资源flag，不是固定长度独立计时。

|任务|臂|QA数|父图中位请求ms|按题p95 ms|按题p99 ms|最大ms|平均输出token|资源竞争数|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|full|5000|1403.30|1576.13|1754.77|46650.38|3.8550|0|
|TextVQA_VAL|hawk20|5000|1218.59|1381.08|1540.51|43927.53|3.8480|0|
|TextVQA_VAL|hawk_entropy20|5000|1220.73|1381.66|1550.52|42647.78|3.8462|0|
|TextVQA_VAL|hawk_facility20|5000|1313.19|1467.16|1625.19|95110.53|3.8116|0|
|TextVQA_VAL|hawk_entropy_facility20|5000|1313.98|1478.97|1606.88|95592.51|3.8028|0|
|TextVQA_VAL|eadp20|5000|1304.82|1452.86|1621.27|95103.03|4.5140|0|
|TextVQA_VAL|rres20|5000|357.10|506.58|685.08|4287.44|3.7806|0|
|ChartQA_TEST|full|2500|1430.28|1595.31|1784.47|2410.84|4.4224|0|
|ChartQA_TEST|hawk20|2500|1242.16|1405.14|1627.54|3672.05|4.4804|0|
|ChartQA_TEST|hawk_entropy20|2500|1245.79|1405.74|1590.66|2008.22|4.4420|0|
|ChartQA_TEST|hawk_facility20|2500|1333.22|1496.98|1661.86|3895.39|4.4824|1|
|ChartQA_TEST|hawk_entropy_facility20|2500|1338.92|1506.46|1733.25|3642.55|4.4676|0|
|ChartQA_TEST|eadp20|2500|1333.03|1491.74|1725.32|11890.75|4.5936|0|
|ChartQA_TEST|rres20|2500|399.89|504.31|631.31|1554.77|4.4380|0|
|RealWorldQA|full|765|1923.12|3111.89|4650.12|7731.12|9.1490|0|
|RealWorldQA|hawk20|765|1665.80|2731.64|4504.72|6791.74|9.0837|0|
|RealWorldQA|hawk_entropy20|765|1665.39|2741.36|4623.70|6564.64|9.2810|0|
|RealWorldQA|hawk_facility20|765|1817.92|2978.86|4437.20|8308.26|9.3412|0|
|RealWorldQA|hawk_entropy_facility20|765|1818.64|2981.15|4738.15|9529.05|9.4261|0|
|RealWorldQA|eadp20|765|1814.56|2997.43|4461.86|9265.76|9.3856|0|
|RealWorldQA|rres20|765|518.58|1067.58|2876.67|5662.26|8.6680|0|

## 资格、额外开销与边界

- 1008正式计时均sampled-clear，0竞争、0probe错误、0不合格。七臂顺序按题与repeat hash轮换。
- 自然QA保留ChartQA_TEST_250 / hawk_facility20的一条竞争记录：请求末发现ollama PID3621914，timing_eligible=False；质量不删题。
- 固定16下entropy辅助CUDA阶段约1ms；HAWK整体pruning约4.3–4.7ms，entropy整体约6.8–7.1ms。facility选择约85–148ms，整体pruning约93–157ms。阶段不与墙钟求和。
- 同一TextVQA_VAL_36283（三输出token）揭示高N尾部：Full N16170请求46.65s；HAWK K3234请求43.93s；facility请求95.11s（选择51.52s）；Rres K3185请求4.29s。
- 57855自然QA、1008计时、47门禁、7暖机的所有已登记attempt均qualified；早期UnicodeDecodeError在下一次attempt之前发生，其事件/失败版本保留。

- Fixed timing panel is 24 parent images (eight per domain), three repeats, one GPU; no population timing CI or throughput claim.
- HAWK native N remains unchanged before vision encoding; Rres changes encoded resolution and actual K is not strictly matched to HAWK K.
- CUDA-event vision/pruning stages and wall-clock first-token/request clocks have different boundaries; they are not additive and do not identify a standalone LLM/prefill duration.
- Post-first-token-to-return includes remaining decode and output handling, not pure LLM decode kernels.
- Resource qualification is based on captured samples, not proof of continuous or graphics isolation; natural QA preserves one competed record.
- Quantiles use linear interpolation, per-question weights, and retain natural generation length and rare high-N tails; parent-median statistics are also separate.
- A retained UnicodeDecodeError occurred outside a request attempt; all stored attempts being qualified does not mean the execution had no interruption.
