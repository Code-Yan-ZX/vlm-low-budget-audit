# R-res 与 HAWK 研究交接

截至北京时间 2026 年 11 月 24 日。当前证据支持优先研究 **怎样用更低成本读出缩图里已有的信号**。同像素放大有质量信号，当前实现仍支付接近高清推理的费用。有效的视觉编码深度和具有质量—成本优势的方法均待验证。本轮 GPU 已结束。

## 主要结论

| 实验 | 已完成的证据 | 对后续的约束 |
|---|---|---|
| 三域 HAWK 与 R-res 全量 | 单 A40、Qwen2.5-VL-7B。HAWK／原生 R-res 的 TextVQA 为 83.20／77.26%，ChartQA 为 77.16／83.16%，RealWorldQA 为 65.23／64.84%。HAWK 在 TextVQA 的固定 16 token 时延为 1,650 ms，R-res 为 830 ms。 | 两者均保留为强参考。ChartQA 的 R-res 优势主要来自人写题，正式比较要保护布局和颜色。HAWK 与 R-res 的历史预算只有名义比例匹配。 |
| 低预算固定升清 | TextVQA 全量 5,000 题上，固定 +6% 请求面积相对原生 R-res 为 +1.26pp［+0.49, +2.03］，固定长度均值时延 +1.35%。再到 +12% 仅多 +0.11pp［−0.45, +0.73］。 | 保留原生 R-res 与固定 +6% 两个实际缩放工作点，计入图像预处理、视觉编码和生成成本。 |
| 不剪枝的三输入对照 | 129 道按旧得分筛选的 TextVQA 正向题上，95 道在放大实际 +6% 小图后恢复满分，4 道部分恢复，30 道只在这套对照的原图臂恢复满分。反向 26 题中，放大使 17 题掉分。 | 同像素放大可以救回答案，也会破坏原有正确答案。原图独有恢复适合做字段编辑核查。 |
| HAWK 历史 315 题追加 | 原图 HAWK 满分而 +6% 缩图零分的 315 题，用相同高清编码网格和保留数看同像素放大图，242 题仍满分（76.83%），8 题部分分，65 题零分。此前不剪枝回放的 98 道满分题中有 89 道重合。 | 76.83% 是这个历史名册上 HAWK 回放的实测比例。其余题对这次输入替换敏感，是否依赖具体新增原图细节仍需字段反事实。 |
| HAWK 新图四臂 | 384 个未按模型对错筛选的 TextVQA TRAIN 新父图。HAWK 原图／放大为 86.72／85.73%，空间均匀原图／放大为 74.90／76.80%。HAWK 放大相对原生 +6% 为 +3.65pp［+0.34, +6.98］。HAWK 原图收益 +0.99pp［−1.41, +3.44］，像素来源×选择器交互 +2.89pp［−0.96, +6.88］。 | 选择器在同像素放大上仍有价值，高清相对均匀选择的额外收益尚未确定。新图的 29 道严格胜题中有 22 道在放大臂仍满分。 |
| 字段编辑与相近时延 | 16 个已暴露的实拍编辑家族中，HAWK 原图／放大各有 8 组原题、目标改值和干扰改值三联全对，其中 7 组重合、各有 1 组单边通过。独立 24 图上，HAWK 原图 1,833 ms，直接整图缩放 1,902 ms（+3.73%），均为固定 16 token 均值。两者得分 86.72／87.66%，HAWK 相对分差 −0.94pp［−3.67, +1.80］。 | 放大臂可以利用小图里真实可用的字段信号。相近时延的整图缩放保留为强对照。 |

[HAWK 三域报告](hawk_full_results_20261120.md) · [固定升清全量报告](../Qwen_vl/outputs/rres_night_uniform/run_20261120/analysis/report.md) · [三输入报告](../Qwen_vl/outputs/rres_resolution_abc/run_20261122/analysis_v2/report.md) · [HAWK 同像素报告](../Qwen_vl/outputs/hawk_same_pixel/run_20261123/analysis_v2/report.md)

## 已停止的实现

- **投影后立即压回稀网格。** 固定预算三探针在 384 个独立 TextVQA 父图上，融合投影、保笔画缩图、图块覆盖面积位置编码相对原生分别为 −54.24、+0.26、−8.44pp。融合把密网格平均放在首个视觉块之前，且改变了第一层表征幅度。该结果只覆盖这次投影和压缩位置。 [三探针报告](../Qwen_vl/outputs/rres_three_probes/run_20261123/analysis/report.md) · [投影幅度复核](../Qwen_vl/outputs/rres_three_probes/run_20261123/independent_audit/fused_patch_statistics.json)
- **筛选蒸馏当前配置。** 768 道新 TextVQA 父图上，相对原生 +1.11pp［−0.26, +2.49］，相对直接蒸馏 +0.25pp［−0.33, +0.85］。固定长度时延和 ChartQA 整体通过保护条件，TextVQA 低于预定 +2pp 方法目标。 [字段蒸馏报告](../Qwen_vl/outputs/rres_field_distill/run_20261122/analysis/report.md)
- **保守裁白。** TextVQA 全量只覆盖 65/5,000 题，保采样策略相对固定 +6% 约 +0.006pp，代表计时多 13.10ms。已有结果未达到扩大该策略的条件。 [裁白与降清报告](../Qwen_vl/outputs/rres_blank_trim/run_20261122/analysis/report.md)

## 待验证的计算位置

只用同一张低清 RGB，比较原生稀网格＋短 LLM 输入、密网格＋长 LLM 输入，以及两种交叉接口。主比较固定短 LLM 接口的实际 K、位置和缓存布局，检验密视觉编码后再聚合能否保住可重复的正确答案。稀视觉特征扩到长接口时，注意力的重复与位置同时变化，可作为机制对照。只有短接口保住收益后，才有依据比较几个密网格保留深度。固定 +6%、相近实测延迟的整图缩放和 ChartQA 人写颜色题继续作为比较基准。当前没有训练或后续 GPU 队列。

## 证据与复现范围

- HAWK 同像素主任务有 2,811 条新自然问答、480 条固定 16 token 计时（192 校准、288 正式）、24 项 GPU 门禁、6 次暖机。GPU worker 退出 0。首版 CPU 聚合在提示词列表比较处报错，另版修正后独立核对了全部 2,811 条评分、3,321 条实际输入 RGB 和计时。 [冻结协议](hawk_same_pixel_prereg_20261123.md) · [修正记录](../Qwen_vl/outputs/hawk_same_pixel/run_20261123/analysis_v2_source/status.json) · [独立审计](../Qwen_vl/outputs/hawk_same_pixel/run_20261123/independent_audit/completion.json)
- 所选报告、逐题评分、审计和交叉核对摘要随 Git 保存。交叉核对摘要包含 315 题名册、四档分辨率往返计数和号码题实例。统计区间来自对应面板的父图配对重采样，公开训练集排重覆盖可解析的既有项目资料与保留的 240 个确认身份。 [HAWK 逐题评分](../Qwen_vl/outputs/hawk_same_pixel/run_20261123/analysis_v2/scores.jsonl) · [三输入逐题评分](../Qwen_vl/outputs/rres_resolution_abc/run_20261122/analysis_v2/scores.jsonl) · [三探针逐题评分](../Qwen_vl/outputs/rres_three_probes/run_20261123/analysis/scores.jsonl) · [5,000 题交叉核对](../Qwen_vl/outputs/rres_resolution_diagnostic/cpu_20261123_crosscheck/summary.json)
- 完整请求 SQLite、运行时、模型和图像留在实验主机。HAWK 同像素原始 ledger 位于 `Qwen_vl/outputs/hawk_same_pixel/run_20261123/requests.sqlite`，SHA256 为 `498e2c116b21c9c4b35f63cd28dac01082b7571136ad402aa0d1c5626eefca08`。冻结推理入口在该 run 的 `snapshot/Qwen_vl/scripts/hawk_same_pixel/worker.py`，修订后的 CPU 来源在 `analysis_v2_source/`。完整复跑还依赖本地主机的 HAWK 环境、历史输入和冻结快照。
