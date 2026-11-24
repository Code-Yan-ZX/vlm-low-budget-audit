# R-res 广度优先实验结果

2026 年 11 月 24 日。共同 Qwen2.5-VL-7B 研究由首轮和追加组成，均使用同一 A40 和原生图像、mRoPE、KV 及评测接口。结果来自预先选定但已有项目曝光的探索面板。质量按题目和父图配对，固定 16 输出的时延来自 8 个代表父图各两次。正式时延用于同轮比较。 [首轮协议](rres_breadth_prereg_20261124.md) · [追加协议](rres_breadth_addendum_prereg_20261124.md)

## 连接器与语言模型

首轮 16 臂完成 1,792 条问答、256 条正式计时、38 条真实门禁及 16 次暖机。0 空答、1 自然截断，正式计时无观测到的计算竞争。CPU 报告另版按父图组重采样字段编辑问题，保留原版。独立审计复算全部分数及 159 项冻结依赖一致。 [逐臂报告](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/analysis_v2/report.md) · [独立复核与交叉接口](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/analysis_v2/independent_audit.json)

| 同一低清 RGB | TextVQA 48 题 | Chart 颜色 24 题 | 固定 16 中位 |
| --- | ---: | ---: | ---: |
| 原生 R-res | 72.50% | 83.33% | 824.3 ms |
| 原生视觉、复制到长序列 | 77.08% | 83.33% | 1,201.5 ms |
| 密视觉、原生长度，merger 后平均 | 61.46% | 66.67% | 1,260.3 ms |
| 密视觉、原生长度，merger 前聚合 | 68.75% | 54.17% | 1,264.5 ms |
| 密视觉、长序列 | 85.21% | 79.17% | 1,542.3 ms |

- 密编码在长序列下相对原生 +12.71pp［+3.54,+23.12］。以 merger 后平均为短接口时，Text 的密度×接口交互 +19.17pp［+5.42,+33.13］。匹配长接口直接比较密编码与低清特征复制为 +8.12pp［−0.62,+18.33］。复制、位置网格和聚合同样影响接口，结果限于试过的两个压回算子。 [交叉对照](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/analysis_v2/independent_audit.json)
- 屏蔽最后七层的文本到视觉注意力边，Text −62.29pp、Chart 颜色 −62.50pp。屏蔽中段对 Chart 颜色 −33.33pp。此项在原生语言层内保留序列和缓存，检验读图依赖。 [首轮报告](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/analysis_v2/report.md)
- 原生 merger 前固定放大组内细节 Text +0.83pp、Chart 颜色少 1 个正确答案，端到端中位 825.0ms。增强定向头的文本到视觉权重 Text 相对原生 +0.42pp、Chart 颜色少 1 题，端到端中位 887.4ms。现有固定预算候选均低于晋级目标。 [首轮报告](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/analysis_v2/report.md)

## 发表头迁移与同预算剪枝

追加轮 11 臂完成 660 条问答、176 条正式计时、26 门禁和 11 暖机，独立复算全量通过。首轮 SFPruner CUDA 索引失败的源码和日志保留，追加使用单独快照。 [追加报告](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124_addendum/analysis/report.md) · [独立复核](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124_addendum/analysis/independent_audit.json)

- 作者 RefCOCO Top-20 VRH 相对同层不交叉的随机头，在原生高清下 Text −22.92pp［−38.33,−8.75］，在 R-res 下 −13.75pp［−32.08,+2.92］。两种分辨率的交互 +9.17pp［−6.67,+25.83］，低清专属头及精确层号仍待验证。 [独立交叉分析](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124_addendum/analysis/independent_audit.json)
- SFPruner 论文推导版与 HAWK 用相同高清输入和实际 K。Text 24 题 72.08% 对 76.25%，Chart 颜色 12 题 66.67% 对 50.00%，固定 16 中位 1,779.3 对 1,770.7ms。对 Chart 的额外两个正确答案是小面板信号。作者公开仓库尚无推理代码，视觉显著性等实现细节已明列。 [追加报告](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124_addendum/analysis/report.md) · [参考资格](../Qwen_vl/outputs/rres_breadth_20261124/reference_sources/qualification.json)

## DiVT 发布权重

DiVT 0.65 与原生 LLaVA-1.5-7B 使用相同的 24 张图、问题提示、CLIP 输出路径和 A40。CPU 独立检查了提示 token 与 CLIP processor 张量身份。两臂共 48 正式问答、36 固定 16 计时、2 暖机，零空答、截断及观测到的 GPU 计算竞争。DiVT／原生的平均视觉 token 为 73.38／576，固定 16 中位 701.39／766.08ms，首 token 183.09／214.74ms。8 题一域的 Text 均 32.50%，Chart 37.50／25.00%，Real 37.50／50.00%。Text 有一提一降，Chart、Real 各由一题决定净差。同底座结果给出连接器能够压短接口的实测参考。官方 TextVQA 脚本另有 OCR 辅助，本面板使用问题原文。两臂首版都在暖机时提前结束，独立 v2 在固定长度调用中保持真实 EOS ID 并让 min-new-token 抑制生效后完成。 [实测汇总](../Qwen_vl/outputs/rres_breadth_20261124/divt_reference_20261124_v2/summary.json) · [完成状态](../Qwen_vl/outputs/rres_breadth_20261124/divt_reference_20261124_v2/sequence_status.json)

## AdaptVision 发布权重

采用发布的 AdaptVision-7B 权重、作者提示和裁剪循环。独立冻结验证四个权重分片的官方 SHA-256。首版在 vLLM 0.10.2 与 Transformers 5.9 的 tokenizer 接口退出。第二版隔离到 Transformers 4.57.6 后通过 tokenizer 和权重加载，随后 FlashInfer 采样 JIT 因 nvcc 路径失败。第三版保留作者温度 0 和生成上限，只启用 vLLM 原生采样实现，在 20:22:35 正常结束。原两次运行均保留且 0 QA。 [v3 冻结](../Qwen_vl/outputs/rres_breadth_20261124/adaptvision_20261124_v3/freeze.json) · [完成状态](../Qwen_vl/outputs/rres_breadth_20261124/adaptvision_20261124_v3/status.json)

26 个共同问题各完成 3 臂，共 78 QA 及 1 暖机。独立核对 79 条落盘记录、全部原生分数、各轮的输出和视觉 token 数及三个时延中位。6 次工具请求均实际加入裁图并生成第二轮。vLLM 作者流程／同权重低清无工具／同权重高清无工具的自然单请求中位分别为 2,380／2,281／2,686ms，平均输出 85.0／77.1／85.4 token。Qwen 原生 R-res 同题只生成约 5.1 token，跨后端时延包含提示、权重、生成长度和裁剪差异。 [配对报告](../Qwen_vl/outputs/rres_breadth_20261124/adaptvision_20261124_v3/analysis/report.md) · [独立复核](../Qwen_vl/outputs/rres_breadth_20261124/adaptvision_20261124_v3/analysis/independent_audit.json)

Text 的作者流程／低清无工具／高清无工具严格分分别为 16.67／46.67／33.33%。图表正确数字包在完整句子中也会被原生匹配判零。保留严格结果后，用无需答案的事后规则仅提取唯一 boxed 值或是／否前缀，从相同输出得到 Text 49.17／63.33／50.00%，Chart 颜色 50.00／50.00／66.67%。举例，答案 “The largest value of the red bar is \boxed{25}.” 的原生分为零，提取后正确。小样本的评价对输出格式敏感，适合保留真实裁剪成本和触发证据。 [格式敏感性](../Qwen_vl/outputs/rres_breadth_20261124/adaptvision_20261124_v3/analysis/format_sensitivity.json)

## 本轮收束

四组完成试验共 2,578 条自然问答、468 条固定长度正式计时。保留原生 R-res、+18% 整图缩放及 HAWK 为共同工作点。原生短接口的轻量候选未达到精度和图表保护门槛。最清楚的信号是同一低清像素在密编码长接口下可恢复文字，且原生 R-res 的后段视觉访问对文字与图表都重要。后续如果研究 R-res 专用语言层，可优先定位中后层中哪些头分别负责定址和读值，以独立字段反事实和 ChartQA 颜色保护验证。当前的注意力遮挡实验对应 VISOR 的层级机制问题。VISOR 原作者架构和权重的公开可复现资格尚未建立。 [参考资格](../Qwen_vl/outputs/rres_breadth_20261124/reference_sources/qualification.json)

## 归档与验证

提交保留两轮冻结执行源码、真实门禁、逐题分数、独立复核，以及两个发布权重参考的原始输出和代表性失败。两份请求账本使用 Zstandard 无损压缩。源 SQLite 的 WAL 为空，解压后与实验主机上的原始账本逐字节一致。可以将归档解压到独立路径，按下表核对哈希。完整复跑还依赖本机的图片、独立评测标签、公开 checkpoint 和固定运行环境。

| 账本 | 解压后 SHA-256 |
| --- | --- |
| [首轮 SQLite 归档](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124/requests.sqlite.zst) | `59f2f682d8717cf8141fe706ebfc497d3f38ad614618ace560cc79efbe26fa24` |
| [追加轮 SQLite 归档](../Qwen_vl/outputs/rres_breadth_20261124/run_20261124_addendum/requests.sqlite.zst) | `876da899bf556ec3b8502f1cb82a6fbbf583154e65632304536dc10e8f9f3a64` |
