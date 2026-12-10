# R-res：低视觉预算 VLM 的端到端审计

> 本文档为中文版；英文版本见 [README.md](README.md)。机器可读的核心结果表见 [`results/canonical_tables/`](results/canonical_tables/README.md)。

研究**低视觉预算下整图到底该怎么喂**。在同一个底座上，把「原生整图降分辨率（R-res）」「按题面选择整图升清」「局部补清 / ROI」「跨问视觉缓存」四类做法放到**真实端到端壁钟**和**真实问答准确率**上对打。

底座 Qwen2.5-VL-7B（部分对照 Qwen3-VL），单张 A40。主覆盖 TextVQA VAL 5,000 题、ChartQA TEST 2,500 题、RealWorldQA 765 题的同底座全量对照，另有 TextOCR、ST-VQA、VizWiz、HierText、DocVQA 类文档与 4K GUI（ScreenSpot-Pro）的定向诊断。

**入口**：[当前研究状态 `docs/RESEARCH_CURRENT.md`](docs/RESEARCH_CURRENT.md) · [证据索引 `docs/EVIDENCE_ARCHIVE.md`](docs/EVIDENCE_ARCHIVE.md) · [实验历史 `docs/RRES_EXPERIMENT_HISTORY.md`](docs/RRES_EXPERIMENT_HISTORY.md)

---

## 三条主结论

### 1 · 成本盲区：先高清编码再剪枝，买不到成本，也买不到精度

社区常用「先渲染高清、再事后剪枝」的路线，账面 token 数很好看。同底座全量实测下，HAWK 的 TextVQA 比原生 R-res **高 5.94 pp**，但 ChartQA **低 6.00 pp**，RealWorldQA 净差 3 题；固定 16 token 的端到端时延约为原生 R-res 的 **1.99 / 1.99 / 2.24 倍**——在真实壁钟上就是慢约 2 倍。

也就是说，只看「保留了多少 token」会得出完全相反的成本结论。

> [HAWK 全量结果](docs/hawk_full_results_20261120.md) · [预注册](docs/hawk_full_prereg_20261118.md) · [三域全量总结](Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/final_summary.md)

**跨底座锚点补测(Qwen3-VL-8B,2026-12-10)。** 同一冻结清单(8,265 题)、同一触发正则、同一官方计分与计时协议在第二底座上补跑([预注册](docs/qwen3_three_domain_anchor_prereg_20261209.md) · [修正案](docs/qwen3_three_domain_anchor_amendment_20261209.md) · [结果表](results/canonical_tables/qwen3_three_domain_anchor.csv))。题面触发再次胜过原生 R-res:TextVQA **71.648% 对 70.570**(+1.08 pp [+0.35, +1.80],n=5,000),ChartQA **62.480% 对 61.160**(+1.32 pp [+0.71, +1.97],n=2,500);RealWorldQA 基本持平(+0.26 pp [0.00, +0.65],净 2 得,n=765)。两点限定:(1) 该底座对整图面积更敏感——ChartQA 上统一 +18% 达 **70.360%**(+9.20 pp [+7.46, +10.96]),题面触发只拿到 62.480%,故本底座上"按需升清"并不压倒"全量升清"(TextVQA −0.63 pp [−1.20, −0.05],ChartQA −7.88 pp [−9.50, −6.27]);(2) 剪枝臂(EADP-facility,原生分辨率编码后保留 ⌈0.2N⌉;HAWK 无已验证 Qwen3 移植,按预注册以该臂替代)复现了 encode-then-prune 的特征:TextVQA +1.74 pp [+0.45, +3.01]、ChartQA −5.80 pp [−8.01, −3.55]、RealWorldQA −1.83 pp [−4.70, +1.18],固定 16 壁钟 **+13.5%**(861.6 对 759.3 ms),首 token **1.9 倍**(227.6 对 122.4 ms)。两底座绝对分不可直接比较(70.57 vs 77.26 等),只比较各自内部对照。

### 2 · 感知盲区：低清错误里有一大块是**读出**问题，不是缺源像素

关键做法是换对照物：不用「高清 vs 低清」，而用**同一批低清像素做插值/放大**来对照。这样能把「信息不在图里」和「信息在图里但模型在小尺度上读不出来」分开。

- 整图 +18% 请求面积历史严格胜出的 210 题中，**184 题至少能用一种同低清像素插值复现满分**。
- 在 48 个独立项目父图的单数字编辑对上，放大尺度的目标替换在同一放大序列完成 **26/48** 严格双向改答（**+33.33 pp**，95% 区间 +20.83 至 +45.83）。

这把「低清就是没信息」的默认解释打掉了一部分：存在一个**尺度读出瓶颈**。
（同一批实验也记录了边界：错位控制的实际扰动较弱，定位与剂量尚未完全分开。）

> [同像素探针](docs/pixel_readout_probe_results_20261116.md) · [+18% 同像素对照预注册](docs/rres_uniform18_same_pixel_prereg_20261124.md) · [逐请求报告](Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124/analysis/report.md)

### 3 · 局部补清的双重断层：空间是真的，自动化拿不到

已知位置时收益真实且不小。160 张**独立** TextVQA 原题、四臂对照、两条裁图臂逐题总 token 均不超过原生预算：

| 臂（同底座、同预算口径） | 官方共识分 |
| --- | --- |
| 原生整图 | 74.00% |
| 按题面选择整图升清 | 78.19% |
| 整图 + 同框**低清**裁图 | 85.19% |
| 整图 + 同框**原图**裁图 | 92.94% |

原图裁框相对低清裁框 **+7.75 pp**（95% 配对区间 +3.12 至 +12.75，15 提分 / 2 损分），相对题面升清 **+14.75 pp**（+8.56 至 +21.06）；原生字高 <12 px 组相对 ≥24 px 组的源像素效应差 **+14.65 pp**（+0.87 至 +28.89）。

但自动落地卡死在两处：

1. **低清定位悖论**——要定位「哪里需要补清」，恰恰需要低清丢掉的那些细节。同样这 160 题里，15 道历史提分题的自动定位**完整候选池覆盖目标词 0/15**；对目标框内热图按原阈值检查，14/15 **没有越阈像素**；把检测预览提到 640 也只有 3/15 池内可用（排名 1、4、32，第一名因歧义拒选），最终选中仍是 **0/15**。
2. **竞争字段串读**——即便字段被补清变得**可读**，答案仍会落到相邻竞争字段上。**可读 ≠ 绑对。**

> [独立四臂确认](results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · [确认设计](docs/rres_roi_operational_confirm_design_20261202.md) · [自动定位诊断协议](docs/rres_textvqa_auto_locator_diagnostic_20261203.md) · [自动 ROI 预注册](docs/rres_auto_roi_prereg_20261126.md) · [字段串读](docs/rres_field_readout_prereg_20261120.md) · [绑定判定](docs/rres_roi_native_field_binding_decision_20261203.md)

**3b · 4K 分辨率相变(ScreenSpot-Pro,2026-12-10)。** 600 题冻结名册(Windows 357 / macOS 231 / Linux 12),预算 256→4,096 视觉 token([预注册](docs/screenspot_resolution_phase_prereg_20261209.md) · [修正案 2/3](docs/screenspot_resolution_phase_amendment_20261210.md) · [结果表](results/canonical_tables/screenspot_resolution_phase.csv))。整图定位是慢相变:**9.0%**(256)→ 19.7%(512)→ 34.8%(1024)→ **47.5%**(2048)→ 50.3%(4096),最后一次翻倍只买到 +2.8 pp、多花 1,104 ms。而 256 token 全局 + 已知框源图裁块在**请求 512 token 时已达 95.2%**(748 ms),同预算下比整图臂高 **75.5 pp** 且快 6 ms;其精度优势(+60.8 / +47.7 / +45.3 pp @1024/2048/4096)在扫描范围内从未反转——**不存在精度交叉**,交叉只发生在成本侧(K≈1024 附近时延持平)。注意 roi 臂是**已知位置 oracle 上限**:裁块=金标框对称扩边 15%,恒点裁块中心按构造即 100% 命中,该指标衡量"已定位区域内的重新瞄准",不是无偏定位准确率。

---

## 负结果同样进表

审计的价值在这里。以下都是我们自己撞上的墙：

- **VizWiz 迁移失败**：同框原图减低清 **−3.12 pp**（95% 区间 −7.81 至 0.00，0 提分 / 2 损分），明确未达自设的 +5 pp 门槛。**源像素效应不跨数据集普适。**
  > 结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/vizwiz_transfer_20261202_v2/analysis/report.md`） · [迁移设计](docs/rres_roi_vizwiz_transfer_design_20261202.md)
- **官方 TextVQA VAL 全量**上，自动定位比原生 **低 0.450 pp**（−0.94 至 +0.03）；另一个一次视觉编码选择器在 768 张留出图上全部保留完整缩略图，较题面升清低 0.79 pp（−2.71 至 +1.09）。
- **跨问视觉缓存**收益量级太小：六问定长的真实计时显示会话总均值仅由 4,689 ms 降到 4,539 ms（比值 0.968），外推到受控顺序的净收益只有 **0.26%（约 2 ms/问）**，而六问自然问答的 EM 为 9.03% / 8.33%（**−0.69 pp**）。已暂缓作为方法主张。
- 多条候选线在各自门槛前停下：前端局部采样、浅层密编码、后段重定位、匹配效应蒸馏、CRAFT 替换 PP-OCR、分块提示输出、多帧字形融合、WebSRC 与 ExtractBench 的路由筛查。未过预登记门槛即停，不事后找补。
- **当前没有经过独立质量确认 + 在线端到端确认的部署方法。**

## 口径约定

| 项 | 约定 |
| --- | --- |
| 成本 | 端到端真实壁钟（含图像处理、视觉编码、首 token、生成）。不接受用 token 数代替成本。 |
| 结论分层 | 正式比较 / oracle 已知框上限 / 已接触图事后择优 / 接口失败 / 未执行计划，逐条标注。 |
| 数字 | 一律带样本量与 95% 配对区间；事后择优只作为上限陈述。 |
| 预算 | 裁图臂的逐题总视觉 token 不超过原生；实际 token 数按处理器网格记录，不按名义分辨率。 |
| 流程 | 每个实验先预注册，协议变更写修正案，不改原文。 |

---

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `docs/` | 预注册、结果、证据索引、研究入口 |
| `Qwen_vl/` | 主实验模块（Qwen2.5-VL / Qwen3-VL + VLMEvalKit），`scripts/rres_*` 为各实验脚本，`outputs/` 为结构化结果 |
| `LLaVA/` | LLaVA-1.5 / 1.6 图像 VQA 评测与效率分析 |
| `LLaVA_Video/` | LLaVA-Video-7B-Qwen2 视频理解评测 |
| `assets/` · `reports/` | 图示与汇总报告 |

`Qwen_vl/` 内已覆盖的方法对照：无剪枝基线、HAWK、Foveated、AttWarp、Glance-ETD、Q-Zoom、SFPruner、CDPruner、DivPrune、HiPrune，以及本仓库继承的 EADP 实现。运行方式见 [`Qwen_vl/README.md`](Qwen_vl/README.md)。

## 继承的 EADP 实现

![](assets/pipeline.png)

本仓库同时保留 **Combating Textual Noise and Redundancy: Entropy-Aware Dense Visual Token Pruning**（EADP）的官方实现：用熵感知的密集指令打分过滤噪声文本 token，再以 facility-location 型子模目标做结构化 token 选择。它是本文的**被审计对象之一**，不是本文主张的方法。详见 [`idea.detail.en.md`](idea.detail.en.md)。

## 数据可用性

仓库发布的是**报告、状态、审计 JSON/JSONL 与冻结清单**；逐请求 SQLite 账本、运行日志、源图、权重与特征缓存按证据取舍原则未入库，链接在文档中已标注为「仅本地」。需要某份原始账本请开 issue 说明用途。

归档原则见 [`Qwen_vl/outputs/research_archive/20261115/README.md`](Qwen_vl/outputs/research_archive/20261115/README.md)：`index.json` 记录每个纳入路径的大小与 SHA256，以及所有被排除的路径、类型与大小。本仓库不发布任何基准图像或标注，数据集请经各官方入口获取。

## 许可

本仓库自研部分按 **MIT** 发布（见 [`LICENSE`](LICENSE)）。继承的第三方组件——`LLaVA/`（上游 LLaVA-VL/LLaVA，Apache-2.0）、`Qwen_vl/VLMEvalKit/`（Apache-2.0）、两个子模块，以及若干上游文档快照——各自沿用上游许可，**不受 MIT 覆盖**，逐项清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 相关仓库

本仓库是**路线 A（反共识实证 / 审计）**，主张限定在 **1K 单图**尺度。
路线 B（方法论文，换到 4K/8K、4K GUI 与多页密集文档，并把这里的第 2、3 条发现变成方法动机）在 [`label-connected-zoom`](https://github.com/Code-Yan-ZX/label-connected-zoom)。两篇的尺度边界不同，结论不可互相外推。
