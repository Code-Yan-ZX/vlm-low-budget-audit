# R-res 当前研究状态与接手入口

更新于 2026-12-02。R-res 研究线继续探索如何在低视觉预算下保住关键图像证据，并在真实问答和完整请求成本上超过简单整图缩放。现有实验建立了强对照、局部机制证据和一组停止结论。当前没有通过预注册质效门槛的部署方法，也没有从历史记录继承的运行队列。

## 强对照与适用范围

Qwen2.5-VL-7B 共用对照覆盖 TextVQA VAL 5,000 题、ChartQA TEST 2,500 题和 RealWorldQA 765 题。TextVQA 的原生 R-res／按题面选择整图升清／所有题整图升清共识分为 **77.260%／79.016%／79.088%**，固定 16 token 端到端均值为 **841.2／859.6／871.0 ms**。题面规则只在触发时把请求面积提高 18%，实际视觉 token 数按处理器网格记录。题面升清相对原生 +1.756 pp（父图配对 95% 区间 +1.08 至 +2.43），与统一升清得分接近且同面板快 11.42 ms。ChartQA 与 RealWorldQA 的增益较小，ChartQA 原生已达 83.16%，完整缩略图及人写颜色题应继续纳入比较。原生和 TextVQA 统一升清的质量来自已冻结答复，正式定长时延当轮实测。 [三域全量总结](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/final_summary.md) · [分域报告](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/report.md) · [整轮验收](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/full_goal_audit.json)

保留 HAWK 高清后剪枝作不同成本点的参考。历史统一全量对照中，HAWK 的 TextVQA 比原生 R-res 高 5.94 pp，ChartQA 低 6.00 pp，RealWorldQA 净差 3 题；固定 16 token 的 HAWK／R-res 时延约为 1.99／1.99／2.24 倍。比较新候选时记录实际视觉编码、选择器、预处理、首 token 和定长端到端成本，使用同题、同父图可比的预算及解码设置。 [HAWK 七臂报告](hawk_full_results_20261120.md) · [R-res 与 HAWK 交接](rres_hawk_research_summary_20261124.md)

## 保留的机制证据和停止结论

- **已知位置的局部保清有收益，自动选择尚未转化为全量优势。** 256 张独立可定位 TextOCR 父图上，原生／自动／已知框字面正确数为 234／232／245，相同原生视觉预算。官方 TextVQA VAL 上自动定位比原生低 0.450 pp（−0.94 至 +0.03）。另一个一次视觉编码选择器在 768 张留出图上全部保留完整缩略图，较题面升清低 0.79 pp（−2.71 至 +1.09）。其 256 张诊断图上用标准答案回看固定六动作择优可多得 7.62 pp，衡量的是这个候选集的事后上限。几个利用位置几何、题图特征或历史答题差的 CPU 预筛也没有超过强题面规则。 [自动定位](../Qwen_vl/outputs/rres_auto_roi/run_20261126/analysis/report.md) · [一次编码选择器](../Qwen_vl/outputs/rres_keep_where/run_20261127/analysis/report.md) · [联合得失路由](../Qwen_vl/outputs/rres_local_reachability/joint_state_cpu_20261127/report.md)
- **尺度和表示会改变同一低清 RGB 的读取结果。** 整图 +18% 历史严格胜出的 210 题中，184 题至少能用一种同低清像素插值复现满分，这是按历史得分分层的诊断。48 个独立项目父图的单数字编辑对中，放大尺度目标替换与匹配 RMS 的低清差值，在同一放大序列分别完成 26/48 和 10/48 个严格双向改答（+33.33 pp，95% 区间 +20.83 至 +45.83），低清原生尺度的匹配目标也有 26/48。使用另一版本的已知供体特征，说明局部表示可以传递字符身份，该实验中的简单跨尺度复制与调幅未复现这个作用。错位控制的实际扰动较弱，定位和剂量的影响尚未分开。 [同像素插值](../Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124/analysis/report.md) · [字符替换](../Qwen_vl/outputs/rres_edit_transplant/run_20261127/analysis/report.md) · [字符替换逐请求账本](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_edit_transplant/run_20261127/requests.sqlite)
- **近期候选停在各自证据边界。** 前端局部采样、浅层密编码、后段重定位和匹配蒸馏已有固定对照。AttWarp 本地蒸馏相对两遍编码教师减少时延，质量仍低于原生；Glance 本地监督优于余弦评分器，三域仍低于原生；Foveated 学习格相对同预算固定格的三域区间均跨零，近预算整图缩放在其同一引擎内更准且更快。这些结果适用于各轮冻结的实现、预算、几何、解码与数据。 [广度实验结果](rres_breadth_results_20261124.md) · [三域证据选择](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/final_summary.md) · [匹配效应蒸馏](../Qwen_vl/outputs/rres_effect_distill/run_20261127/analysis/report.md)

## 最新两项终态

1. **横向采样独立确认于 11 月 27 日完成。** 在 2,048 张此前项目未接触的 TextVQA TRAIN 父图上，横向采样／题面升清为 82.124%／81.587%，配对差 +0.537 pp（95% 区间 −0.210 至 +1.294），47 提分／39 掉分。固定 16 token 端到端时延比为 1.0035（0.9979 至 1.0092），达到时延门槛，质量区间未过门槛。全部 4,374 次请求独立核对单次视觉编码。 [报告](../Qwen_vl/outputs/rres_axis_confirm/run_20261127/analysis/report.md) · [独立复核](../Qwen_vl/outputs/rres_axis_confirm/run_20261127/analysis/independent_audit.json) · [终态](../Qwen_vl/outputs/rres_axis_confirm/run_20261127/status.json)
2. **窗口重排在 12 月 1 日首个真实 BF16 身份门禁停止。** 原窗口倒序后恢复的视觉 embedding 最大绝对差为 5.49609375，首步 logits 差为 0.125，固定生成 token 不同，移除 hook 后原生重放逐位一致。账本保留 4 次门禁和 1 次解除 hook 重放，正式问答及计时均为 0，窗口机制质量待定。独立四请求诊断已写方案，限定在同一张已接触图，真实模型结果尚未落盘。若未来继续这项工作，已登记的问题是定位恒等索引、窗口倒序和后续块中的首次偏差。 [失败终态](../Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/status.json) · [门禁](../Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/gpu_gates.json) · [单图诊断方案](rres_window_identity_diag_20261201.md)

## 接手和取证

接手先查本仓库分支、Git 状态和最新结果。用预注册、终态、独立复算和逐题账本确定每轮执行范围。历史启动记录按后续终态解释，历史开发图和事后择优结果按已接触证据使用。下一笔计算以当前研究问题、可比对照和最新用户授权为准。

- 旧交接保留分拆时字节，分拆前整份研究导航附历次实验和原始路径。 [历史交接](project_handoff.md) · [分拆前导航](research_snapshot_20261202.md)
- 证据索引记录本仓库版本化的报告和审计，以及原 EADP 目录中的逐请求账本、冻结快照和大体积数据。 [证据索引](EVIDENCE_ARCHIVE.md)
