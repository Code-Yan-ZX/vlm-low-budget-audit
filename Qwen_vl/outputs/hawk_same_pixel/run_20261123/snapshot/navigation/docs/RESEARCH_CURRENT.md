# 当前研究状态与接手入口

更新：2026-11-23。此文件是可更新的接手入口，不是实验协议或新结果。每次接手先核对Git、最新产物和用户消息；科学事实以所链接的原始记录与独立审查为准。

## 现在的状态

- **11月23日 TextVQA 5,000 题 CPU 交叉核对。** 历史原图 HAWK 满分、固定 +6% 请求面积原生缩图零分的有 315 题（300 个父图），严格反向有 154 题。315 题中已有 132 题让不剪枝的同底座在放大的实际 +6% 小图上回放，98 题满分、4 题部分分、30 题零分，另 183 题未回放。98 题占全部严格胜题的 31.1%，其中 95 题来自按历史得分选出的面板。这个下限描述该回放路径已实现的满分覆盖。全量四档按请求面积排列，235 题在任意三档有序子序列上出现 0→1→0 或 1→0→1，其中 185 题发生在连续三档。号码题 `TextVQA_VAL_36674` 的十票均为 250，四档实际视觉 token 为 216／247／260／294，回答为 250／260／260／250。[汇总与逐题名册](../Qwen_vl/outputs/rres_resolution_diagnostic/cpu_20261123_crosscheck/summary.json)
- **当前待决问题是 HAWK 在同像素放大下保留多少收益。** 历史 315 题需要 HAWK 自身在同一高清网格、相同保留数下看放大的实际 +6% 小图，才能量化这份名册上对像素来源的依赖。新父图上的原图／低清放大 × HAWK／同剪枝点等量空间均匀保留，检验这种依赖是否大于均匀选择。目标与干扰字段编辑可核对答案是否随目标证据改变。若仍有同像素收益，再以同一小图交叉视觉编码密度与 LLM 输入长度；11月23日投影后、视觉块前平均的负结果只覆盖该压缩位置和算子。当前为 CPU 复核和实验设计讨论，尚无 HAWK 同像素生成记录或新 GPU 队列。[既有三输入协议](rres_resolution_abc_prereg_20261122.md) · [固定预算实验报告](../Qwen_vl/outputs/rres_three_probes/run_20261123/analysis/report.md)

- **11月23日三个固定预算 R-res 实验于北京时间 15:15:28 完成。** 从单 A40、冻结 Qwen2.5-VL-7B 推理获取 6,152 条自然 QA、492 条固定 16 计时、24 次实际 GPU 门禁及 11 暖机，退出 0。三种候选均与原生输入网格和视觉 token 匹配，各完成一次视觉编码。两图融合 FP32 显式参考最大误差 2.10e-5，位置身份的首 logits／cache／生成逐位一致。独立只读校对全部评分、计时均值和 915 项冻结依赖相符，空答、截断和观测到的计算竞争均为 0，A40 已释放。[冻结协议](rres_three_probes_prereg_20261123.md) · [完整报告](../Qwen_vl/outputs/rres_three_probes/run_20261123/analysis/report.md) · [独立复核](../Qwen_vl/outputs/rres_three_probes/run_20261123/independent_audit/completion.json)
- **三种实现均未通过晋级。** 384 道新 TextVQA 父图中，融合投影／笔画保真／覆盖面积相对原生分别 −54.24／+0.26／−8.44pp，提分／掉分 5／229、9／6、16／53。192 道 ChartQA 随机题差 −63.54／−1.04／−9.90pp，232 道人写颜色题差 −50.00／−1.29／−9.48pp。Text 固定 16 均值时延相对原生为 −0.21%／+2.55%／−0.20%。普通锐化对照 +1.46pp，区间跨零。面积法相对同中心、等范数衰减 +2.92pp［+0.36,+5.52］，仍低于原生。融合卷积在已暴露同像素恢复面板得 8.33%，显式高格 66.25%；反向组融合 17.92%、原生 100%。24 图 CPU 事后统计显示融合后的第一层空间 RMS 中位约为原生 58%，支持核变换明显改变表征幅度。因果归因仍限于现有对照，三种实现均不续跑。[逐题评分](../Qwen_vl/outputs/rres_three_probes/run_20261123/analysis/scores.jsonl) · [第一层统计](../Qwen_vl/outputs/rres_three_probes/run_20261123/independent_audit/fused_patch_statistics.json)

- **11月22日原生 R-res 字段验证与投影层蒸馏首轮于北京时间 21:58:45 正常完成。** 同一 A40、Qwen2.5-VL-7B、192 张训练图、48 张验证图及同一原生 `visual.merger`，普通微调／直接蒸馏／筛选蒸馏均完成 384 更新。32 个独立真实照片编辑家族原生／同像素放大三联全对 14／21，新增通过 7、掉出 0，新增通过中 2 个原生原题答错。80 个训练编辑家族为 37／51，新增 15、掉出 1。两蒸馏臂各使用 51 道原题教师分布（重叠 35 道），各 102 次附加监督。与冻结输入及两组真实 7B 接口核对一致。[协议](rres_field_distill_prereg_20261122.md) · [字段判定](../Qwen_vl/outputs/rres_field_distill/run_20261122/gate_summary.json) · [训练汇总](../Qwen_vl/outputs/rres_field_distill/run_20261122/training/summary.json)
- **筛选蒸馏保住实测时延和 ChartQA 整体，TextVQA 仍低于 +2pp 目标。** 768 个新 TextVQA 父图四组依次为 80.25／81.04／81.11／81.35%。筛选相对原生 +1.11pp［−0.26,+2.49］，31 提分／18 掉分，相对直接蒸馏 +0.25pp［−0.33,+0.85］，6 提分／4 掉分。ChartQA 整体 384 题 +0.52pp［−0.77,+1.81］，达到 −1pp 非劣界值，232 道人写颜色题净差 0（3 提分／3 掉分）。24 父图固定 16 平均总时延 826.90→826.99ms（+0.01%［−0.23%,+0.23%］）。672 条字段、5,428 条自然问答、288 条固定计时、4 暖机均齐全。原始 DB 复算全部主分数与时延一致，4 条自然截断保留，无空答或观测到的计算竞争。单训练种子且字段为真实照片上的合成编辑，当前仅支持教师资格与部署时延，筛选的真实 QA 增益未达到预设晋级目标。A40 已释放，无后续 GPU 队列。[报告](../Qwen_vl/outputs/rres_field_distill/run_20261122/analysis/report.md) · [逐题分数](../Qwen_vl/outputs/rres_field_distill/run_20261122/analysis/scores.jsonl) · [完成状态](../Qwen_vl/outputs/rres_field_distill/run_20261122/status.json)

- **11月22日 TextVQA 三输入对照于北京时间 19:45:30 正常完成。** 同一 Qwen2.5-VL-7B 将固定 +6% 整图 A、由 A 实际低清 RGB 放大到历史 Full 网格 B、原图直达同一 Full 网格 C 配对。849 条问答、72 条固定 16 token 计时、12 项真实 GPU 门禁及 3 次暖机齐全。A/C 在全部 283 题上与历史生成 token 和输入一致；独立复算全部 849 条分数及 921 张实际输入栅格，B/C 的网格、视觉位置、输入 ID 匹配。普通组有一题的浮点尾差误计为两项比较各一次提分，CPU 分析另版修正，原答复、原始分数与计时保留。
- **正向组的主要信号来自低清像素仍可利用。** 129 题中 B 恢复 95 个满分、4 个部分得分，30 题仅 C 能从零分恢复到满分。30 题在全量折合 0.60 个百分点的已测覆盖；以实际分数计，该组 C 相对 B 多拿约 0.64pp 的全量分数份额。反向 26 题 B 降分 17 题，其中 15 题降至零分；C 全降至零分。128 个排除两组父图后随机抽取的普通题，A/B/C 为 81.09%／81.64%／83.91%，B−A +0.55pp［−4.53,+5.70］，C−B +2.27pp［0,+5.23］。样本来自已经评过的官方公开集，两个极端组按历史成绩筛选。固定长度端到端 A/B/C 为 842／2026／1966ms。继续以固定 +6% 为强基线，低成本读出优先作为待验证问题，严格 C-only 为字段保全反事实样本；实际成本和 ChartQA 布局保全仍需独立候选验证。A40 已释放，本轮 GPU 任务已结束。 [协议](rres_resolution_abc_prereg_20261122.md) · [结果](../Qwen_vl/outputs/rres_resolution_abc/run_20261122/analysis_v2/report.md) · [独立复核](../Qwen_vl/outputs/rres_resolution_abc/run_20261122/independent_audit/completion.json)
- **严格 C 恢复的六题图像抽查。** 固定哈希从 30 题抽 6，18 张重建 RGB 与推理哈希一致。单次 AI 目检中，船号及飞机注册后缀在 C 的字形更清楚；棒球和手表题也见实际干扰字段，秒表题在三种输入均能看到两个不同读数且标注有分歧，球衣背号受遮挡。六例显示不同机制，覆盖范围限于所抽个例。 [逐题图像回看](../Qwen_vl/outputs/rres_resolution_abc/run_20261122/visual_audit/review.md)

- **11月22日顶会选题的 CPU 回放。** 同题、同父图对齐全部 5,000 条 TextVQA 官方验证题。129 题（125 张父图）在整图 0.85×、R-res、+6%、+12% 四档均为零分，Full 与 HAWK 均满分且回答按大小写及首尾空格归一后相同。反向有 26 题（26 张父图）。129 题各自经历至少 3 个不同的真实低预算网格。按分数挑出的开发样本可检验原图细节与低清放大在相同高清网格上的差异。该组的 2.58pp 是全部修复且无其他损失时对全量的最大贡献。保存了输入哈希、分组条件和逐题完整回答；新运行限于 CPU 回放。[复核摘要](../Qwen_vl/outputs/rres_resolution_diagnostic/cpu_20261122/summary.json) · [逐题名册](../Qwen_vl/outputs/rres_resolution_diagnostic/cpu_20261122/cohorts.jsonl)

- **11月22日裁白边与降清全量于北京时间 15:01:05 正常完成。** 8,382 条新自然问答、588 条固定 16 计时、14 门禁、6 暖机全部合格，无空答、截断或观测到的计算竞争。只读复算 8,265 题的 57,855 条逻辑臂评分与逐题记录一致，原冻结保持有效。白边两档合计实际覆盖 TextVQA 65 题、ChartQA 2 题、RealWorldQA 0 题。TextVQA 同档比较，裁边升清 −0.072pp，裁边降档 +0.046pp，保采样策略相对固定 +6% 仅 +0.006pp，代表计时多 13.10ms；富集组有条件性提速（12 张中 7 张走低档裁边，均值快 22.68ms）。全量质效没有支持扩大严格白边策略。
- **跨任务时延账可抵销，代价由降档域承担。** 相对 R-res，TextVQA 固定 +6% 为 +1.258pp、+9.67ms，请求面积直接降到 R-res 的 85% 后，ChartQA 为 −2.60pp［−3.74, −1.48］、省 52.65ms（人写颜色题 −3.88pp），RealWorldQA 为 −0.523pp［−2.49, +1.44］、省 52.96ms。每域各按 12 个不同父图、两次固定 16 实测估计代表均值。点估计约每降档 1 次抵 5.5 次 TextVQA 升清。按官方题量比例，两域都降档平均净省 14.97ms/请求；只降 RealWorldQA 的点估计总差 +7.85s，配对计时区间跨零。此条覆盖下方启动状态，复核时 A40 无计算进程。[全量报告](../Qwen_vl/outputs/rres_blank_trim/run_20261122/analysis/report.md) · [完成状态](../Qwen_vl/outputs/rres_blank_trim/run_20261122/status.json)

- **11月22日用户要求直接安排保守白边裁切与降清全量。** [协议](rres_blank_trim_prereg_20261122.md)覆盖同一 A40、同一 Qwen2.5-VL-7B 上三个官方集合的全部 8,265 题。历史同题 R-res 和固定 +6% 作为质量基线，新增全量整图 0.85×、裁边匹配 +6%、裁边匹配 0.85×，以及固定阈值的保采样策略。逐图哈希与历史网格核对已经过，预期 8,382 条新自然生成、588 条正式固定 16 计时。几何选择只触发 TextVQA 41、ChartQA 2、RealWorldQA 0；利用冻结历史分数可得该保采样策略在 TextVQA 相对固定 +6% 的全量理论增益上限为 +0.158pp，相对 R-res 为 +1.416pp。此数是参与题目的上限，推理效果以正式结果为准。[几何审计](../Qwen_vl/outputs/rres_blank_trim/run_20261122/data/geometry_coverage.json) · [运行状态](../Qwen_vl/outputs/rres_blank_trim/run_20261122/status.json)

- **裁边和降清全量已于北京时间 11月22日 13:59:55 上 A40。** supervisor 2957237、worker 2957262，冻结 5,556 项依赖，SHA `7b237f93f8809de4aa812778693abba2edb30b74a1347e361ebfc3136bfc6d3c`。四组 CPU 原图裁切与无损 PNG 处理器包完全一致；14 条真实 GPU 门禁均通过，首 12 条正式 QA 已写入，正在实测固定长度时延。计时后自动继续剩余 QA 与报告。此条覆盖下文的历史空闲记录。[实时状态](../Qwen_vl/outputs/rres_blank_trim/run_20261122/status.json) · [运行合同](../Qwen_vl/outputs/rres_blank_trim/run_20261122/launch.json) · [GPU 门禁](../Qwen_vl/outputs/rres_blank_trim/run_20261122/gpu_gates.json)

- **三域全量固定升清于北京时间 11月21日 00:20:16 正常完成，11月22日复核无运行队列。** 两档 16,530 道自然问答、648 条正式固定 16 计时、15 真实门禁和 3 暖机齐全。独立复核 17,196 条均合格，评分和计时复算无差异，空答、截断和观测到的竞争均为 0。相对原 R-res，固定 +6%／+12% 请求面积在 TextVQA 提升 +1.258／+1.366pp，平均固定 16 时延增加 +1.35%／+2.87%，两档对 R-res 的配对区间均高于零。+12% 相对 +6% 仅 +0.108pp，95% 区间 [−0.45,+0.73]。ChartQA 总体 +0.28／+0.68pp，人写颜色题 −1.29／−0.43pp，整体仍高于历史同题 HAWK +6.28／+6.68pp。RealWorldQA +0.26／+0.65pp，区间跨零。两档均低于 TextVQA 的 +2pp 门槛，固定升清保留为强参考。A40 无计算进程。此记录覆盖下方运行中状态。[全量报告](../Qwen_vl/outputs/rres_night_uniform/run_20261120/analysis/report.md) · [独立完成复核](../Qwen_vl/outputs/rres_night_uniform/run_20261120/independent_audit/completion.json) · [夜间汇总](../Qwen_vl/outputs/rres_night_audit/run_20261120/summary.md)

- **11月20日晚盲核和有界字段鉴别已完成，三域全量固定升清已上 A40。** [夜间汇总](../Qwen_vl/outputs/rres_night_audit/run_20261120/summary.md)会在正式报告完成后自动合并结果。盲核覆盖 66 个变分和 16 个不变对照，33 个标记已有接触。两档均可辨的字符或数值误读有 16 个变分（12 升清提分、4 降分），其中正向质量折合全 640 题 +1.766pp，排除标记曝光折合 +0.828pp。仅一例一档字迹可确认、另一档未确认，且该例此前已见。已确认错成可见干扰字段的两题均在升清后降分。[盲核报告](../Qwen_vl/outputs/rres_night_audit/run_20261120/analysis/report.md)
- **20日晚定址与干扰独立编辑已经完成。** 北京时间 22:09:20 正常退出，177 QA、4 门禁齐全。12 个受控父图原生 R-res 低清定址 11 个双版都对，两条匹配大网格各 12 个双版都对。未经放大的低清只有一组未跟上目标编辑，严格错绑 0，合成面板接近饱和。三个有意抹去目标的对照均答了干扰值。已暴露真实题 8187 在同像素放大后读到目标，23333 在同高网格只靠原图读到 Spiuk。机制局部信号并存，首轮证据未达到新方法资格。[反事实结果](../Qwen_vl/outputs/rres_night_binding/run_20261120/analysis/report.md) · [完成复核](../Qwen_vl/outputs/rres_night_binding/run_20261120/completion_audit.json)
- **全量固定升清在同一卡立即接上。** 22:09:29 启动统一 worker 3762401，supervisor 3758945，15 个真实 GPU 门禁全部通过并开始正式固定 16 token 计时。三域全部 8265 题运行两档，预定 16,530 自然生成、648 正式计时。冻结 SHA `0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b`。按 [实时状态](../Qwen_vl/outputs/rres_night_uniform/run_20261120/status.json)与[协议](rres_night_uniform_prereg_20261120.md)追踪。

- **11月20日晚用户授权分阶段验证并继续安排有证据支持的计算。** [过夜计划](rres_night_plan_20261120.md)登记两批等视图盲核、目标／干扰字段定址转写，以及同一 A40 上完整公开基准的两个预先固定均匀升清档位。新一轮候选需要明确错误机制与至少约 2pp 的已观察修复空间。三个新工作独立实现，此项为准备记录，实际启动和完成以对应新 run 的状态为准。

- **11月20日整图分辨率分配实验已于 20:55:26 正常完成。** 960 自然生成、672 正式固定长度计时、9 门禁和 6 暖机全齐，1,647 条均合格，A40 已释放。320 独立 Text 主题上，R-res／固定小幅升清／仅题面／全图差／问题局部分别 80.656／81.750／81.313／80.469／81.063%，平均固定 16 分别为 827.26／844.28／830.30／847.48／884.96ms。问题局部净增 +0.406pp（4 提分、4 降分），均值开销 +6.97%，局部策略耗时 53.95ms。固定升清 +1.094pp 的探索区间 [−1.84,+4.06]。同样升级 80 题时，问题局部 81.594%、只看题面 81.625%。48 组同图两问中 19 组因问题而换框，0 组换分辨率。ChartQA 已暴露保护面板局部与 R-res 均 81.25%，16 道人写颜色题局部少对一题。实测所有 448 条路由计时的网格、输入 ID 哈希与生成 token 都和同问题、同选择档的固定参考一致。当前实现未通过晋级，不据本轮启动新 GPU 阶段。[完整报告](../Qwen_vl/outputs/rres_resolution_routing/run_20261120/analysis/report.md) · [实际状态](../Qwen_vl/outputs/rres_resolution_routing/run_20261120/status.json)

- **11月20日分辨率分配配对实验已启动。** [协议](rres_resolution_routing_prereg_20261120.md)冻结 320 新 Text 主父图、48 组新同图两问（41 组颜色、7 组布局或形状）、24 校准父图和 64 已暴露 Chart 保护题。比较固定 R-res、固定小幅升清、随机、只看问题、全图像素差和问题选区内的同一种像素差。每条实测策略请求包含所有路由成本和恰好一次原生 VLM 生成。共 960 自然生成、672 正式固定计时、9 门禁和 6 暖机。确认 582 项冻结输入，SHA `aca70439e23331d84bf8890bb69dcfeccde7fe8699852a175cc16c7503548422`，supervisor 3627506、worker 3627783。此记录的初始阶段为模型加载，以[运行状态](../Qwen_vl/outputs/rres_resolution_routing/run_20261120/status.json)为准。

- **11月20日局部字段读取与合并边界均已正常完成，A40 已释放。** 局部读取 v3 于北京时间 19:29:56 完成，6 门禁、5 暖机、240 校准、1,200 固定 16 计时、832 自然请求全齐，2,283 条均合格，SQLite 完整性通过，未发现自然回答截断、空答或 GPU 计算竞争。独立 Text 320 题上，原图局部相对 R-res −1.438pp（0 提分、5 降分），固定长度均值开销 +0.62%。等时宽限内的均匀升清相对 R-res +2.406pp（探索性 95% CI [−0.62,+5.50]），Chart 64 题局部原图与 R-res 均 81.25%，32 道多年份挑战上局部原图与 R-res 持平。当前局部读取未晋级。[分组修正后的报告](../Qwen_vl/outputs/rres_field_readout/run_20261120_v3/analysis_v2/report.md) · [原始状态](../Qwen_vl/outputs/rres_field_readout/run_20261120_v3/status.json)
- **合并边界 v2 于 19:36:20 完成。** 10 真实门禁、5 暖机、120 固定计时、663 自然问答齐全，独立复算逐题分数与时延中位数无差异。独立 64 题上，廉价选择相对原生 R-res −3.125pp（0 提分、2 降分），比固定盲选 +1.56pp，固定长度中位时延持平。11 道已暴露 ROI 有 2 题因左移恢复，24 对数字编辑全部条件均双版答对，无法用该面板区分跨组效应。本版同样未晋级，未排后续 GPU 计算。[报告](../Qwen_vl/outputs/rres_merge_boundary/run_20261120_v2/analysis/report.md) · [完成复核](../Qwen_vl/outputs/rres_merge_boundary/run_20261120_v2/completion_audit.json)

- **11月20日用户确定继续以 R-res 为底座，两个无训练实验已顺序执行／排队。** 第一顺位 [局部字段读取协议](rres_field_readout_prereg_20261120.md)，一次 R-res 草稿后用同次前向的定位信号，比较原图局部、同框低清和普通整图 OCR，并与实测同延迟的均匀升清比较。320 个独立 TextVQA TRAIN 主父图、32 个 OCR 富集多年份挑战父图、64 个已暴露 ChartQA 保护父图，另有 24 个 Text 校准父图。继续门槛为独立 Text 净增至少 2pp、固定 16 请求均值开销至多 5%、胜过同延迟均匀升清且保住 Chart 优势。实际 [v3 状态](../Qwen_vl/outputs/rres_field_readout/run_20261120_v3/status.json)，supervisor 3484705、worker 3484724，19:03 已通过 3 图共 6 个真实 GPU 身份请求并开始 240 次校准，随后 1,200 次独立固定长度计时和 832 次自然 VLM 请求。v1 改善独立请求计时前处理后封存，v2 冻结监测导入错误出现在加载前，0 GPU 请求，保留两版。Chart 颜色细分按冻结 16/16 名册在 [CPU 重分析](../Qwen_vl/outputs/rres_field_readout/run_20261120_v3/analysis_v2_source/launch.json)补正，原始请求与主判定保持。
- **第二顺位 [固定 token 的 2×2 合并边界](rres_merge_boundary_prereg_20261120.md) 已在同一卡登记等待。** [v2 状态](../Qwen_vl/outputs/rres_merge_boundary/run_20261120_v2/status.json)，supervisor 3486354 等上述 v3 成功完成及 A40 空闲。共享同一 R-res 视觉编码的 post-block patch 特征，各相位维持 K／mRoPE，与组内置换、随机和廉价无答案策略比较，包含 64 个独立真实字段题、11 个旧小字 ROI 及 24 对单数字编辑。计划 663 次自然生成、120 次固定 16 计时、10 门禁、5 暖机；123 个实际输入 CPU 门禁已通过，第二顺位 GPU 待起。第二底座、多预算确认和训练留待新结果。

- **11月20日 R-res 局部检索十条件已完成。** 北京时间 18:27:08 supervisor 正常退出，完成 576 拟合生成、2,880 主 QA、360 固定 16 token 计时、13 门禁、10 暖机，3,839 条均合格。TextVQA 独立划分的 160 父图上，像素增益选区的原图裁剪相对同框低清裁剪 +2.000pp（4 得益／1 损害），但相对 R-res −1.875pp。带门控只在 17/160 题裁剪，对 R-res +0.250pp，来自一题分数变化，固定 16 延迟 +6.0%。ChartQA 与 RealWorldQA 门控净增 0。随机框在 Text／Real 相对 R-res +1.688／+9.375pp，配对区间跨零，在 Chart −6.250pp。Real 均匀升清 +12.500pp、耗时 +12.3%。本版九框、CLIP 与弱监督在实测质效上无稳定优势，保留同框源像素的局部机制信号。Text 是同一发布训练分片独立划分，Chart／Real 各 64 题以前已暴露。 [完整结果](../Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2/analysis/report.md) · [原始状态](../Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2/status.json)

- **11月20日新增授权并启动 R-res 局部检索对照。** [冻结协议](rres_region_retrieval_prereg_20261120.md)比较原 R-res、近同 K 整图、约 1.25 倍 K 整图、随机框、语义框原图／低清两臂、普通增益排序、源像素增益原图／低清两臂和带跳过门控的源像素策略。64 个 TextVQA TRAIN 拟合父图、160 个独立划分的 TextVQA 父图、ChartQA 与 RealWorldQA 各 64 个已暴露官方迁移父图。计划 576 次拟合生成、2,880 主 QA、360 固定长度计时、13 真实门禁和 10 暖机。首版在加载前由 CLIP 提前导入未打补丁的 Transformers 触发作者 runtime 来源门禁，0 生成，保留其源码和记录。第二版只调整加载顺序、复用完全相同的面板和条件，通过 CPU 资格检查并冻结 387 项，SHA `e04abc50733c3dcf4840a985bbbef3e355eb5414c9117edbe88e1d49772148e2`。supervisor `3378533`、worker `3378976`，北京时间 17:55 已通过 13/13 真实 GPU 门禁并产生首批拟合生成。以 [实际状态](../Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2/status.json) 和 [launch](../Qwen_vl/outputs/rres_region_retrieval/run_20261120_v2/launch.json) 为准。完成时自动出报告。
- **11月20日同框裁剪与全量修复均已完成。** 同框裁剪北京时间 16:02:37 退出 0，10 门禁、92 自然 QA、72 固定计时、4 暖机。Text 11 题上，R-res／低清裁剪／原图裁剪／整图升清为 3／9／11／9 题，原图对低清多对两题，其中一题 R-res 本就答对。Chart 8 题、Real 4 题两种裁剪答题相同，均匀升清各多答对两题和一题。小面板使用已暴露 oracle 框。独立全量修复于 15:58:11 完成 41,325 QA、720 正式计时；定向 QK 对 R-res 的 Text／Chart／Real 差为 −0.426／+0.760／+0.392pp。高频输入的 Text 得分高于低频对照 1.018pp，仍低于基础 R-res 0.084pp。这两条完成记录覆盖下方等待和运行中的历史状态。[同框报告](../Qwen_vl/outputs/rres_crop_probe/run_20261120/analysis/report.md) · [全量修复报告](../Qwen_vl/outputs/rres_repair/run_20261119/analysis/report.md)

- **11月20日 R-res 场景分析与局部像素验证。** [三域逐题结论和证据索引](rres_scene_analysis_20261120.md)记录 Chart 颜色/系列优势、Text 局部精确读字损失及 RealWorldQA 双向得失。用户已授权[同框裁剪像素对照](rres_crop_probe_20261120.md)，23题、四条件、92自然QA和72固定16计时。23图真实处理器 CPU 资格检查通过，冻结 SHA `a71ba5e6296d3fc14708cb3c840be8f1a18f3114e3cf3d927d9c7c69ed59b6d3`。北京时间13:18 supervisor 2970091 已进入 `waiting_prior_run`，待前序全量结束及GPU空闲后自动执行，真实GPU门禁和结果待跑。先查[全量修复实时进度](../Qwen_vl/outputs/rres_repair/run_20261119/status.json)及[新验证实际状态](../Qwen_vl/outputs/rres_crop_probe/run_20261120/status.json)。完成报告位于新run的 `analysis/report.md`。此条授权覆盖本协议，早期暂停或等待记录属于历史。
- **11月20日HAWK七条件三个完整benchmark已完成并独立复核。** 北京时间09:30:31，47门禁、57855/57855自然QA、1008/1008正式计时、7暖机齐全，worker/supervisor正常退出；[完整结果与边界](hawk_full_results_20261120.md)。只读原始DB重新评分57855条，与主分析逐题/21组汇总0差异；父图配对区间另版保存。Full/HAWK/R-res的Text为85.336/83.200/77.260，Chart86.760/77.160/83.160，Real68.889/65.229/64.837%。固定16的HAWK/R-res为1.99/1.99/2.24倍，HAWK相对Full仅约1.14–1.15倍。R-res在Chart有+6.00pp实测优势，主要来自human；Text损失5.94pp，Real净差3题且区间不支持已证明非劣。熵移植已包含低熵文本过滤与负熵加权，三域无稳定收益；facility/组合在Text及Chart下降并增开销，最大图选择约51.5秒。仅否定当前固定移植，不否定原EADP内部贡献，不称全部剪枝方法均弱于缩图。此前停止/恢复和partial状态保留在下文，由本条完成记录覆盖。
- **R-res修复任务已在HAWK结束后自动接上，仍在训练，不是已完成新结果。** supervisor1606905、worker2622770，冻结snapshot/协议未变；20真实GPU门禁（含16条零身份、最大原生N16170及原生CE身份）全部通过。11月20日10:34核验QK targeted、QK random、HF三臂各1536更新完成，LF在训练，尚无主QA/正式计时；前三最佳TRAIN-val CE为0.227841/0.249316/0.370673，共同初始0.371261，不能当benchmark增益。四臂训练完成后按授权自动进入五臂41325主QA/720计时，不加候选、不重启旧队列。实时以[status](../Qwen_vl/outputs/rres_repair/run_20261119/status.json)为准。另发现新run CPU report的旧DB后缀引用错误，冻结源保留，独立CPU版修复；不影响训练/推理/五臂自身评分，不需要重跑GPU。下文11月19日“尚未开始/等待GPU”为历史启动记录。
- **11月19日用户新增授权：R-res 两条修复思路必要训练后直接全量评测。** 用户明确要求“可以实验去尝试一下，直接跑全量的数据集吧”，覆盖[新协议](rres_repair_prereg_20261119.md)内的 QK 读出适配与编码前高频残差，以及各自随机头/低频匹配对照。新目录 `Qwen_vl/outputs/rres_repair/run_20261119/`，独立源码 `Qwen_vl/scripts/rres_repair/`，不恢复旧队列。官方 TRAIN fit512/val64（Text/Chart各半）、32校准题明确复用fit；与8265题评测5437父图及保留240图的原文件/RGB排重通过。四训练臂各1536更新，单seed探索；五臂共41325主QA、720独立计时，全部按固定配置进入全量，不以小面板准确率筛选。CPU模块/真实tiny Qwen CE与反传/恢复/评分审查完成，7B真实GPU门禁与训练尚未开始；新CPU资源队列将在原HAWK任务释放GPU后执行，实际状态以新run `launch.json/status.json` 为准。原HAWK全量授权继续有效，旧源/输出及handoff字节不改。新授权取代此前讨论阶段“不新增训练/GPU”的范围边界，仅限本协议。
- **R-res修复新队列已真实启动并核验等待状态。** supervisor `1606905` 从新run的可执行snapshot启动，`launch.json/status.json` 为 `waiting_gpu`，NVML观察到原HAWK worker `1124253` 持续占用GPU；没有提前加载新模型或训练。冻结6182项，SHA `0ae82c49d54f49712866930b2287cffd2e94098c45a86013ca94d5d23925f2e7`；51项CPU检查通过（运行环境33项、数据/统计环境18项），初次测试路径/fixture错误及修正均保留。GPU空闲后自动门禁→校准→6144更新→41325主QA/720计时→分析；当前不能称训练或全量已完成。查看[新状态](../Qwen_vl/outputs/rres_repair/run_20261119/status.json)和[启动合同](../Qwen_vl/outputs/rres_repair/run_20261119/launch.json)。原HAWK启动核验时QA23074/57855，仍自行继续。
- **11月19日核实：全量尚未完成，v1已于11月18日20:39停止。** 原始`status.json`为`UnicodeDecodeError`：资源管理器读取`ollama stop qwen3:32b`的UTF-8 stderr时以ASCII解码，发生于下一条QA的`begin`之前，属于外围执行故障，不是生成算法失败。已保存47门禁、7暖机、1008/1008正式计时、7099/57855自然QA；RealWorldQA七臂各765完整，Chart六臂各249／facility250，Text尚未开始。v1全部源／输出／freeze／失败保留。用户现要求列数与简单分析，先汇总完整RealWorld域及独立计时，不把Chart前缀当全量。原全量授权仍有效，已于11月19日16:16真实恢复QA：仅启动环境`PYTHONUTF8=1`（及stdio UTF-8），生产源码／算法／输入0改动，CPU原helper真实Unicode pipe复现与修复通过。独立执行合同`execution_freeze_v2.json`（SHA `d2fd4f70d5519b67cedeff6d20e8d34d93c7aabee8a08960ef9b60716cab385b`）及v1失败快照保留；supervisor1124238／worker1124253、launch-index2。已观测QA7109并继续Chart，47门禁／7暖机／1008计时未重跑，72小时首post-load deadline（11月21日16:42）及62000 attempt上限不重置，无训练、调参、新条件或旧队列。实际恢复状态以run最新launch/status为准。完整Real域独立评分及1008计时复算见[CPU补充汇总](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_complete_domain_summary_20261119T081149_388985Z/summary.md)：Full68.89／HAWK65.23／熵64.97／facility65.36／组合64.44／EADP61.31／Rres64.84%；facility对HAWK净增1题且增开销，未形成方法增益资格。
- **最新用户授权：11月18日三个完整benchmark已于16:40启动，47项真实GPU门禁全过，正式计时／全量pipeline运行中。** 用户要求“直接跑几个数据集的全量，实验包括复现HAWK，都记录性能参数”，取代此前小面板的数量／时间限制，限于[固定全量协议](hawk_full_prereg_20261118.md)。新run `Qwen_vl/outputs/hawk_full/run_20261118/`，Text5000／Chart2500／Real765，共8265题×7条件＝57855自然QA，另1008固定计时、7暖机及最多64门禁；无训练、旧队列或参数扫掠。条件为Full、官方HAWK20、熵／facility两个独立替换及其组合、原EADP同底座参考、Rres20。数据原生几何／原图／官方标签与评分兼容已CPU核对，5437父图与保留240交集0；当前发布版原HAWK和新组合分别判断。5565项依赖已冻结（SHA `ed26b75bd3aa06cb0741f69eb70eae391825444832ae2c54aa186f72d3f7d828`）；supervisor3283175／worker3283188，最大N16170及另一图表上的47项真实门禁全部通过，Full／HAWK新旧wrapper首logits及生成逐位身份、变体选集／输出重复一致、原mRoPE／压缩prefix／cache／decode、全K身份、固定1／16长度均过，7条件已暖机；16:57进入1008条正式计时，后续按Real→Chart→Text自动跑57855自然QA。当前尚无全量质量结果；以实时计数判断进度，不提前称已完成全量复现或有组合增益。实时状态以该run的`status.json`、`launch_latest.json`及逐条SQLite为准；结束后自动分析并退出，不排下一GPU阶段。历史小面板事实与失败不变。
- **11月18日CVPR2026有界复现完成，无GPU／训练队列。** [结果与边界](cvpr2026_reproduction_results_20261118.md)、[协议](cvpr2026_reproduction_prereg_20261118.md)，新run `Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/`。HAWK当前官方发布版29项CPU测试、14真实门禁通过，完成96题三臂288主QA、216独立计时、3暖机，共521次，post-load718.211／3600秒，15:34:04完成、exit0。主分析0异常，独立评分／计时／178冻结项一致。三域Full／HAWK20／缩图质量：Text94.06／90.94／81.56，Chart84.38／87.50／93.75，Real68.75／68.75／53.12；均公开已暴露32题，不是完整benchmark或新确认。Ollama自动重载竞争后按用户明确授权卸载，原216不可作clean三重复；事前选定repeat2的72条仅具单重复、资源采样资格，固定16请求Text2123／1878／845ms、Chart1983／1729／815、Real2401／2134／927。4题AI原图核对确认双向目标／文字错误和1例百分数表示歧义，不改指标。保留HAWK强参考，未形成新方法或自动下一计算。Hi-Lo作者FA2唯一构建达900秒止损，0新GPU调用，属于环境资格未过而非方法否定。
- **11月17日两篇有界复现已完成，无GPU／训练队列。** [结果与停止判断](official_reproduction_results_20261117.md)：288题×10条件，2880主QA、720独立计时；最终analysis_v4 complete，独立重算全部评分／计时一致，源码／输入／预算审查0异常。Q-Zoom保留为强参考：Doc97.94，固定16token1097ms，对高预算4B底座96.96／1524ms；小面板与命名粒度不支持可靠非劣或纯ROI因果结论。Hi-Lo最小因果修复eager适配keep10%／20%三域大降、无竞争力成本，接口门禁通过但论文表现未闭环；eager与作者FA2的fusion mask语义未证等价，登记未解决复现差异，不否定原方法。两篇post-load968.61／2418.77秒，各低于7200；最后GPU于北京时间16:52:20正常退出并释放。停止当前Hi-Lo工作点扩跑，不新增方法、训练、旧队列或尺度探针。协议及失败均保存于新run `Qwen_vl/outputs/official_reproduction/run_20261117/`。
- **此前11月17日CPU复审，执行前状态现由上条完成记录覆盖。** 独立CPU重核160条评分、96新QA／120计时／8身份生成及源输入冻结，原尺度结果一致。新查Reading Right, Answering Wrong、Res-Bench及LookZoom v2直接覆盖尺度不稳、可读却答错和跨分辨率定位蒸馏；尺度交叉接口降为机制备选，不自动续GPU。固定Q-Zoom与Hi-Lo两份官方源码：Q-Zoom已核公开最终checkpoint版本，尚未下载权重或集成；Hi-Lo官方5项轻量CPU测试通过，但剪枝分支的未定义变量已CPU复现，属于实现门禁未过。没有完成新的官方质量／成本复现，没有GPU／训练队列。旧PACE实际4765条生成后聚合失败，不能称0QA或自动重跑。见[复审判断与继续停止条件](research_reassessment_20261117.md)。本条覆盖下文11月16日的下一步优先级，不改其已完成事实。
- **最新低清像素／尺度鉴别已完成，当前无GPU队列、无训练。** 北京时间21:57:46完成96新QA、120固定计时和8次身份生成，post-load155.41秒、exit0；32题CPU真实输入、86项冻结检查通过。相同512像素放大后，按TextVQA指标修复损失层7/8、保全both1层8/8，但反向层7/8降至零分；指标含别名／命名粒度误差，不能全部称真实视觉损伤。成本接近full：首logits455ms，对R-res160ms；固定16token1090对790ms。定位提示仅修复1/8，中性0/8。保留“同低清信息的尺度／表征依赖”这一窄问题资格，不把放大当方法，不立即训练。下一步建议仅两项交叉接口鉴别，尚未加入GPU队列，见[结果、反方与下一笔计算](pixel_readout_probe_results_20261116.md)。P1当前3文档面板停止扩跑。
- **此前多页追加GPU已完成并退出。** 同3文档全部剩余17题已于北京时间21:08:36完成68新主QA、68固定计时及33次控制生成，post-load290.13秒、exit0。运行时A40采样该进程最高29914MiB、GPU利用率达到100%；任务退出后释放显存。4条旧题stock完整生成及6对新题短身份门禁均通过。CPU汇总也已完成。自动分析器原先误写旧stock目标文档导致partial，已另版严格按冻结target修正至analysis_v3 complete，原分析源/结果保留、质量成本数值不变；独立复核115项源码/输入SHA、68/68/33及全部门禁通过。见[追加协议](prefix_lifecycle_append_prereg.md)，实际完成记录在supplement_v1/execution_v2/status和coordination。
- **本轮有界资格实验已完成并收束。** 用户在文献调研后授权记录计划并安排实验；已完成3文档6题、24主QA、24固定长度计时、10次负控/身份调用。门禁通过，v2正常退出，累计post-load保守记账381.50秒。当前不自动安排下一GPU、训练或扩样。见[结果与停止判断](prefix_lifecycle_results_20261116.md)、[研究决策](research_decision_20261116.md)及[冻结协议](prefix_lifecycle_prereg.md)。
- 目标仍是有实质方法贡献、可靠质量—实际成本优势的视觉token压缩/高效推理方法。目前**没有达到这个目标的方法**。
- 不要求继承EADP、学生、R-res、固定K256或A+B。已有组件是参考和工具；已知组件不自动否定完整方法的贡献，拼接组件也不自动构成创新。
- 原20冻结队列全部完成。经过查新，E09/E13降为已有参考，E19为workload参考、E20为因果诊断；不能称20个原创方法。R21/S1作为另编号的合理假设实际做过阶段性实验，负结果不撤销假设资格。
- **最新后续范围**：第三轮114次＋题序27次＝141次新自然生成；136次优化更新、65次单独CE评估调用。它们不是全项目累计，也不是独立图片数或独立确认样本数。
- 保留的240确认父图未进入本次research20后续QA/训练；只做已登记身份核对。现有探索图可以继续分析，不能再称独立确认。`context_doc_4782`已在载体测试中接受答案训练，即使出现在旧dev也不是项目级从未训练图。
- 研究执行分支为`codex/research20-open-space`。最近一次GPU诊断使用commit `7f413ce8`；文档整理后HEAD会更新，不能把该commit当当前HEAD。重用本地合适分支，不自动清理其他人的改动。

## 已经得到什么，以及结论到哪里为止

|已有证据|可以用于什么判断|不能据此说什么|
|---|---|---|
|若干原型的selector/额外编码开销抵消prefill节省；直接降低分辨率是强参考|新方法必须计全部额外开销，并与相近实际成本的简单工作点比|所有选择方法都不可能快；本机适配就是官方SOTA复现|
|E03胜弱复制mean，后续却未胜简单空间细分|停止当前rank-one构造扩大；以后先设强简单对照|所有多代表/矩方法无效|
|R21固定边际的联合采样，在真实固定状态输出上无稳定收益|停止该planner机制阶段；保留实现/负结果|已跑216＋36下游QA或252正式timing——这些未执行|
|S1共享gate完成36层九对照、128更新、82真实QA；当前初始化和自由生成均无优势|停止当前版本扩训。阳性对照本身退化，保留优化/过拟合解释|CE能降就说明训练/泛化对照已可靠；所有训练式gate压缩都无效|
|B像素交换门禁24QA：图表有错，但感知/legend/跨cell解释未排除，Doc简单mean已正确|不投入当前局部关系码训练|已经定位关系机制、已实现新关系方法|
|三页循环题序27QA：full100%，reselect90.109%，固定原索引92.877%；固定索引仍会随题序恢复某题，重选又有修复与破坏|存在选择与读取状态的交互线索；纯题目难度、纯slot或纯selector解释都不足|三页能代表总体；已经证明一个新的读出机制或新方法|
|题序实验648份probe实际是模板尾部/assistant标记，未直接取题目文字|先比较合理的简单观测设置，避免只胜某个弱配置|模板隐藏态没有问题信息，或一定是bug；换probe位置即创新|

**可复用的成果**是原生Qwen3-VL多流/位置/缓存接口、逐条生成与成本记录、现有学生/简单参考、正常sequence-CE载体和上述停止证据。它们降低以后实验成本，但不计作论文方法进展。实现/审计数量不能替代清楚问题与可重复优势。

## 本轮已完成的有界研究判断

**此节记录此前已完成的小面板结论。最新全量授权与实时状态见顶部，不从本节的“无队列”恢复旧边界。**

**最新决策：11月18日HAWK当前官方发布版有界复现完成，暂不立项新方法。** [本轮结果](cvpr2026_reproduction_results_20261118.md)支持按任务保留高清后剪枝与直接缩图两个强参考，不把token减量视为等比例端到端提速。HAWK离线head估计与组件因果贡献未重做，当前作者release也不等同原CVPR执行树。Hi-Lo作者FA2构建止损，先前eager未解差异仍未被闭环或证伪。无GPU／训练队列。此前[Q-Zoom／Hi-Lo面板](official_reproduction_results_20261117.md)及P1多页面板均不扩跑；尺度／表征依赖仍仅是备选，未因复现完成获得新计算资格。原证据见[尺度鉴别结果](pixel_readout_probe_results_20261116.md)、[研究决策](research_decision_20261116.md)和[11月17日复审](research_reassessment_20261117.md)。宽泛风险路由不立项。

用户恢复后已按以下顺序执行；这是已完成安排，不是待启动队列：

1. **零GPU资格核算。** 固定公开多页数据版本，统计完整文档的原生视觉token数，核对prefix复用、低比特缓存、总状态与实际成本。单页1024token的BF16视觉KV约144MiB，不自动构成瓶颈；高分辨率多页亦不能从此反例排除。
2. **准备有界强参考面板。** 本地可复用官方Git字节相同的PDF；官方Git1082题版本与HF1091题版本不混用。144dpi完整文档、原生动态分辨率、20000视觉token保守上限当前留下3文档，每文档按无gold的hash规则固定2题。保留135文档名册中134份可核PDF的长度分布、1份缺失与排除，不能把短文档段代表所有长PDF。
3. **CPU及独立审查通过后推理。** 四参考为完整BF16共享prefix、真实packed4bit共享prefix、R-res共享prefix、四流2乘2空间mean共享prefix。所有参考给予相同分支复用机会，完整文档一起因果prefill；不把逐页独立KV拼接冒充原生。实际K按各臂报告，不固定K256。量化强参考不能用fakequant替代。
4. **本轮上限。** 3文档乘2问乘4臂，24条主自然QA，另有明确上限的集成门禁与固定长度计时；post-load累计3600秒。训练不启动。源码、导航和数据执行前复制冻结至新run；逐条结果与失败保留。
5. **结果只决定是否还有值得的方法问题。** 官方完整评分需要GPT抽取，本轮不调用外部judge；保存原回答，字面raw metric作proxy，另做盲化人工核对。3文档不支持总体显著性或1pp非劣结论。若强参考足够、source bank与重算抵消收益、full质量不足或集成不可靠，停止本场景，不自动开候选池。

新run为`Qwen_vl/outputs/prefix_lifecycle/run_20261116/`。v1在默认nvcc10.1编译门禁处停止，0QA、失败保留。v2只换已有CUDA12.6隔离环境，科学run/core与数值门禁不变，真实CUDA及两题原生身份门禁通过；2026年11月16日20:47:17完成，exit0。24主QA、24计时、10负控/身份生成无缺失或重复，11项native和8项analysis CPU测试通过。v2 post-load341.50秒（含JIT205.56秒），v1保守记40秒，累计381.50秒。

**根据新证据收束当前面板，不自动续GPU。** 完整共享prefix已经可复用；q4将KV tensor驻留降低71.9%，但本机反量化后端并非融合attention，不能将其慢外推为机制无效。R-res冷构建均值2.29秒，mean4.79秒，warm成本接近；full在两条跨页题拒答、数值题答错。独立AI盲化参考核对为full 2正确/3错/1歧义、q4同、R-res3正确/3错、mean0正确/3错/3歧义；不是人工或官方成绩，人工核对和GPT抽取未做。独立反方同意不立刻追加GPU。此3/134短token尾部面板既不能支撑方法立项，也不能否决全部长文档机会。后续先核full失败与歧义的图像/标注及真实压力；不能换题后冒充独立确认。

**旧36次probe校准降为可评估选项，不属于本轮队列。** 新runner仍未实现、未执行，旧27条诊断已经完成，不再重跑。query-intent steering没有已成立的方法或授权队列，不能从对话提议恢复为主线。

## 原始证据索引：按问题查，不从所有日志重新探索

|用途|入口|
|---|---|
|三个完整benchmark的HAWK七条件质量/时延、R-res任务取舍、熵过滤与facility尾部|[11月20日全量结果](hawk_full_results_20261120.md)、[协议](hawk_full_prereg_20261118.md)、[原始run](../Qwen_vl/outputs/hawk_full/run_20261118/)|
|正在运行的R-res必要训练与五臂全量任务|[修复协议](rres_repair_prereg_20261119.md)、[实时状态](../Qwen_vl/outputs/rres_repair/run_20261119/status.json)|
|CVPR2026 HAWK发布版有界复现／Hi-Lo作者FA2环境止损、资源竞争及原图核对|[11月18日结果](cvpr2026_reproduction_results_20261118.md)、[协议](cvpr2026_reproduction_prereg_20261118.md)、[原始run](../Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/)|
|Q-Zoom／Hi-Lo官方有界复现、实现边界、质量成本与停止|[11月17日结果](official_reproduction_results_20261117.md)、[协议](official_reproduction_prereg_20261117.md)、[原始run](../Qwen_vl/outputs/official_reproduction/run_20261117/)|
|原20完整卡片/对照/成本与停止条件|[冻结起点](research20_protocol.md)、[独立审查](research20_independent_review.md)|
|原20全部成绩、所有seed/逐样本损益和资源|[首轮结果](research20_round1_results_20261116.md)|
|E03/E15/E17/E20和R21后续|[后续结果](research20_followup_results_20261116.md)|
|投影次序、因果支持、原生QKV、成本探针|[第二轮](research20_round2_diagnostics_20261116.md)|
|训练载体、B门禁、共享gate全层/CE/QA|[第三轮](research20_round3_results_20261116.md)|
|27题序诊断与逐题轨迹|[题序报告](research20_bundle_order_diagnostic_20261116.md)|
|R21/S1资格与未执行阶段|[角色补充](../Qwen_vl/outputs/research20/run_20261116/audits/role_qualification_overlay_v1/review.md)|
|逐条原始记录/冻结/失败/成本|[research20 run](../Qwen_vl/outputs/research20/run_20261116/)|
|更早30方向、上下文替代、学生迁移等|[历史handoff](project_handoff.md)及其各阶段完成报告；旧“下一步”不是现行队列|
|历史压缩归档/恢复范围|[2026-11-15归档说明](../Qwen_vl/outputs/research_archive/20261115/README.md)|

旧handoff含已过期的启动状态、方向建议和历史确认集使用，不能按其中某个“下一阶段”直接启动。不同run的分数/样本/确认身份不能混为一组。现有VisionZip/DivPrune/CDPruner等本机适配并非全部官方recipe复现；未来与SOTA比较前必须说明兼容性和复现程度。

## 仓库与数据保护

- 不移动、删除或改写旧脚本、outputs、SQLite、模型、特征cache、manifest和失败。它们被路径/SHA或其他run引用；需要修复用独立新版本。
- `docs/project_handoff.md`既有未提交改动属于用户工作，且当前字节被历史freeze引用。本次原样保留；不要直接在其头部插新状态，也不要改旧SHA让检查通过。当前入口解决“历史交接不可随便改、现行状态又需更新”的冲突。
- 本次整理前既有dirty还含`Qwen_vl/scripts/context_substitution/`、`Qwen_vl/scripts/idea_sweep/`及两份prereg，不纳入本次整理commit，不清理。
- 此入口、AGENTS和README是可更新导航。未来若实验需要保存当时研究决策，将入口复制到该run的不可变snapshot再绑定；不要把可变导航的live路径加入新的推理依赖freeze。原代码、协议和输入仍按正常科研冻结。
- 本轮后续计时有桌面图形竞争，只是探索成本。旧正式timing另有边界；不能追溯假设其全部污染，也不能据此宣称新原型正式更快。不得干扰他人进程。

## 给新对话的接手文字

> 请先核Git与最新产物，完整读AGENTS、当前入口和历史handoff；再读docs/hawk_full_results_20261120.md和docs/rres_repair_prereg_20261119.md。HAWK七条件已于11月20日09:30完成57855QA、1008计时，独立复算一致。R-res为强且有任务边界的基线；当前熵/facility移植无稳定收益，不自动追加追分。11月19日用户已明确授权R-res必要训练后直接全量，取代更早“不训练/无队列”边界；新run已自动接上，在四臂训练后跑五臂41325QA/720计时。先核rres_repair/run_20261119/status.json、launch.json和DB，不能把TRAIN-val CE当全量准确率，也不能误恢复旧队列或重复启动worker。历史参考CPU report后缀错误用另版修复，不改冻结源/旧输出，不重跑GPU。除此固定协议不加候选、训练或调参。保留240确认父图、用户dirty、历史handoff字节和全部冻结源／原始输出。
