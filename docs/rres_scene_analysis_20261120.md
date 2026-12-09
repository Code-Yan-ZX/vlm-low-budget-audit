# R-res 在三类视觉问答中的得失

2026-11-20。基于已完成的 Qwen2.5-VL-7B-Instruct Full、HAWK20 和 R-res20 配对全量结果，每臂 8,265 题。三个数据集分别保留原生评分。本页记录事后诊断、反例和下一项可检验的问题。

| 数据集 | 题数 | Full | HAWK20 | R-res20 | R-res 相对原图的等效边长中位数 |
|---|---:|---:|---:|---:|---:|
| TextVQA | 5,000 | 85.336 | 83.200 | 77.260 | 49.42% |
| ChartQA | 2,500 | 86.760 | 77.160 | 83.160 | 65.92% |
| RealWorldQA | 765 | 68.889 | 65.229 | 64.837 | 44.63% |

等效边长为实际送入编码器的像素面积除以源图面积再开平方。名义20%指相对 Full 的 token 预算。Full 的最低像素预算会放大小源图，R-res 的实际 K 又受网格取整影响。ChartQA 中 2,304 题的 R-res 实际 K 小于 HAWK，此子集仍高 5.51pp。

- **ChartQA**。R-res 相对 HAWK 净多150题，132题净增来自 Full 正确的题。人写题整体 +11.04pp，自动生成题 +0.96pp。固定同时含两类题的103张图，按题分别 +12.14 和 +1.49pp。人写题中含颜色词232题，R-res 相对 HAWK +22.84pp，其余1,018题 +8.35pp。同一张图含两类题的156父图，颜色词组的额外优势为 +12.18pp，父图重抽样95%区间 [1.92,23.08]。同图算术提示的对比未见同向优势。图例、颜色和系列对应是目前较强的线索。第1227/1228题共用一张柱图，R-res 找对最高年龄组，却算错21–24岁两根柱的差值。HAWK 正好相反。[Chart分组与复核](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/chart/findings.md) · 同图输入示例（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/chart_same_image_examples.png`）
- **评分敏感性**。在数值完全相同且只差百分号的错误上，假设按相同数值量级计对，HAWK/R-res 分别增加49/18题，差距由 +6.00 变为 +4.76pp。原生表不改，百分号也可能表达真实单位差异。颜色差异在这个敏感性口径下保留。视觉审查同时发现数值分隔符、颜色命名和题目歧义。自然QA只保存 HAWK 选择索引的哈希，无法从该记录定位被裁去的具体区域。分层、同图与格式敏感性（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/cross_dataset.json`）
- **TextVQA**。题面同时含直接读字及空间指向词的258题，Full/HAWK/R-res 为86.86/83.76/67.40，R-res 比 HAWK 低16.36pp，其余4,742题低5.37pp。第34841题 R-res 将手臂 `RUSSIA` 读成 `Russ1A1`。有些问球队的题需要读小球衣字却不含这些词。原图大小、实际缩放比和实际K偏差单独预测降分都很弱，正字和位置词只是风险线索。定向QK全量76.834，对本run R-res 77.260低0.426pp，固定16请求约慢0.7%，随机头比较以完整run为准。[Text分组复核](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/text/analysis.md) · [完成两臂复核](../Qwen_vl/outputs/rres_repair/run_20261119/cpu_analysis_20261120/rres_targeted_pair/quality_audit/quality_audit.md)
- **RealWorldQA**。R-res独对63题、HAWK独对66题，共129题对错分歧。题面空间方向组308题，R-res +1.95pp，计数组225题 −5.78pp，两配对区间均跨0。大车辆仍可计数，小路牌和远处属性则容易受分辨率影响，这些是双方都有反例的观察。两种独胜组的实际缩放比例接近。[RealWorldQA复核](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/real/report.md)

TextVQA 事后回放：把同时出现读字和位置提示的258/5000题直接交给 Full，其余走 R-res，按已存自然请求估计得分 +1.004pp、平均时延 +53.90ms，忽略路由开销。等平均耗时随机选择的期望为 +0.409pp。只挑图像缩得最厉害的20%请求，得分 +1.398pp，低于等比例随机期望 +1.615pp，平均额外时延反而更高。这些记录帮助确定强简单对照，策略仍需新样本实测。

追加题面路由回放。读字且带位置词的258题改选 HAWK，TextVQA 全量提高0.844pp，平均增加44.19ms。等平均耗时随机切换期望提高0.299pp，差0.545pp，父图重抽样95%区间 [0.278,0.829]。该规则只覆盖625道HAWK高分题中的61道，在ChartQA和RealWorldQA仅触发2题和1题。ChartQA 有颜色或算术词用R-res、其余用HAWK，得80.60，全部用R-res则83.16。RealWorldQA第379和736题同为“How many incoming cars?”且几何相同，两臂胜负相反，选项不同。按正确答案逐题事后挑选 R-res 或 HAWK，可达87.340/87.200/73.464，反映互补空间。使用数据集名称选固定分支可作为域标签已知的对照，题面只能提供证据需求先验，位置、可读性和额外计算收益仍需要图像。已有结果回放不含定位、额外预处理或融合成本。规则、成本与配对结果（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/res_scene_analysis/question_only_route_replay_20261120.json`）

**后续验证**。保留同一张整图缩略图，用同一框、相同输出尺寸测试原图裁剪与已缩图裁剪并放大，分辨新增源细节与重新编码/局部放大的作用。同步比较原 R-res 及约同 token 的整图升分辨率，实测所有预处理及推理耗时。框由已暴露案例的人工/AI查图提供，属于机制 oracle。完整协议与实时进度从[当前研究入口](RESEARCH_CURRENT.md)查阅。

原始证据保存在本地 `Qwen_vl/outputs/`，由 Git 忽略。主run为 `hawk_full/run_20261118`，最终分析 `analysis_20261120T013128_539811Z_2621759`，主评分 `scores.jsonl` SHA256 `145e70f7691876dadb79dac4f6c6950c1a3dabf057976e04f0fd2214bf654947`。可复算脚本与扩展统计保存在 `cpu_analysis_20261120/res_scene_analysis/`。该分析使用已暴露数据和事后题型规则，区间未多重校正。叙述的是当前实现的结果与可检验假设。
