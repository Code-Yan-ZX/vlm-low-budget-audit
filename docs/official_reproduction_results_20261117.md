# Q-Zoom与Hi-Lo有界复现结果

2026年11月17日。最后一组于北京时间16:52:20正常退出；本轮GPU工作结束，无训练或后续GPU队列。结论是：**Q-Zoom形成了可保留的强参考；Hi-Lo本地修复适配没有闭环论文表现，复现差异尚未解决。本轮没有新方法贡献，也没有足够证据立项新机制。**

## 完成范围与复现等级

按[事前协议及执行修订](official_reproduction_prereg_20261117.md)，TextVQA、DocVQA、ChartQA各96个父图／文档，每父1题，共288题、10条件、2880条自然主QA，另720次固定长度计时。每篇五条件均完整完成，不按成绩删臂或扩样。输入来自公开、此前已暴露的探索数据，不是独立确认；预留240父图未进入本轮QA或训练。不复现训练、原论文全部表格、吞吐或作者设备加速倍数。

- **Q-Zoom：官方源码、公开最终checkpoint和官方任务recipe的本地行为复现。** 使用作者版本隔离环境，torch2.4／TF4.57.1／FA2.7.3、BF16、batch1；LMU TSV与作者lmms数据版本未逐行／像素确认为完全相同，因此保留小面板评估适配边界。上游commit `ff84b1188933a75b8b49b3dc4a7c8cffdf602329`，训练checkpoint revision `75ad1edb070c04d2a4e40a93235c4a1d904eec16`。原流程是prefill门控、条件ROI编码与KV复用／回放、最终decode，不是两次完整答案生成。[论文](https://arxiv.org/abs/2604.06912)、[官方代码](https://github.com/YuHengsss/Q-Zoom)。
- **Hi-Lo：作者实现的最小因果修复与评估适配，eager、host torch2.10。** 使用作者固定TF commit和qwen-vl-utils0.0.14；独立版本解除未定义变量，并将严格未来的fusion增量置零。后一处符合声明的causal语义，但改变发布代码，不是作者确认过的等价变换。8B原生身份在keep-all／fusion-off下输入、输出、cache、首logits逐位相同；正常10%／20%分支也通过执行及重复门禁。这些不证明正常剪枝分支已精确复现论文。任务提示、greedy、图像预算与caps是登记的评估适配，FA2未资格化。见完整保真审查（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/hilo_implementation_faithfulness_20261117.md`）。上游commit `29265e3b13ef89ecfd2cbd8803f1678a2ce1bdb6`。[论文](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Hi-Lo_Prune_Look_at_What_Youll_Lose_before_Pruning_with_CVPR_2026_paper.html)、[官方代码](https://github.com/sealost/Hi-Lo_Prune)。

两个方法各与自己的原始底座比较；4B／8B及FA2／eager之间不作算法归因。以下“256／576／2304”表示像素预算工作点，**不是固定视觉K**。

## 原生质量：所有条件与所有题保留

每格96父图。Text为十票VQA分数，Doc为ANLS，Chart为官方5% relaxed accuracy，均乘100；三个不同指标不合成一个总分。

|系统／条件|TextVQA|DocVQA|ChartQA|
|---|---:|---:|---:|
|4B stock256|71.88|77.86|85.42|
|4B stock576|78.12|96.03|84.38|
|4B stock2304|81.25|96.96|84.38|
|Q-Zoom同checkpoint off576|80.31|96.29|84.38|
|Q-Zoom ROI-on576|79.48|97.94|86.46|
|8B eager stock256|77.29|83.38|85.42|
|8B eager stock576|82.29|95.71|84.38|
|8B eager stock2304|80.73|97.67|85.42|
|Hi-Lo修复适配 keep10%|52.60|56.07|44.79|
|Hi-Lo修复适配 keep20%|60.83|77.05|61.46|

Q-Zoom的Doc工作点有竞争力：相对base576为+1.916pp，配对探索bootstrap区间[+0.236,+4.390]pp，固定16token成本仅高2.2%；相对base2304，观测质量+0.984pp、固定16成本低28.0%。但后一质量差区间为[-0.581,+3.145]pp，不能称已证明无损或总体胜出。Text ROI-on低于同checkpoint off，Chart没有可靠的成本优势；不能按域择优拼一个统一结果。所有区间均为同一暴露面板的2000次父图bootstrap，未作多重比较校正，不支撑1pp非劣结论。

Hi-Lo本地版本的损失很大：keep20%相对同8B stock2304，三域分别低19.90、20.62、23.96pp；keep10%分别低28.13、41.61、40.63pp。完整输出和指标独立重算一致，不能解释成普遍空回答、评分schema错误或仅一条截断。**这是该修复适配的实际负结果与未解决的复现差异，不是原论文、FA2实现或视觉剪枝机制被否定。**

## 实际请求成本、几何与显存

单A40桌面环境，greedy、batch1。请求计时包括图像打开／处理、完整视觉编码、原图patch构造、门控／选择／融合／ROI、prefill和decode；保存／fsync、评分、溯源SHA检查在计时外。首logits不是纯decoder prefill，固定16也不是平均自然回答时延。每域计时4父图，各3重复，先逐父取median再等权平均；质量用96父图，二者不混作同一采样量。桌面竞争和小计时面板限制外推，不是服务吞吐测试。

下表为完整固定16token请求，单位ms；全部固定1、首logits、自然回答均值／中位数、实际token及峰值在30行完整CSV（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/posthoc_summary_v2/summary_tables.csv`）中。

|条件|Text|Doc|Chart|
|---|---:|---:|---:|
|4B stock256|895|986|888|
|4B stock576|953|1073|911|
|4B stock2304|1016|1524|907|
|Q-Zoom off576|981|1033|901|
|Q-Zoom ROI-on576|987|1097|973|
|8B eager stock256|905|1013|901|
|8B eager stock576|1146|1253|1055|
|8B eager stock2304|1440|4569|1050|
|Hi-Lo keep10%|1425|4344|1092|
|Hi-Lo keep20%|1500|4574|1116|

Doc压力场景的完整读数如下。首logits列来自4父图×3重复的固定16token计时，先逐父取median再平均；几何、自然请求均值和显存峰值来自96条主QA。显存为CUDA tensor allocated最大值，包含驻留模型；不是独立增量内存，也不包含桌面／驱动全部占用。

|条件|初始→最终视觉token中位数|首logits ms|自然请求均值ms|QA峰值allocated MiB|
|---|---:|---:|---:|---:|
|4B stock256|252→252|260|524|8550|
|4B stock576|567→567|338|588|8646|
|4B stock2304|2268→2268|823|1029|9080|
|Q-Zoom off576|567→567|311|578|9803|
|Q-Zoom ROI-on576|567→567|377|626|10058|
|8B eager stock256|252→252|309|565|16936|
|8B eager stock576|567→567|530|796|17624|
|8B eager stock2304|2268→2268|3760|3854|29994|
|Hi-Lo keep10%|2268→227|3638|3686|30020|
|Hi-Lo keep20%|2268→454|3847|3849|30020|

Q-Zoom的最终token中位数会掩盖条件开销：普通QA实际ROI触发为Text20/96、Doc35/96、Chart23/96；Doc平均视觉数558.29→665.66。同一固定首图的两次cap8强制阈值阳性控制仅用于证明ROI插入和cache解码可执行；恢复官方阈值后原输出逐token一致，主QA未使用强制阈值。该控制不计正常路由效果。

Chart的576／2304有90/96题初始视觉token相同，两个4B底座臂答案全部相同；不能从臂名称宣称四倍token无收益。Hi-Lo降低的是剪枝后的decoder视觉数，完整encoder仍支付原分辨率成本。本地请求峰值和时延没有随K同比下降；本轮没有分离profiling，不把抵消归因给某个具体模块。reserved峰值另存CSV，但受之前arm的allocator缓存影响，不能因果解释为显存节省。

自然输出长度可能随答案内容改变，因此自然耗时与固定长度成本同时保留。5条确认截断均保留主分母：四个Q-Zoom非ROI条件的同一Chart比值题、Hi-Lo keep10%的一条Doc长回答。它们不能解释Hi-Lo多域大降。

!逐域质量与完整固定16token请求成本（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/posthoc_summary_v2/quality_vs_fixed16.png`）

## 原回答与图像改变了哪些解释

全部变化案例已保存，以下只作事后说明，不用于选择新推理样本或改分。图像核对是非盲AI检查，不是人工金标或独立确认。

- Doc61505：Q-Zoom回答“FAIR WAY”，高预算底座回答完整公司名“FAIRWAY RENT-A-CAR SYSTEM OF HAWAII”，ANLS分别0.875和0。原图的租车广告确实包含完整名称；这一题贡献了相对高预算底座的大部分指标增益，不能称视觉修复。
- Doc50788：票面fare200.00、tax16.00、total216.00；base576／同checkpoint off答300.00，ROI-on／base2304答200.00。这是有实际数字纠正的正例，但on/off的system prompt等差异仍阻止ROI单独因果归因。错误300.00仍得ANLS0.833，说明不能只看平均编辑距离分数。
- Text34840：原图可见“007”，ROI-on答“casino royale”、off答“007”。图上没有可直接确认的具体电影名；命名粒度与无依据推断混杂，既不直接判纯视觉损伤，也不把casino royale认作已验证别名。
- Hi-Lo Text35087：图中盒子可见PlayStation2，keep10%答Wii；Doc15233的CURRENTYEAR福利费用为50029，keep10%取了上一年的破折号，keep20%答12096。这些不是单纯标点差异。另有正确纠正及仅单位粒度改变指标的案例，全部保留，不能挑几个失败证明通用机制。

原始例证及来源行见Q-Zoom独立审计（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/qzoom_trained_independent_audit_v1.json`）、Q-Zoom图像检查（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/qualitative_visual_check_v2.json`）、Hi-Lo案例核对（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/hilo_case_interpretation_cpu_v1.json`）。

## 可靠性、失败与总账

最终analysis_v4（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/analysis_v4/report.md`）为complete，四组均有已通过门禁。另一份独立CPU审计（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/independent_final_v1/independent_final_audit.json`）直接抽取官方metric函数，重算全部2880评分、720计时，核1440条Hi-Lo实际keep几何、576条Q-Zoom routing；无差异或缺失。Hi-Lo剪枝与stock2304的prompt、原图尺寸、grid、初始N、输入长度、cap及预算逐条一致，无已证实的评分或harness接线错误；但keep-all／fusion-off身份不证明正常剪枝／融合的全部语义忠实。因果修复、后端、评估适配及发布代码与论文的一致性仍是未排除的解释。

主面板后的有界源码审查（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/hilo_postrun_discrepancy_review_v1.md`）进一步发现：固定TF的FA2无padding路径可返回None mask，而官方active fusion仅在mask非None时加入causal subset mask。因而eager与作者FA2的融合可见边／归一化尚无质量等价证据，**不能把后端偏差只当速度差异**。这属于复现资格缺口，不是已定位的降分原因；本轮不据成绩继续改核心语义。

|方法|主QA|有效计时|门禁含身份|普通／恢复warmup|post-load秒／上限|模型加载秒，另列|
|---|---:|---:|---:|---:|---:|---:|
|Q-Zoom|1440|360|23|10／3|968.608／7200|164.767|
|Hi-Lo|1440|360|24|10／0|2418.768／7200|165.431|

Q-Zoom首次执行因ASCII落盘失败停止，19条timing已保存，另1次已完成计算但原输出丢失。后版只修UTF-8并恢复未完成请求，旧源／失败保留；该失落调用计实际计算，不计有效结果。trained首次门禁未触发ROI而停止，后按事前追加的固定输入阳性控制覆盖分支，未更改主评测阈值。以上停止时间、重载、门禁和额外warmup均进总账：Q-Zoom实际1837次生成（其中1次失落），Hi-Lo1834次；共3671次计算、3670条耐久生成。下载两份4B权重另耗674.10秒，已有8B权重未重新下载；安装与CPU资格记录另存setup目录。

独立冻结与预算账本（本地归档,未入库:`Qwen_vl/outputs/official_reproduction/run_20261117/audits/closeout_v1/ledger.md`）核源码／导航快照、模型stat及已声明metadata SHA、288张原图、事件键集合和累计预算，0项异常。没有声称重新哈希所有模型二进制或冻结整个依赖环境。AGENTS及历史handoff字节与本轮开始时相同。全部原始源、权重、失败、输出与分析版本保留；推理结束后GPU compute查询为空。

## 决策：保留什么，停止什么

1. **保留Q-Zoom作为强参考。** Doc的质量—实际成本点值得保留；今后不能仅胜低分辨率弱基线或仅报告token比例。Text、Chart及命名粒度边界一并保留，不能宣称统一无损优势。
2. **停止扩跑本轮Hi-Lo eager工作点。** 质量和成本都不支持继续扩样或调参。状态是未解决的复现差异；若未来继续该论文，应先单独解决作者环境／后端／语义等价的资格，不能把当前结果当原方法科学负结论。本轮不继续修复链、不排新GPU。
3. **不立项新方法。** 当前可靠新增是可运行强参考、实现边界和完整损益账本。几个真实字段错误尚未排除token选择、融合、读出及实现解释，不能直接变成新机制；命名或单位评分差异也不是压缩方法贡献。旧尺度交叉探针、训练、旧队列和新候选均未因此获得执行资格。

只有在复现语义可靠、真实内容损失与指标误差分开、最近邻未覆盖，而且存在能用完整成本证伪的廉价假设时，才提出下一笔有界计算；当前证据不满足这些条件，不按剩余预算自动续跑。
