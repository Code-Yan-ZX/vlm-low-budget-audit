# Research20 后续鉴别结果与停止决定（2026-11-16）

**原 20 项冻结首轮已完整完成；本文件记录另外实施的鉴别实验。当前仍没有已成立的原创方法或可靠的端到端精度—成本优势。** 完成 20 项实测不等于提出 20 个原创方法：E09/E13 已降为已有框架参考，E19 是工作负载参考，E20 是来源干预诊断；R21 是独立编号的窄研究问题，不能追溯替换 E13 成绩。第二个有充分依据的替代方向仍未成立，不能用原方向消融补数。

原轮完成 screen 9024、bundle 372、MQ 468、正式 timing 2700、warmup 50，共 12614 条计划记录；其中 12134 次新增执行、384 条严格匹配历史导入、96 条同路径 alias。原轮的完整 20 项质量、真实成本、修复/破坏及新颖性定位见[首轮完整报告](research20_round1_results_20261116.md)。以下实验不覆盖原记录，也不计入原轮完成数。所有输入仍是曝光探索数据或原有 dev；确认集 240 父图没有启用。

本版只整理已存在的小汇总、门禁和独立解释，不运行新的统计、SQL 扫描或模型计算。E03 已于本版写作期间完成无其他GPU任务的正式计时及独立审查；下文据完整报告与独立门禁补入结果。主机CPU仍有后台负载，不声称CPU完全独占。

## 实际完成的后续工作

|后续|实际完成|独立单位及角色|当前决定|
|---|---|---|---|
|E15 v1/v2|v1 两图 trace、第一图 components，第二图 clone OOM；v2 两图全部 components/trace 完成|2 个 TextVQA 父图，已知失败 + 固定 dev；局部算术诊断|复制故障已修复；全模型干预尚未修复，不扩质量/训练规模|
|E17|3 个固定 Doc bundle 的自然轨迹，21312 head-step，其中 20448 eligible|3 个父页；exact TopK 身份与证书机会诊断|停止当前精确整集复用原型；不是否定所有动态检索|
|E20|108 格自然生成 + 36 fresh 角点参考；另核对 12 个历史 bundle 角点；63 次 prefill|主三域 dev 6 父图 + Doc bundle 3 父页，分面板|完成来源/支持数量定位；保留诊断身份，不列部署方法|
|R21|7 次 native pilot；3 父图 QKV 捕获；120 个固定 query-operator 结果，每个 4 联合抽样律 ×512 次 MC|输入校准 48 query、真实未来 12 query，两个算子模式；独立父图仅 3|当前规格停止；216 screen +36 bundle +252 正式 timing 均未执行|
|E03|192 screen +24 pilot +90 fresh timing +5 warmup，共311新增调用；1152严格历史reference|96 个曝光父图；固定两臂鉴别，不是新方向|完整报告与独审通过；当前不支持rank-one独特收益，不扩训练|

上表不同“条数”不能相加为样本量。component、head-step、query、MC 重复、同图多问和 12 个来源格都不是独立图片。E15 v1/v2 也不是重复获得两套独立证据。

## E15：数值执行差存在，但冻结视觉干预仍没有正常质量

E15 的 control 仍冻结 DeepStack 后的视觉 hidden：它先计算完整层，再恢复视觉行；method 只计算文本 query/MLP。两者都不是原生完整模型。v2 修复的是诊断模块复制方式，采用 fresh native 单层 meta 构造、独立 CPU 原存储 dtype 快照、strict state load 与逐字节验证、目标 FP32 转换验证，不再 deepcopy 带运行时引用的模块。两图连续完成；每次 CUDA allocated 增量均为一个 FP32 层的 771,785,728 bytes，原 BF16 层/CPU staging 各 385,892,864 bytes。时点驻留量不是运行峰值。

v1 第一图全部 component 数值与 v2 相同，两图 shared-token trace 也完全相同。第二图 v1 缺 components，不能声称该部分也已复核。v1 的 OOM 和 stale `running/1` 状态保留，失败记录而不是该旧状态决定其性质。

|输入|control / method 自然输出|Layer 3 完整文本路径 rel.RMSE：默认 BF16 → math BF16 → math FP32|
|---|---|---|
|TextVQA 3813|`volume 3` / `unanswerable`|1.6687e−3 →1.5444e−3 →4.3373e−7|
|TextVQA 3960|`james hollis` / `james hollis`|1.0838e−3 →0 →4.6662e−7|

3813 的首步 logit 最大差 .5、control margin .125，首 token 改变；强制共享 control token 后，EOS 前其余 argmax 相同。两图正确答案分别是 `look`、`vikram seth`，所以两种冻结干预都答错；第二图路径一致不能充当质量阳性对照。16 步 trace 包含自然 EOS 后的强制续写，不把这些步当自然回答失误。

同 QKV、不同 query 布局的 attention 差在 math SDPA 下消失；3813 的 MLP 形状差仍存在，3960 则局部逐字节一致。各条件 native/manual full null 均通过。单层 FP32 约降低默认 BF16 完整文本路径误差 2300–3800 倍，支持“执行形状/backend/精度是实际局部差异来源”，但没有证明所有端到端差异都由舍入造成。该 FP32 仅转换已捕获的 BF16 输入/权重，既非原始 FP32 参数，也非全模型 FP32 自然生成。需把冻结本身的质量代价与执行改形状的数值身份问题分开；本轮不投入大训练或宣称加速成功。

证据：执行协议（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e15_v2/protocol.json`）、v1 失败原始目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e15_v1`）、v2 原始目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e15_v2`）、修复与 CPU 独审（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e15_clone_fix_v2_cpu_review_20261116.json`）、独立数值/成本解读（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e15_diagnostic_results_20261116T0752Z/interpretation.md`）。

## E17：零命中不只是证书保守，实际精确集合也全部改变

预设前三个 Doc bundle 自然输出与冻结 dynamic reference 逐 token 一致。74 次 decode forward 对应 21312 head-step；排除每图每层/头的首次 mandatory scan 864 次后，20448 个 eligible 测量中，实际 TopK 集合相同、证书成立、去 roundoff 条件成立、observed-drift oracle 条件成立均为 0。没有 boundary tie 或 unsafe 事件。shadow anchor 每步更新，所以此批与相邻 query 参考同为 age1；不能把两个参考重复计证据。

TopK Jaccard 中位 .580，256 槽中位仍需替换 68 槽；全部 old-set 当前 separation margin 为负。bound 确实松，movement bound/实际最大 logit 漂移中位约6.31，但 roundoff 仅占总 bound 中位 .0056%。因此只收紧当前精确稳定证书，不能让这三条已改变集合的轨迹合法跳过整集重选。停止当前 exact-whole-set reuse 的后续投入有直接机制依据，不再把零命中单独归因浮点保护过于保守。

仍不能推广为“所有 query 都不稳定”“部分复用没有机会”或“动态检索失败”。部分交集不代表 attention 输出误差可接受；若改变为近似/部分更新，需要新的质量—成本问题和查新，不是换个阈值即可算新方向。20448 是三父图内重复测量，不是 20448 个确认样本。

证据：预设诊断方案（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/systems_audit_v1/E17_diagnostic_plan.md`）、[执行/数值说明](../Qwen_vl/scripts/research20_followups/E17_README.md)、完整汇总与 raw SHA（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e17_v1/activities/1794813985873562489/summary.json`）、逐 head 原始目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e17_v1/parents`）、独立集合/界分析（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/final_cpu_trigger_v1/interpretation_v1/e17_diagnostic_independent.json`）。

## E20：视觉支持和来源相互作用，不能统一解释为文本污染

固定 L（首 logits 来源 D/C）、T（全部非视觉 prefix/question KV 来源 D/C）、V（dense 全1024 `DN`、dense 固定256 `DK`、compressed 同原位置256 `CK`）构成12格。6个主域 dev cap128、3个固定 Doc bundle cap256，分别分析。108格输入/位置/DS/物理长度一致；36 fresh 角点逐 token 通过；12历史角点 raw SHA、tokens、score通过；冻结源文件与保存副本一致。8/9父图 D/C 首 argmax 相同，其48对 L 别名自然序列均相同。原始 source KV未保存，CPU审计不能重新逐元素推导所有混合格；native四角门禁与CPU拼接测试只是实施依据。

|面板 / T|DN 全支持|DK 同dense固定256|CK 同位置compressed256|
|---|---:|---:|---:|
|主6图，L_D/T_D|100.000%|91.111%|96.667%|
|主6图，L_C/T_C|83.333%|80.000%|80.000%|
|bundle3图，T_D，两种L相同|100.000%|66.667%|58.486%|
|bundle3图，T_C，两种L相同|100.000%|66.667%|66.486%|

主域4/6图12格完全相同。Doc4782只在DN保留 `herdman electric co.` 的公司后缀，其余均省略 `co.`。所有非零L/T效应集中在Info68280：正确 `11%` 可变为 `10%`、`21%`、`20%`或省略`%`；ANLS部分分混合了数字错误与格式变化。主域分数为三域等权，不能把部分分的增幅直接称事实正确率提升。

bundle三图首 token 都是编号`1`，L全为别名，未识别首logit作用。固定K下，DK对rtdv/zhhd两页修复了CK错误的实体/收件人，但在jyxf的全部T/L组合都产生 `William L. L. L...` 直到cap256，score为0；该图DN全部正常回答。DK−CK因此是2修复/1破坏，T_D条件平均+8.181pp、T_C仅+.181pp。DN−DK的+33.333pp全部来自jyxf一图。T_D−T_C在CK反而−8pp，仅为同一图丢掉`M.D.`导致的降分，DN/DK下为零。

更直接的混杂是：6个短dev源D/C的prefix K/V全36层都非bitwise（虽因果输入相同），而三个bundle的prefix全36层一致；后者的T差主要局限question suffix。故短dev的T效应尤其不能全部称为语义文本污染。DK/CK固定数量与位置但改变表征历史；DN/DK同时改变dense可见支持和数量，不是纯硬件容量效应。混合cache不一定对应自然状态，不能计算自然因果中介比例。

每面板20个预设contrast采用共同父图bootstrap；同时中心化带半宽main16.667pp、bundle33.333pp。样本只有6/3父图，全部为探索不确定性描述，不作显著性、独立确认或部署收益声明。停止把graft当候选高效方案；保留“同K的表征历史为何有相反影响/何时诱发闭环重复”的窄诊断问题。

证据：原计划与扩展原因（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e20_factorial_spec_v2_20261116.md`）、原始12格/参考/资源（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e20_v1`）、全部12格及20预设对比/面板（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e20_factorial_results_20261116T0746Z/analysis.md`）、独立门禁重算（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e20_factorial_results_20261116T0746Z/independent_integrity.json`）、逐父图解释与替代解释（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e20_factorial_results_20261116T0746Z/interpretation.md`）。

## R21：在输入校准的真实完整输出算子上已无净信号，停止本规格

R21保持各KV组的完整抽样边际、proposal、draw数、HH校正不变，只改变跨组联合抽样分布，试图在完整`W_o`之后主动产生负交叉协方差。固定QKV下IID的cross-covariance总体期望本来为0，不能描述成修复IID固有正相关。普通antithetic sampling本身不是创新；此处是尚待验证的post-Wo问题，不宣称通过接口即有方法贡献。

7次单图native pilot只检查接口/同seed身份和粗成本，不是质量初筛。固定查询诊断覆盖3父图、层7/28：输入每层8个probe，共48个校准query；真实未来Doc每层步1/2/4、Info1/2、Text1，共12个query；exact-ratio与BF16-log-bias两种模式生成120个结果文件。未补造EOS后查询。每文件4种joint-law、512次MC；各query/模式共享同parent/layer的样本counts，不能将query当独立MC。

**停止理由首先发生在输入校准上，而不只是未来迁移。** rank8/128CDF网格/ratio一阶代理预测的负cross项量级约为实际输入IID MSE的3.9%–6.1%，但真实完整`W_o`的输入误差cross项在6个parent×layer组中4组符号相反，净MSE收益没有兑现。父图相对效应等权平均，geometry相对IID的输入层7/28变化为+0.171%/−0.233%，未来为−0.796%/+.042%；相对random-shift输入为+.124%/−.314%，未来−1.519%/+.332%。没有理由只挑有利层或单图。

12个parent×layer×phase分层的配对MC均值差近似95%区间对IID/random均跨零。区间只反映固定query下的抽样不确定性，不是图片总体CI；个别逐query有利区间未经多重比较校正，不能据此晋级。显式ratio读出与dense误差/分解门禁通过，未见应先归为实现错误的明显证据。

输入代理失真可能来自rank8 sketch择优偏差、CDF网格、ratio线性化、固定相邻配对或可耦合空间不足，当前结果无法逐一归因。BF16-log-bias扰动未改变60个状态对照的相对效应方向，但它没有复现全部native BF16 QK/softmax/AV算术。未来query来自dense轨迹，不是压缩闭环状态。

单图pilot中geometry generation-ready962.4ms、IID-fast903.6ms，selector179.1/119.7ms；含后审计等wall1065.1/992.9ms，一次投影setup118.5ms/常驻4,718,592bytes。没有重复block，首个IID有冷启动，不构成速度排行榜；但当前代理无净收益而规划有实测开销，足以停止本规格。原计划216 screen、36 bundle、252正式timing全部未执行，不计完成。后续若重开应先区分代理失真与真实机会不足；改rank/grid/配对只能是同方向鉴别，不能充新方向。

证据：v2规格/数学边界（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/r21_v2_spec_20261116.md`）、独立审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/r21_independent_review_20261116T0530Z/review.md`）、native pilot（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/r21_v1`）、dense捕获（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/r21_queries_v1`）、120个算子原始结果（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/r21_fixed_queries_v2`）、独立分层/停止报告（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/r21_fixed_query_interpretation_v1/report.md`）。

## E03：简单细分仍能解释收益，新臂没有精度—成本优势

完整 `e03_v2` 报告为 `COMPLETE_EXPLORATORY`：24 pilot、192 screen、90 fresh timing 均齐；1152 条历史质量参考通过严格协议匹配，5次warmup计资源，合计311新增调用。报告无identity failure、quality/timing invalid、污染尝试；14项CPU gate通过。独立系统审查已逐项核对1152条reference的payload/token/text/score/keep身份、192条新QA的keep与原candidate一致、737个当前冻结文件及对应737个snapshot source一致，以及90条fresh timing均无其他GPU任务；门禁通过。本节依据这些完成汇总，不重新运行统计。

这次固定原128粗空间簇、48通道sketch/4次power-PC、原PC极值接收位置以及总256输出，只改变每粗簇的两个内容代表：PC投影稳定半分、空间轴稳定半分。奇数簇重新居中保持粗均值，不能称精确子簇均值；各流payload分别计算。残差幅度与PC rank-one不同，空间半分也没有采用完整细空间方法的接收几何。

|臂|主三域质量%|对原candidate Δpp [95%探索CI]|主域修复/破坏|fresh固定16均值ms|selector均值ms|
|---|---:|---|---:|---:|---:|
|PC halves|63.898|−2.140 [−14.315,10.011]|10/9|1475.16|513.60|
|spatial halves|69.848|+3.809 [−10.190,17.366]|10/10|1587.77|618.46|
|原rank-one candidate|66.038|参考|—|1160.29|193.03|
|普通更细空间聚合|70.478|参考|—|988.96|7.73|
|R-res|72.222|参考|—|808.34|1.30|

主质量是Doc/Text/Info等域macro，side分开；同父图配对bootstrap，区间未作批量比较校正，仍属曝光探索。10/9或10/10的逐图损益不是稳定一致修复。空间半分点估计高于原candidate，但普通细空间均值和R-res仍更强；PC半分没有改善原candidate。PC半分相对原candidate在Doc +11.00pp、Info −20.55pp、Text +3.125pp，Chart −25pp；空间半分在Doc +13.93pp、Info −3.125pp、Text +.625pp，AI2D/Chart各−12.5pp。Doc改善没有稳定迁移到Info/图表任务。连同原candidate仅胜复制mean的事实，当前证据不支持rank-one方向具有独特的质量收益。

成本是3个固定dev输入×3block的fresh请求，含预处理、视觉、选择、prefill、decode及原型审计复制；不是由质量缓存计时推算。本表使用九请求算术均值，与原20表每域block中位数再平均的口径不同，不无说明直接拼接旧表。新两臂主要增加selector开销，固定16分别比原candidate更慢，且质量低于更简单空间聚合/R-res。自然cap128均值分别为PC1031.87、spatial-half1157.56、原candidate704.84、fine-spatial534.83、R-res362.18ms，但不同答案长度/质量使其不能替代固定工作量比较。以上只是当前原型，不是复杂度下界。正式期host日志30个采样的CPU利用率中位6.07%、最大25.33%，出现15%–25%脉冲，因此不能说CPU完全独占或持续约5%；保留后台主机负载局限，不用这些计时证明微小加速。当前成本差较大且质量未胜简单对照，不为该负方向再重复90次调用。

本轮的实际决定是不扩训练或大规模预算搜索。空间分组、幅度收缩、接收几何仍是竞争解释；若未来有新依据，应冻结一次能分辨它们的鉴别，不把新阈值/分组消融另计方向。实验完整不等于机制已独立确认。

证据：固定spec（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e03_subcluster_spec_20261116T0705Z.md`）、runner/统计协议（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e03_runner_protocol_20261116T0720Z.md`）、原始v2目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e03_v2`）、完整结果表（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e03_v2/reports/final_v1/report.md`）、机器可读质量/成本/资源（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e03_v2/reports/final_v1/report.json`）、全部配对原预测（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e03_v2/reports/final_v1/paired_changes.jsonl`）、独立最终审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e03_independent_final_v1/interpretation.md`）及逐项验证（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/e03_independent_final_v1/audit.json`）。早期v1测试失败与修正留在旧目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/e03_v1`），不覆盖失败。独审reader最初把warmup block假定为−1，随后按真实block0修正；这是读取假设修正，不是原生实验failure。

## 已测研究资源与账本边界

|后续进程|完成/失败状态|model-load 秒|inclusive process wall 秒|其它独立口径|
|---|---|---:|---:|---|
|E15 v1|第二图OOM，保留部分结果|36.407|44.444|失败成本保留，不作机制否决|
|E15 v2|2图完成|23.304|31.489|两图诊断4.437/3.604s；clone .563/.534s已包含|
|E17|3图完成|24.198|61.962|父图wall合计37.377s，其中observer26.037s已包含|
|E20|9图/144唯一生成事件完成|25.903|160.269|compute134.366s；63prefill；completed components126.610s已包含|
|R21 native pilot|7/7完成|25.681|34.984|单图接口/粗成本，不是正式timing|
|R21 dense query collector|3/3完成|22.816|26.408|含setup与存储，不是部署成本|
|R21固定query评估|120/120完成|不适用|228.187 CPU runner秒|2 CPU线程；不是GPU时长或120次QA|
|E03 v2 pilot/screen/timing|全部311新增调用完成|24.348 /25.138 /26.146|45.757 /238.752 /138.721|三进程合计423.230s；前置preflight另列，manager145.151s与timing重叠不另加|

加载、父图wall、component、clone/observer都是嵌套口径，不能重复相加。E20共享两套source后复用12格，诊断wall不能当fresh请求延迟；R21临时算子评估与native推理也是不同成本。E03初始独占等待、source/reference preflight位于上述进程时钟之外；报告CPU gate测试用时.126s，不把它当全部preflight耗时。以上原型计时不证明最优实现复杂度下界。E15两次尝试合计75.933秒研究process wall，失败没有被删除；这也不增加独立样本数。原20的全局资源仍按原资源账本（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/resource_ledger/1794813845857812798/ledger.md`）单独统计，不把followup重复并入原正式结果。

## 对下一轮问题的有限依据

- E20在固定K/位置下既修复实体又诱发循环，支持研究表征历史与可见支持的相容性；目前没有廉价算子、原创边界或成本优势，不能直接立为新方法。
- E15及E20的同因果prefix数值差提示：剪枝/跳算原生身份门禁应明确backend、形状和EOS语义。它首先是可信实验载体问题，不是现成创新点。
- E17部分交集较大但整集从不相同，说明“精确不变”与“有用的近似复用”必须分开；是否值得研究后者还需输出误差、实际访问成本和已有动态检索方法对照。
- R21输入代理与真实完整输出不一致，提示先检验优化目标是否忠实，再投下游QA。当前停止有资源依据，不能推广成所有联合抽样不成立；也不因简单改超参就另计一个方向。

这些是证据导出的待鉴别问题，不是已批准的四个新方向。只有问题、实质差异、正常质量对照和真实成本同时有据，才值得下一阶段训练、多预算、多seed或跨底座投入。

## 继续开放方法空间后的有界查新

在本轮实测之后，又审查了七个具体提案：闭环稀疏轨迹蒸馏、嵌套多预算视觉表示、保全K而压缩V并在聚合后解码、生成文本KV断循环、JPEG压缩域直接输入、把视觉信息编入临时参数，以及跨相似图片的近似视觉cache复用。它们并非全是原20的配置消融；若干确实改变作用轴，但各自已有强直接先例，当前也没有额外的独立方法贡献。七项均未取得新候选资格，没有新增GPU、训练或确认集访问，不计R22，更不计已完成首轮实验。

完整八字段卡片、实际原文阅读范围、未执行的最小鉴别与正常学习对照分别保存在训练/表示两卡（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/evidence_problem_cards_20261116T080811Z.md`）、算子/循环两卡（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/next_round_systems_bounded_review_20261116/review.txt`）、输入域/参数域两卡（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/open_space_axis_review_20261116_v1.md`）和跨图cache审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/cross_image_cache_bounded_review_1794816279775823666.json`）。例如Pass@K只可诊断固定稀疏上下文的可答性，不能把答案择中当部署分数；这些书面诊断也尚未运行。

最终交叉审查v2（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/open_space_cross_review_20261116_v2.md`）逐项核定了七卡的直接覆盖、强近邻、只读摘要和仍未识别的本地因果问题，并保存八个来源文件SHA。其结论同为合格0、额外训练/QA/GPU为0；旧v1消息范围快照保留。已有正常训练载体可作为未来对照，不因其适合复现而赋予新方法资格。

合格为0只针对这七个当前构想，不表示整个方法空间穷尽。原20的全覆盖实测已经完成，但“补齐具有充分独立依据的替代方向”和“找到可投稿方法”的总目标仍未完成。下一轮应提出新的、能被实验区分的具体问题；不能因已有工作覆盖就只替换名词、监督信号或预算配置。

之后实际完成了[第二轮机制诊断](research20_round2_diagnostics_20261116.md)：576条旧尺度记录语义审计、36次投影次序自然生成、3条原生观察轨迹及6份固定QKV分解。投影新臂没有修复；可见prefix内容有固定状态误差信号而count-only全部变差。它们仍不是新方法或确认结果，详情、失败资源及全样本边界见新报告；本文件原五组结果不回写。
