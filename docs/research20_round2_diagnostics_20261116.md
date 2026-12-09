# Research20 第二轮机制诊断（2026-11-16）

原20项均已完成首轮，完整质量、成本和逐样本损益见[原轮报告](research20_round1_results_20261116.md)，五组后续鉴别见[后续报告](research20_followup_results_20261116.md)。本轮继续处理这些结果留下的竞争解释，不把新增诊断充作新方法或替代候选。目前没有成立的原创方法或可靠精度—成本优势。

本文件是会随实际执行更新的研究索引；原始冻结协议、失败、逐条预测及完成产物均保留。所有输入仍是曝光探索图或原dev，240张确认父图未使用。下面明确区分完成、失败和待执行。

## 已完成：原生尺度差异的证据性质

只读复核4原生尺度×96父图以及两个K256参考×96，共576条原始记录，所有文本、token、分数、评分细节、图身份和截断标志一致。CPU统计核心wall .951秒；人工式图像审阅、查阅文献和撰稿没有精确计时，不能把它说成整个审计的成本。

dense896相对完整模型在主三域48图为+6.019pp，域内配对父图bootstrap探索性95%区间[−.231,+12.500]，3图增分、1图降分。两个正贡献分别是同封面可见标题层级、问题问gender而金标为Gen Y；不能把它们直接判作视觉事实修复。另一个正贡献是Info68340显示数值的关系比较，负贡献是Doc35587的单字符OCR损伤。两处语义歧义贡献约69%的净增幅，这是原分贡献分解，不是删除题目后的新分数。

这个结果支持保留dense896强参考；不支持其普遍优于full、下采样具有去噪机制，或训练一个针对这几图的路由器。原官方分数、歧义、所有变化样本均保留，不重新标金标。图中可见内容也不是模型在各重采样输入中已经读懂的证据。

证据：独立解释与完整分层（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_evidence_20261116_v1/interpretation.md`）、全部父图CSV（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_evidence_20261116_v1/all_parents.csv`）、全部变化例（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_evidence_20261116_v1/all_changed_cases.md`）。

## 已完成：因果可见支持的几何与合成门禁

复用原uniform receivers及最近空间分组，在32×32完整网格上检查receiver对应源query的支持。K256有255/256个receiver的聚合可见支持与原生源行可见支持不完全一致；每query平均缺少.9102个已可见源行、混入17.2852个较后源行。按原可见行数归一化的失配为3.5503%，随K64/128/512/1024分别约9.93%/5.86%/1.41%/0变化。这是几何计数，不是注意力加权错误或质量收益。

QK=0、V随源位置变化的合成例中，unit/whole-count/prefix-count-whole的MSE分别为.004605/.004756/.004622；仅修正count没有胜过unit，不能把几何发现直接当改进。连续源段且以段末为receiver的对照满足count精确身份，K=N也通过全身份。CPU42.797秒，0模型调用。

问题是LLM源序列行的可见性，不是输入图像或答案泄漏：完整图像已知，ViT本身双向。可见数量与聚合内容需要分开测试；query可见prefix均值仍是均值key softmax近似，可能更差，不能称误差上界。

证据：几何/合成结果（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/causal_support_v1/result.json`）、原生固定QKV鉴别规格（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_causal_support_v1/spec.md`）。

## 投影次序诊断：36/36完成，新次序无修复

固定完整ViT、同一个空间分组A、256个receiver及源位置，共同干预主视觉与三个DeepStack流，对比`A F(z)`、`F(Az)`、`MLP(A LN(z))`，并保留full、R-res、原生投影后anchor gather。主merger与DeepStack的LN轴分别保留原定义，四个子槽不混淆。目标是分辨归一化/非线性与空间均值的次序效应；四流一起改，不能归因到单流。

10项CPU门禁通过，包括完整形状重建、原i02空间payload身份、常量与线性null、四流独立性、hook清理和落盘。第一版真实启动在模型加载后被lazy Python依赖门禁拦下，0/36 QA。失败process54.268秒，其中加载54.075秒、post-load .193秒；这笔成本保留。原源代码、snapshot和失败均不覆盖，修复使用独立v2源与目录。

v2保留同一算子，改成独立initial/loaded双冻结；14项CPU门禁及独审通过。固定6张原dev×6臂共36次真实自然生成全部完成，198个操作事件无缺失。主质量是三域各两图的官方分数等权，ANLS部分分不等于事实正确率：

|臂|视觉token|官方分数%|相对post-MLP修复/破坏父图|
|---|---:|---:|---:|
|full|1024|100.000|1/0|
|R-res|256|100.000|1/0|
|post-MLP `A F(z)`|256|83.333|参考|
|pre-LN `F(Az)`|256|58.333|0/2|
|post-LN `MLP(A LN(z))`|256|77.778|0/1|
|native anchor gather|256|61.111|0/2|

原两图Text均被post-MLP正常回答；pre-LN在Doc3414把`buffalo inn`变为`buffalo restaurant`，在Info68464把正确`57%`变为`60%`。post-LN将后者变为`54%`，虽获得2/3 ANLS仍是数值错误；anchor给`50%`同样获2/3部分分。Info68280所有四个高清K256干预都错，分别输出`50%/6%/45%/8%`，full/R-res均为`11%`。不能把数字串部分分当事实修复，也不能把这6张曝光图当总体性能估计。

v2 process143.213秒，其中load23.599秒、post-load119.613秒。每操作时钟还包含操作后的双freeze完整性检查，部分检查在时钟外；因此category里的merger/normalization/generation时间是带审计的诊断事件，不是纯算子或纯生成时间，不估扣审计成本。当前决定是停止这一规格的前置聚合质量扩展；固定A之下只换LN/MLP次序未出现值得扩大QA或训练的信号，不等于证明所有学习式投影压缩不可行。

计算核算中，四merger由1024行减到256行最多省246.424GFLOP，只占建模高清视觉矩阵计算4.2502%；剩余视觉计算仍约为R-res的5.25倍。当前实现还执行完整视觉和辅助重建，因此既不是上述理想执行，也没有新的端到端延迟测量。DeCo等已有前投影聚合先例，本轮不因次序消融宣称新方法。

协议与CPU门禁：审计目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_systems_20261116_v1`）。失败成本：merger_v1资源（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/merger_v1/resource_summary.json`）。

完整36条预测及评分复算：逐父图报告（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_systems_20261116_v1/merger_v2_analysis_v1/report.txt`）、独立解释和停止决定（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_systems_20261116_v1/merger_v2_interpretation_v1/interpretation.txt`）。主流pre-LN/post-MLP范数比.269–.377，post-LN为.928–.953；DS范数接近不排除方向改变或注入失配。范数相关尚不能证明缩放可救QA，若以后测也只属病理鉴别而非新方向。

## 原生固定QKV分解：6/6完成，支持内容效应而非count修补

采集器7项CPU fixtures及独立静态审查通过；固定原screen第一张Doc/Text/Info、层0和7，实际完成3条完整自然轨迹、6份捕获。每层保留全部视觉query及末8个prompt text query，完整原cache、位置、原post-o_proj输出和独立共享W_o。Q按原公式及完整hidden矩阵形状重算后切片，不能称直接截获原SDPA内部Q。

独立产物审计通过：原full token/text、EOS forward8/1/3、原位置/完整KV/DS/共享W_o/全部artifact SHA一致；1073个loaded源及其snapshot通过。当前CPU依赖654个全在loaded冻结内，这不能追溯证明原GPU推理期间没有额外lazy import。采集process33.084秒，含load25.057秒、W_o复制.504秒、累计父图工作4.186秒；六capture共127,953,214 bytes，两共享W_o共67,112,540 bytes。审计CPU1.822秒，0新模型调用。

预设5种近似包含unit baseline及mass/mask×whole/prefix-payload四格；空间与连续段布局用相同64个源query，加相同末8个文本query。后者的源query不一定是连续布局将保留的query，因此不比较绝对误差来推断布局生成质量。报告pre/post-W_o误差、完整FP64与原生BF16差及所有单query值；不扣除估计数值噪声。suffix文本的四count模式应完全别名。

采集累计parent work上限120秒，实际4.186秒；CPU评估上限300秒、2线程，实际6/6份完成，评估28.085秒、含provenance与汇总process28.807秒，0GPU调用。每份capture结果独立落盘，共864个query×layout原始行、24个父图×层×布局×阶段面板；独立图片只有3张。模型加载、hook、复制、存储、失败、CPU算子评估均为研究成本；这些时钟不构成压缩方法的部署成本。

空间分组下，固定whole-payload只改prefix-count在六个父图×层视觉面板全部变差：层0的post-W_o平方误差增加1.63%–4.84%，层7增加5.05%–6.97%。保留physical count改用prefix-payload则降低72.8%–77.2%和30.3%–31.7%；两者一起降低75.3%–81.7%和35.9%–40.4%。各范围都保留三父图，不是最好seed；它们是相对该面板physical-count-whole的平方误差变化，不是QA百分点。所有suffix文本四个count模式完全别名。

joint空间视觉的归一化平方误差仍约.0148–.0170（层0）/.281–.348（层7），原生算术差约3.0e−6–5.45e−6；前者显然未恢复原生身份，后者单列不扣除。此处聚合的是原生post-RoPE K/V，不是把输入feature合并后经过投影/qk_norm再得到的整条压缩路径，不能据此证明原i02错误的端到端因果来源。当前结果反对廉价count修补，但提示固定状态下可见内容有真实误差机会；仍缺闭环与廉价carrier，不进入大训练或确认集。

在看见主结果后补做的raw-only敏感性中，删掉最早1、4、16个视觉query后，joint六面板仍全改善；删16后层0降74.8%–81.4%，层7降24.3%–39.1%，count-only仍全变差。Text层7前4/16个query分别贡献37.7%/52.3%的净改善，需保留这种集中性。事后分析不替代原64-query主结果，不是新增独立确认，也不挑这些query训练。独立复算864行、24面板耗时约.198秒。

证据：原生捕获目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/causal_native_v1`）、独立产物/资源审计（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/causal_native_independent_20261116T085303Z/interpretation.md`）、全部固定QKV结果（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/causal_operator_v1`）、独立逐面板复算与完整表（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/causal_operator_independent_v1/results_v1/interpretation.md`）。

!三个曝光父图的固定状态误差变化，并非QA分数（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_figures_v1/causal_payload.png`）

PDF与生成脚本（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_figures_v1`）同时保留源汇总与脚本SHA；只用已完成结果生成，0新模型调用。

## 本轮实际资源及下一步边界

|实际工作|完成|仪器化进程wall秒|边界|
|---|---|---:|---|
|尺度证据复核|576旧记录|.951统计核心|另有未精确计时的原图/文献/撰稿|
|几何/合成支持审计|10个预算×布局格|42.797|0图/0模型/0答案|
|merger_v1|加载后失败，0QA|54.268|失败保留|
|merger_v2|36自然生成，198操作事件|143.213|含load23.599、post-load119.613；无正式延迟|
|原生采集|3轨迹、6捕获|33.084|含load25.057、parent4.186|
|固定QKV算子|6capture，864 query×layout行|28.807|其中评估28.085；2CPU线程、0GPU调用|
|首层attention成本探针|27测量+18warmup+9profile+3transfer|24.265活动；27.87外层launcher|0QA/0模型加载；桌面图形竞争，只有粗成本诊断|

新native生成共39次，训练0，确认集访问0，正式fresh latency 0。CPU门禁、独审、查新单列在原记录，不用GPU占用率代替吞吐或把嵌套时钟相加。代码版本由30b59a73、a73b4d22、fa4bd257、64090bce及逐执行冻结SHA标定，旧源及失败没有覆盖。

本轮信号导出了一个具体实现问题：首层使用完整原输入K/V和压缩query来完成可见内容聚合，之后切到普通压缩流，是否可避免为获得深层dense中间态而支付完整prefill？自然生成carrier仍没有实现或GPU排队，也没有候选资格或成功声明。必要对照必须包括稀疏query读取完整K/V、whole-mean/count、普通硬选择以及R-res/dense768等强参考；不能只证明胜一个不相容的whole-payload。

独立查新已找到Funnel的pool-query-only/full-KV短流及ABC的按前缀累积KV框架，所以这两个泛构造本身不能作为本轮贡献。首层数据流在本地接口上原则可行；T64示例中额外full-source K/V与exact sparse-Q attention约增加16.911GFLOP，仅是K256文本prefill矩阵计算的.375%，不是完整请求成本或严格时间下界。八字段批评与原文阅读范围见载体审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/sparse_l0_prefix_proposal_review_v1.md`）和保真与QA边界（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/sparse_l0_prefix_review_addendum_v2.md`）。

## 已完成：首层attention成本探针与停止决定

仅复用三份L0捕获、256个固定空间query加末8个文本query。三臂均有相同264个Q、完整原text KV、源位置、旋转后K、GQA和因果分母；whole/prefix臂共用prefix-count以隔离payload。CPU8项单测及9项真实面板数学核对通过，FP64误差最大3.053e−16；最终源6b0467及门禁已独审。CPU检查早期版本和同步/预算/续跑修复记录保留，最终冻结commit5bdef854。

GPU前12次只读采样显示29%–41%图形活动，CUDA compute app列表为空。因此主动将本次全部计时定为**有桌面图形竞争的粗成本诊断**，不称独占或干净正式延迟；执行中另逐秒记录硬件，未干扰任何桌面或其他进程。内部`formal`字段只表示预设计时窗口，其含义受外部分类覆盖。原20或E03缺少同类旧图形采样，当前观察不能追溯证明它们受污染，compute-only排他也不能证明当时图形安静；未来竞争力结论需要匹配边界的干净fresh计时。

三父图×三臂×三block共27条计时完成，另有18warmup、9backend profile、3transfer，合计57事件，无失败或其他CUDA compute app污染。三臂的9份profile均为`efficient_attention`，不是把一个低效math后端同另一个融合后端比较。正式窗口只首尾同步，含每次真实pool/cumsum、count、gather、cast、GQA repeat、mask及SDPA；source验证、数值比对及落盘在窗口外另记。warmup组件同步会扰动执行，组件时钟不能替代主窗口。

|父图|exact dense KV ms|whole payload +prefix count ms|prefix payload +prefix count ms|三臂相同Q|
|---|---:|---:|---:|---:|
|Doc|约1.5|约3.8|约34|264|
|Text|约1.5|约3.8|约35|264|
|Info|约1.7|约3.1|约35|264|

表为父图内3block壁钟中位数的粗读，不用于精确倍率、细小差异或方法速度排行榜。分chunk8的prefix臂仍有33次SDPA及大量物化；实测新增peak allocated约74–79MiB，exact约20MiB、whole27MiB，均只是在已加载源张量之上的本算子增量，不是8B模型峰值。GPU BF16对各自FP64算子的7个固定query数值误差约.1698%–.1972%，不同于近似相对dense目标的失真；没有由通过身份门禁推质量成功。

活动wall24.265秒、外层含初始化/冻结/采样launcher27.87秒，累计CUDA stream elapsed4.306秒包含launch gaps及profile，不是纯kernel GPU秒。全程0新QA、0模型加载；三份原捕获QKV与几何已经准备，系统和其余prompt Q也未捕获，因此不是完整首层或完整请求E2E比较。输入处理、QKV投影、W_o、FFN、decode均不在这个局部成本探针中。

决定：**停止当前chunked-prefix原型的24-call闭环QA投入。** 它相对更精确的直接full-KV读取出现数量级成本劣势，又缺独立新颖性；当前没有依据为其构建复杂载体或投入训练。该停止只针对当前实现，不证明所有融合/边界专用kernel都无机会；若以后有廉价的新数据流，需重新立规格及查新。固定attention保真也不保证QA，exact-dense本身并非答案oracle。

原始27行、9backend及资源：成本探针目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/sparse_l0_cost_v1`）。图形竞争与只读采样：外部启动账本（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/coordination/sparse_l0_monitored_launch_1794821261297189749`）。最终静态审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/sparse_l0_cost_static_review_v1.md`）绑定源码与门禁。原24-call方案始终未执行，不计完成候选。

两份独立结果复核均同意上述边界和停止决定：逐行系统审计与原型资源（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_sparse_l0_feasibility_20261116_v1/cost_analysis_v1/report.txt`）、独立结果阅读（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/sparse_l0_cost_observed_review_v1.md`）、图形活动的时间证据边界（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/sparse_l0_graphics_evidence_boundary_v1.md`）。系统审计核对665个当前依赖及snapshot、27条完整结果、57事件；外部25轮双SMI采样与launcher重叠，没有单独测其耗时，不从计时中估扣。

## 查新与资源决定

新增检查了argmax决策身份的末层证书：全图单层视觉KV为4MiB、QK/AV约16.78MFLOP，而末层FFN约302MFLOP、词表head约1.245GFLOP，且仍需处理非线性界。没有验证紧界或足够可省成本，未取得新方向资格，GPU/QA为0。可见prefix与投影次序都只是有依据的机制诊断，尚未确认原创边界。

查新原文范围、独立批评和成本卡：本轮查新目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1`）。即使随后诊断出现低误差，也不能替代压缩闭环生成、简单强对照、真实成本或独立确认。是否继续取决于所有父图/层/任务的结果和实现机会，不只挑最好的一格。

根节点又直接查阅了两篇重要近邻的原文方法段：[RESTORE §3.2](https://arxiv.org/html/2606.01711v1#S3.SS2)已有token size与RoPE相对距离联合校准，并讨论M-RoPE；[Rethinking Causal Mask §3–4](https://arxiv.org/html/2505.18605v1#S4)已有视觉future mask及把未来attention分数池化进过去sink。不能泛称“首次恢复视觉注意力”或“首次研究视觉因果mask”。本轮固定原QKV、源索引prefix-count与prefix-payload分解在这些已读段落中未直接出现，但没有因此确认独立方法新颖性，也未复现这两篇工作。

RESTORE官方代码随后已做有界独审，固定commit38b9525。它在prefill做`log(size)+log(2−D)`校正，含text列的距离项；E12在dense prefill后decode-only施加视觉count/variance，并不等价。Qwen3的交错mRoPE及三路DS须单独核对，不能简单改Qwen2.5频段数字即称复现。目前未实现或运行RESTORE，这是后续竞争力比较的已知缺口，不用现有count对照冒充该基线。完整原文/源码SHA、官方README差异及最小匹配内核对照见公开参考审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round2_literature_20261116_v1/restore_reference_review_v1.md`）。
