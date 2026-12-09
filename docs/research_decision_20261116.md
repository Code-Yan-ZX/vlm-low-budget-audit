# 视觉压缩研究决策与实验安排

更新日期：2026年11月16日。目标是有实质贡献且具有可靠质量与实际成本优势的方法论文。当前没有成立的新方法。

用户在文献调研后授权“记录一下这次我们的计划吧。然后可以安排实验呢”。研究恢复范围是下述有界资格判断，常规可逆实现、依赖隔离、数据准备和门禁通过后的推理可自主执行。训练、旧队列和大范围候选搜索不在此次安排内。

## 研究决策

主问题有条件保留：未知后续问题下，多页高分辨率文档的可复用视觉状态，是否在完整共享prefix、低比特完整KV和简单分辨率参考之后，还存在重要的质量与会话总成本缺口。先判断缺口，不预设新模块。

备选是视觉编码阶段的细粒度证据保全。只有真实编码成本下的强参考仍留下损失，且能够提出超出现成区域采样、粗细联合编码及普通后训练适应的机制，才继续。宽泛的“无答案风险预测加动态预算”已有直接覆盖，当前不立项。

本轮不自动执行旧36次probe校准、不恢复20或30候选、不扩大共享gate、不续训LR上下文替代，不要求EADP、学生、固定K256或模块组合。参考修复、诊断和实现成功均不计作新方法成功。

## 已有证据与解释边界

|证据|支持的判断|尚不能推出|
|---|---|---|
|冻结学生13集仅TextVQA和InfoVQA均值高于R-res，计时面板全部更慢|胜过旧EADP不足以形成整体竞争力|所有学习式压缩无效|
|LR相对sparse增加3.692pp，探索CI为[0.311,7.189]；相对R-res下降15.945pp，TTFT慢54.2%|停止当前构造，保留局部补偿现象|一般上下文替代或encoder稀疏化不可行|
|三页题序27QA存在选择与读取交互，probe全为模板尾8token|简单观测配置、题序和读出仍有竞争解释|已经发现普遍多问机制或新方法|
|S1阳性对照退化；E03不胜简单空间细分|当前实现和对照不足以继续投入|所有gate、训练式压缩或多代表方法无效|

原始证据：13集报告（本地归档,未入库:`Qwen_vl/outputs/student_broad/run_20261113_v2/evaluation/report.json`）、上下文替代（本地归档,未入库:`Qwen_vl/outputs/context_substitution/run_20261116/report.json`）、[题序诊断](research20_bundle_order_diagnostic_20261116.md)、[第三轮](research20_round3_results_20261116.md)。样本、指标和确认身份不得跨run混用。

本地CDPruner在纯LLM空间仍使用负余弦；[作者issue 9](https://github.com/Theia-4869/CDPruner/issues/9)说明反号是CLIP/LLaVA特定处理。旧本地结果不能当Qwen官方recipe复现。今后修复另建版本，不能改冻结旧源或将修复包装为创新。

## 核心文献与直接覆盖

检索截止2026年11月16日。下列质量、速度与训练量是作者报告，本地只读代码与元数据核验不等于复现。

|工作|核验状态与版本|影响研究决策的事实|官方实现|
|---|---|---|---|
|[CDPruner](https://proceedings.neurips.cc/paper_files/paper/2025/file/2433fec2144ccf5fea1c9c5ebdbc3924-Paper-Conference.pdf)|NeurIPS 2025正式版；arXiv v2为2025年7月1日|问题相关性加DPP多样性；已经评估5轮MMDU。全部高清编码、额外文本编码与DPP成本不能忽略|[9541616](https://github.com/Theia-4869/CDPruner/tree/9541616c40fcd5625de1cdb8ea6c33c129eb7864)，公开适配主要为LLaVA|
|[TEVA](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_Token-Efficient_VLM_High-Resolution_Image_Understanding_via_Dynamic_Region_Proposal_ICCV_2025_paper.pdf)|ICCV 2025正式版及补充|已有query对象提议、GroundingDINO、局部高清与全局低清共同编码；密集文字任务增益有限。完整训练64张A100，不能以单A40小适配冒充忠实训练复现|核作者与NVIDIA页面未找到可确认的源码和checkpoint|
|[MetaCompress](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Rethinking_Token_Reduction_for_Large_Vision-Language_Models_CVPR_2026_paper.pdf)|CVPR 2026正式版；arXiv 2603.21701v1|直接覆盖未知后续问题、图像条件而问题无关的学习压缩和多轮复用。NeXT7B约30 GPU小时；细粒度与视频迁移仍有质量差距|[70a620e](https://github.com/MArSha1147/MetaCompress/tree/70a620eaec3d03368bfff9b85c2e278871c595ea)只有README|
|[HybridKV](https://aclanthology.org/2026.acl-long.594.pdf)|ACL 2026 main long；arXiv 2604.05887v1|动态头完整KV存CPU，每步检索。7.9倍是GPU KV节省，1.52倍来自20条视频样本的decode计时，不是完整会话成本|未找到可确认官方实现；同名文本KV项目不能混用|
|[Reroute](https://arxiv.org/html/2606.12412v1)|2026年6月10日v1预印本，未核到接收|已有跨decoder阶段的可恢复跳过。主要FLOPs/KV结论不能替代真实速度|[9d42204](https://github.com/elmma/mllm-reroute/tree/9d422042076de678b2ad67c4a6660e4b97971a1e)，重评分、全量attention及gather/scatter需计费|
|[Rescuing Your Pruning](https://arxiv.org/html/2610.33688v1)|2026年10月24日v1预印本，未核到接收|282K后训练、36配置；最快可行配置TTFT快1.54倍但ATR85.3，并非全面无损。每配置约8张H20、4小时|代码待发布|

近期直接边界还包括[SieveServe](https://aclanthology.org/2026.emnlp-main.648/)（EMNLP 2026）、[Confidence v4](https://arxiv.org/abs/2604.12035)（2026年10月4日预印本）、[Visual Sufficiency Landscapes](https://arxiv.org/abs/2610.24968)（2026年10月18日预印本），已涉及风险路由、升级预算和同图不同问题的压缩风险。不能只换风险头或probe位置就认定新贡献。

[Adaptive Visual KV Cache Reuse v2](https://arxiv.org/html/2606.26631v2)更新于2026年11月7日，仍按预印本处理，已有区域bank、位置重绑、intent增强和重编码回退。它将crop插在前序reasoning之后；这与普通image先于未来问题的因果prefix不同，不能借前者证明后者需要刷新历史视觉值。

## 独立反方审查后的修订

三项均未通过新方法立项门槛。P1只通过零GPU资格核算；P2否决当前宽泛表述；P3保留为备选领域。

真实Qwen3-VL-8B配置为36层、8个KV heads、head维128。仅视觉BF16 KV为每token147456字节，1024token为144MiB，8192token为1.125GiB。理想4bit为其四分之一，实际还含scale、zero、残留BF16、allocator和反量化工作区。V与三DS、宽4096、BF16合计每token32768字节。存四流再重建不自动优于量化完整KV。

普通image-before-question的完整prefix在因果模型中本来不依赖未来问题，是无近似强对照。多页图像在LLM中必须按完整文档顺序共同prefill；逐页独立KV拼接不等价。任何source bank、分支复制、offload、取回、重新prefill和缓存失效都必须计费。

## 执行安排

首先完成零GPU数据和成本资格判断，再依[本轮协议](prefix_lifecycle_prereg.md)进入有界推理。原生动态分辨率与完整文档保留，不根据答案、失败或oracle证据页选样。最多8份文档、每份2题是上限，不为凑数量扩大成本。

本机初始容量门槛为每完整文档不超过20000原生视觉token。144dpi元数据盘点目前只有3份符合，故首轮计划3文档乘2题乘4参考，共24条主QA。135文档名册中134份可核PDF的长度分布、排除数、1份缺失PDF和版本差异必须保留；此面板不能代表全部长PDF。

四参考为完整BF16共享prefix、真实4bit packed共享prefix、R-res共享prefix，以及四流2乘2空间mean后共享其压缩prefix。4bit必须用真实后端；stock Transformers的逐层反量化不能称融合低比特attention。缺后端时先隔离安装或停止，不删除强对照后宣称方法空间。

目标新增信息是：完整prefix复用后的实际成本构成、量化真实驻留与峰值、四流源bank与重新prefill是否更贵，以及简单参考留下的真实QA损失。首轮不检验新方法，不做训练或大样本显著性结论。

固定mean与问题无关，故与其他参考一样构建并复用prefix；不保留无必要的dense四流源bank。保留完整V和三DS后逐问重新选择的方案本轮只核算成本，不把固定uniform称为query重选。R-res与mean边界实际K不同，不能声称同K比较。

GPU总post-load预算3600秒，包含门禁、构建、问答与有界计时；自然问答与固定长度计时分开。对他人进程和桌面竞争只观察，不终止。失去可比计时条件时标记并停止或待机，不能冒充正式速度。

官方MMLongBench-Doc完整评分包含GPT抽取步骤。本轮不调用外部judge，原回答全部保存，直接raw metric仅作字面代理，另做盲化人工核对；不得称完整官方成绩。

## 继续与停止

只在强参考后仍有实际瓶颈、部署可见的改进机会和足量可解释损失时继续。后续独立确认才考虑预定质量容差及约20%会话GPU时间节省，或显存至少减半且延迟不升；这些是投入门槛，不是本轮小面板已能证明的结果。

没有合理工作负载、完整共享prefix已足够、bank加取回和重算抵消收益、量化基线未成熟、full本身不能回答细节题、或只剩旧模板与题序配置问题时，登记具体停止原因。停止不会自动切到P2、P3或另开候选池。

## 研究材料保护

保留历史handoff字节、旧源码、输出、数据库、缓存和用户dirty。新包与新run独立；执行前将本决策、现行入口和协议复制到run不可变snapshot，再冻结输入与实际源码依赖，不把可变导航live路径当新推理依赖。

## 本次执行状态

CPU数据核验、独立审查及11项原生接口与8项分析测试通过。execution_v1于北京时间20:36启动，20:36:51在CUDA量化tensor门禁处停止：默认nvcc10.1不支持依赖生成参数。模型载入后约34秒，未做任何QA；完整失败、源码与协议snapshot保留，不能解释为量化或研究假设负结果。

本机已有CUDA12.6完整工具链，CPU编译资格通过，无下载及全局环境变更。execution_v2只修复独立运行环境，run.py/core.py及科学协议不变，仍须通过真实CUDA和8B原生身份门禁。为v1预留40秒，v2 post-load上限3560秒，总上限3600秒。启动与实际完成状态以run（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116`）中各attempt的status、events和coordination记录为准。

2026年11月16日20:41:25（北京时间），execution_v2已实际启动，runner PID3648174、monitor PID3648164，3560秒post-load上限；启动时源码与协议使用该attempt内不可变snapshot。实时状态见`execution_v2/status.json`与`execution_v2/coordination/monitor_status.json`，尚不能从启动推断门禁或24主QA完成。CUDA实际packed量化门禁及两题原生stock身份门禁已通过（最大logit差0.28125/0.3486328125，预定阈值0.5，greedy序列一致）；主QA已开始。JIT205.56秒计入预算，不能解释为质量或方法优势。

## 首轮完成后的决策更新

实际24条主QA、24条独立计时及10次负控/身份生成已于20:47:17完成；累计post-load按保守口径381.50秒，含JIT。详见[首轮结果](prefix_lifecycle_results_20261116.md)。门禁与完整性检查通过，但强参考后的方法缺口尚未成立：full多题答错或拒答，R-res成本明显低于mean，完整packed4bit已提供较小驻留。独立反方建议停止立即追加GPU。当前面板收束，不训练、不扩样；保留长文档/并发场景资格未定的边界。AI盲化核对仅辅助，不能替代未完成的人工核对或官方GPT抽取。

## 急迫进度下的下一步（完成语义核对后）

新增17题独立AI盲化参考核对完成：full5正确、q44、R-res6、mean6；full正确题全部被R-res保住。结合旧6题，当前3文档面板没有支持P1立项的两文档压缩专属损失，停止扩跑此面板；不能据此否定所有长文档机会。AI核对不是人工或官方judge。

转向单图问题资格：只读既有TextVQA/InfoVQA预测，严格full原生指标满分/Rres零分分别435/505题，三seed学生一致恢复325/140题。它说明有可恢复的高分辨率信息，不能证明encoder省算；16固定家族AI像素审还发现别名假损失、相邻字段绑定及低清仍可见的文字，不能统一归因像素消失。见只读审计（本地归档,未入库:`Qwen_vl/outputs/decision_closeout/run_20261116/encoder_cpu_qualification/decision.md`）。

下一笔计算只做[低清像素／表征尺度与读取鉴别](pixel_readout_probe_prereg.md)：32Text家族、3新臂96QA、5臂120计时，post-load900秒；同一真实512RGB放大1024，与512通用定位和等长中性引导对照。先判错误机制，不提出或训练新压缩模块。简单引导若已解释收益则归为强参考；只有昂贵网格恢复且普通读取不能解释时才值得进一步寻找低成本对齐机制。无清楚模式就停止这次机制诊断，不自动开下一批。

该鉴别现已完成：96新QA、120计时、8身份生成，post-load155.41秒、exit0。LR-up按原生指标恢复7/8且both1保全8/8，但反向层7/8降至零分，含别名／命名粒度等非纯视觉损伤；成本接近full。通用定位仅恢复1/8，中性0/8。当前仅保留同低清信息的尺度／表征依赖问题资格，不能把恢复叫廉价新方法。下一步建议两项encoder／LLM网格交叉接口对照，尚未排队，无训练。完整结论、成本、独立AI／反方和停止条件见[最新结果与下一笔计算](pixel_readout_probe_results_20261116.md)。
