# Research20：输入、编码与表示机制查新和候选审查材料

2026-11-16，北京时间。查新子任务；未运行 GPU，本文不是实验结果。开始时 Git 为 `codex/context-substitution` / `06dfdfd6`，存在 handoff 与旧两轮源码的未提交工作；主任务随后建立 `codex/research20-open-space`。完整读取 `docs/project_handoff.md` 389 行、旧 `idea_sweep/catalog.py`。只新增此文档和新包文件。

## 证据边界

- 可靠支持：旧全量 13 任务中 R-res 的速度竞争力强，学生并非通用修复；旧固定选集上下文替代仅有局部恢复，远未达到 R-res 的质量与实际成本；原生 V/三 DS/mRoPE 对齐是必要检查。
- 未排除：输入采样损失、被丢弃内容、合并后内容—位置失配、预训练表示分布失配可能同时存在。不能将 dense 固定 keep 当作所有方法上界。
- 实现级失败：CF 训练载体泛化失败、特定 12 个窗口的 dual 几何失败、某 attention calibration 与 fixed keep 的 LR context 失败，不否定一般学习压缩、关系保护、attention 求积或编码器压缩。
- 不重复：旧 21–24 的 OCR 单元/字段/路径、旧 25/27 的 crop-context 和剪枝深度、旧 29 的同图缓存、旧多流 gradient teacher 都有实验。本轮候选改变压缩表示、空间布局或近似目标；仅换 K、阈值、层数、resolution 不单列。

## 已核对的一手来源与覆盖边界

以下链接已在本轮通过 web 打开原文或出版方页面；原作者性能宣称不等于本机复现。

| 工作 | 原始来源 | 已覆盖的核心点；本轮不能直接认领 |
|---|---|---|
| Fourier-VLM | https://arxiv.org/html/2508.06038v1 | 对视觉特征做 DCT 低通压缩。普通低频保留不是新贡献。 |
| MetaCompress | https://arxiv.org/html/2603.21701v1 ; https://github.com/MArSha1147/MetaCompress | 问题无关、面向未知后续问题的可学习压缩映射，统一 pruning/merging。普通多问压缩和 learned matrix 不是新贡献。 |
| SpecFlow | https://proceedings.mlr.press/v306/li26ce.html ; https://github.com/Lzy-dot/SpecFlow | kNN 图热扩散、空间预算划分、信息汇入 coreset sinks。普通图结构与保守凝聚不是新贡献。 |
| TokenCarve | https://arxiv.org/html/2503.10501v1 ; https://github.com/ShawnTan86/TokenCarve | attention-output 信息量、SVD 引导选择及合并。普通低秩保留不是新贡献。 |
| Braco | https://arxiv.org/abs/2609.35232 | basis truncation、坐标嵌入、正交重参数化、可学习 spatial residual tokens。普通频率基+残差 token 拼接已被覆盖。 |
| V-PRUNE | https://www.mdpi.com/2076-3417/15/17/9463 | 编码前根据局部颜色/直方图删除并紧凑重排 patch。普通输入 packing 不是新贡献。出版页面可读；完整布局细节仍应逐项对 PDF 核对。 |
| PixelPrune | https://arxiv.org/abs/2604.00886 | 像素预测编码指导编码前删减。单纯像素方差/预测误差筛选不是贡献。 |
| CondenseVLM | https://aclanthology.org/2026.emnlp-main.771/ | 显著/上下文覆盖、空间受限合并与局部失真。普通空间兼容合并与旧 binding oracle 改名均应排除。 |
| OTPrune | https://arxiv.org/abs/2602.20205 | 通过 2-Wasserstein 分布匹配保留局部多样性与全局代表性。普通分布保持不是新贡献。 |
| CoRePrune | https://arxiv.org/abs/2609.26484 | 深度与删除集合条件的 removability，逐级扰动与救回重估。不能将“集合交互”或逐层重筛作为新概念。 |
| SVD-Prune | https://arxiv.org/abs/2611.02284 | 2026-11-01 的直接 spectral/leverage pruning 先例。普通 spectral token selection 应作为基线。 |
| Qwen3-VL | https://arxiv.org/abs/2511.21631 | 主流与中间 DeepStack 注入；不是四份独立可随意互换的 token。 |
| DeepStack | https://arxiv.org/abs/2406.04334 | 通过跨层注入增强视觉输入；采用不同空间集合的思想本身已有先例。 |
| Vision Transformers Need Registers | https://arxiv.org/abs/2309.16588 | 高范数背景 token 可承担内部计算，不能把高范数当图像内容重要性。 |
| Vision Transformers Don't Need Trained Registers | https://arxiv.org/abs/2506.08010 | 无训练迁移高范数 register neuron 到额外 token；普通测试时寄存器隔离已有先例。 |
| Compressing AI Traffic | https://arxiv.org/abs/2609.01200 | 对 Qwen3-VL 主/DS 流做标准 codec；字节压缩与减少 LLM token 的成本目标不同，不能混报。 |

补充检索发现 ApET（CVPR2026，Approximation-Error Guided Token Compression）出版方 PDF，但本轮直接访问返回 403；只能把它记为必须继续审查的强冲突线索，不能声称已充分阅读其全部算法：https://openaccess.thecvf.com/content/CVPR2026/papers/Ma_ApET_Approximation-Error_Guided_Token_Compression_for_Efficient_VLMs_CVPR_2026_paper.pdf 。

## 先行淘汰/合并记录

| 初稿 | 原因 | 处理 |
|---|---|---|
| 空间限制局部聚合 | CondenseVLM 直接覆盖，且本项目已有 binding oracle | 删除独立方向资格；只作对照 |
| 普通 DCT/低秩 token | Fourier-VLM、SVD-Prune、TokenCarve 已覆盖 | 作为公开机制基线，不能换名字 |
| 问题无关多问 cache | MetaCompress 和本项目旧 29 | 删除；不会作为新候选充数 |
| 多视图稳定性排序 | 与旧 equivariant/prompt consistency 过近，额外编码贵 | 删除当前独立方向资格 |
| patch 相位移动/反混叠 | 当前最小实现只是新 resizer 配置 | 并入输入采样族，不单列 |
| 单独 register 去除 | 已有无训练 register 工作；可能删除全局语义 | 不单列；仅用于度量/载荷解耦的诊断 |

## 待独立批评的十个具体最小候选

本节已按独立讨论修订。E04/E05/E10已替换，旧闭式读出拟合、固定残差blend、QKV距离分别因跨组重复/新颖性不足而淘汰或并入消融；E08交由独立实现者改为实际训练的文本state transport，见主协议。这里是可证伪机制候选，不是已确认新颖的方法，也不是实验完成表。

### E01 源坐标恢复的保序 patch packing

1. **问题/价值**：文档空白消耗编码预算，普通缩放牺牲文字原像素；普通 packing 又破坏距离关系。旧 R-res 强，只能说明整体方案竞争力，未区分像素保真与位置保真。
2. **证据**：本地尚无同 packed 像素、仅位置改变的端到端干预。旧 monotone resizer 是插值重采样，不等于完整 patch 原像素重排。
3. **假设/方法**：根据每行/列的patch像素方差和选择高内容行列，保留二维顺序，将原patch按新网格密排；并不保证删除部分完全空白。视觉编码与 LLM 均恢复源坐标。对源坐标恢复必须实际实现，不能只在报告中声称。
4. **近邻**：V-PRUNE、PixelPrune。
5. **差异/新颖性**：待测差异是严格匹配像素条件下源坐标恢复能否消除 packing 的关系损失；packing 本身不新。若只能做 packed-position 版本，应报告实现缺口。
6. **最小实验**：首轮实际比较同保留像素的 packed/source-position 与 packed/new-position，加 R-res 和 full。source实现本身就是恢复源位置的实际稀疏编码，与E10 harddrop相同路径，不能另算独立控制或重复模型调用。普通裁外边框尚未列入首轮，因此本轮不能排除裁边解释；有信号后补这一鉴别。真实 QA、文字/关系子组、修复/破坏、预处理+ViT+prefill+decode。
7. **成本/风险**：无训练；CPU 图像处理+位置映射；需原生 encoder position hook，中等难度。高密图无空白、拼接边界及全局上下文损失是风险。
8. **继续/停止**：位置恢复相对同像素 packed 对照有一致净修复且真实成本有优势才继续；若成本不降或收益仅裁边解释，停止本版。

### E02 多流非同构凝聚、共享接收位置

1. **问题/价值**：一个主流聚类矩阵未必适合三个中间流，可能丢失浅层细节；硬选同 indices 不等于多流最优压缩。
2. **证据**：旧 joint-gradient 无稳定收益，但那比较监督标签，所有流仍同 keep；未检验各流不同 assignment。
3. **假设/方法**：固定 K 个源位置与接收槽；主流和每个 DS 分别按本流局部几何分配丢弃 token，保持各流 token 数和相同接收位置。输出原始特征的凸组合，不混合流维度。
4. **近邻**：Qwen3-VL/DeepStack、MetaCompress；AI Traffic 是全流 codec 相关先例。
5. **差异/新颖性**：不同的是压缩对应关系而非注入深度/预算或 teacher；跨流内容与同位置不一致也可能有害。原始 DeepStack 已有不同集合，不能声称首次多流压缩。
6. **最小实验**：固定同 anchors：复用 V assignment、各流 assignment、强制空间 assignment、DS 随机置换 assignment；真实 QA 为主，流内重构误差仅辅助。
7. **成本/风险**：无训练，额外三次低维距离矩阵；中等实现。全部流完整高清编码仍付费，主要只能改善同 token 质量。
8. **决策**：仅重构 proxy 改善不推进；相对同位置/同算力控制的真实净修复为正，且跨任务不被严重破坏才扩大。失败仅否定本 assignment。

### E03 保留簇内二阶变化的双代表凝聚

1. **问题/价值**：均值合并可能把正负细节相消；count 修正只能修正质量，不能恢复协方差。
2. **证据**：旧 attention calibration 只有单代表/count/effective，未改变簇内多模态表示；尚无证据表明二阶变化是关键误差。
3. **假设/方法**：K/2 个空间簇，每簇输出均值加减主要变化方向的两个代表，两个真实源位置分别接收；保持总 K。首轮方向可用确定性低维 power iteration，不用答案。
4. **近邻**：OTPrune、SpecFlow、TokenCarve；它们广泛覆盖分布/统计保守目标。
5. **差异/新颖性**：具体差异为每簇显式二阶矩而非一个 centroid；sigma-point 近似本身是通用数值方法，是否足以成论文未确认。
6. **实验**：同簇两个原生投影极值代表（不是k-medoids）、均值复制、均值±主方向、每流能量匹配随机方向；同 K 同位置。QA、与数字/字符错误的关系、特征范数漂移。
7. **成本/风险**：无训练，小矩阵投影；中等。合成点可能偏离预训练流形；不能以随机载体训练失败判机制。
8. **决策**：主方向必须优于复制和随机方向，且不被原生极值代表解释；若仅离线二阶误差下降，停止该表示版本。

### E04 视觉 FFN 代表计算与内容条件更新重建

1. **问题/价值**：保留全部 attention 位置但跳过部分 FFN 会损失这些位置的非线性更新；若更新在局部特征空间冗余，可减少 FFN 运算而保留全部输出。
2. **证据**：旧 #28 已实际做稀疏 FFN 小面板，但未检验内容条件插值更新，不能把简单 skip 重跑当新信息。
3. **假设/方法**：层8至26保留所有 attention queries，FFN真实只计算一半完整patch组；按当前本层输入与四个邻近、同merge-phase代表的cosine权重插值未计算更新。保留全部1024最终token，不强制256。
4. **近邻**：[Token Fusion](https://openaccess.thecvf.com/content/WACV2024/papers/Kim_Token_Fusion_Bridging_the_Gap_Between_Token_Pruning_and_Token_WACV_2024_paper.pdf)、[Soft Token Merging](https://openaccess.thecvf.com/content/CVPR2024W/ELVM/papers/Yuan_Efficient_Transformer_Adaptation_with_Soft_Token_Merging_CVPRW_2024_paper.pdf)。
5. **差异/新颖性**：具体干预是FFN输出更新的恢复，全位置attention不变；merge/unmerge及插值本身已有先例。当前只建立值得检验的部署误差来源，不能称新方法成立。
6. **实验**：同代表/层/compute quota：skip、空间nearest拷贝、内容插值，以及full。真实QA、逐样本修复/破坏与含插值成本的端到端时延；再与full576/784等相近成本点比较。
7. **成本/风险**：无训练，额外低维相似度和四邻插值；真实MLP行数审计，不把零mask当节省。注意多层近似累积、attention或LLM成为主要成本。
8. **决策**：插值须优于skip和nearest且端到端有节省，才值得研究更强恢复；仅恢复特征proxy或只省FFN局部计时不晋级。

### E05 主视觉流与 DeepStack 的量化误差反馈

1. **问题/价值**：独立编码四路视觉接口可能让方向相关的量化误差在残差注入中累积；需要区分真实通信/保存字节与减少LLM token。
2. **证据**：[Compressing AI Traffic](https://arxiv.org/html/2609.01200v1)已经对完整主/DS接口分别编码；其原文明确各tensor独立使用同一QP。尚无本地跨流反馈证据。
3. **假设/方法**：沿V→DS0→DS1→DS2顺序，把前流未重构残差加给下一流再量化。实现真实3bit七级码、每128通道FP16 scale，8码打包3字节并真正bytes往返。非线性decoder介于各注入之间，因此不声称精确误差抵消。
4. **近邻**：AI Traffic是强直接先例；error feedback是通用压缩思想。本轮不是该论文NNC codec复现。
5. **差异/新颖性**：具体缺口是跨语义不同的原生流能否容纳前序误差，并非普通量化；新颖性尚需更全面接口压缩查新。
6. **实验**：candidate、独立量化、跨token打乱反馈共享精确总bytes，加full原生参考。真实QA、实际码流bytes、pack/unpack耗时、完整端到端。不同bit数归同族消融。
7. **成本/风险**：无训练；GPU打包与CPU bytes落点、解码传输全部计入。首轮重构后仍保持完整四路buffer，不能声称峰值运行显存或token数降低；没有真实网络测量时只报告码流体积，不虚构传输加速。
8. **决策**：同bytes稳定净修复才继续设计真实缓存/分离部署；若独立量化同好，反馈不成立；若只有bytes减少但本机总成本变差，按目标单列，不能冒充单机推理成功。

### E06 跨区域稀少连接端点保护

1. **问题/价值**：特征图中的低密度连接可能传递两个语义区域之间的关系；仅中心性/热扩散可能倾向密集内部。
2. **证据**：旧关系 path 使用 OCR/图表银标，未测试无标注特征图的连接保持；当前无本地支持。
3. **假设/方法**：首轮用四邻空间图与固定粗分区，跨区边的特征差异除以同区域对边数得到稀少边权，按端点累积保留额外位置，其余局部聚合。不是有效电阻/min-cut算法，也没有保割保证；使用特征而非答案或人工对象框。
4. **近邻**：SpecFlow、CondenseVLM；图稀疏化的保割思想是通用先例。
5. **差异/新颖性**：重点是稀疏连接而非平滑显著性；“graph-based compression”不新。是否可称关系证据需另外反事实验证。
6. **实验**：同数量的degree、普通边缘强度、随机边权端点与稀少跨区边候选；按预定义关系题/非关系题分层，QA 与断连统计并报。
7. **成本/风险**：无训练，四邻稀疏图 O(N) 与固定粗分区；中等。图桥可能只是噪声，dense pairwise实现可能吃掉收益。
8. **决策**：关系子组净修复且简单边缘对照不能解释才继续；若只保持图统计则证据不足。

### E07 距离度量与真实特征载荷解耦

1. **问题/价值**：少量高能公共方向可能支配相似度，让重要细节被错误合并；直接删掉这些方向又可能丢全局信息。
2. **证据**：register 文献支持高范数与内容价值不等同；未证明 Qwen3 当前流也有同病理。
3. **假设/方法**：仅在建立聚类/assignment 的低维距离空间中投掉公共主方向或做有界白化，输出始终聚合原始 V/DS；不会永久删通道或添加 register。
4. **近邻**：Registers 两篇、OTPrune、TokenCarve。
5. **差异/新颖性**：保留原载荷但改变压缩度量是具体干预；白化/去公共分量属已知数值技术，创新需有新病理及必要性证据。
6. **实验**：raw cosine、deflated metric、随机等维投影删除、直接删载荷方向；同 anchors/K，真实 QA 与 assignment churn。
7. **成本/风险**：无训练，小 rank PCA；低至中等。PCA 成本与错误去语义可能抵消收益。
8. **决策**：必须证明是度量干扰而非任意扰动/正则化收益；若 raw/随机同好，不推进特定机制。

### E08 修订后由主任务的独立实现者负责

旧固定anchor ridge重构与E04初稿同属载荷拟合，且MetaCompress覆盖很强，已删除独立方向资格。本轮最终E08改为压缩诱发的文本state transport，由主任务和审查实现者提供真实训练、正常学习的对照、数据/步数与结果；本子任务没有实现或验证E08，也不将旧代码当其证据。

### E09 可变面积代表的自适应空间二叉细分

1. **问题/价值**：均匀 pooling 向平坦区与文字密集区分配相同 token；单路重构好可能伤中间浅层细节。
2. **证据**：旧 atomic units 依赖 OCR 银标，旧 pixel variance 固定采样不等于四流误差树；无本地效果证据。
3. **假设/方法**：从整图空间树出发，每次沿长轴二分最大重构误差叶节点，直到精确预算；每叶只产生一个聚合 token 与源 medoid 位置。避免跨不相邻区域聚类。
4. **近邻**：SpecFlow 的自适应空间划分、CondenseVLM，覆盖中至强。
5. **差异/新颖性**：核心是可变面积的空间代表结构，与E02固定anchors改变跨流assignment不同；四流max与V-only只是该族消融。SpecFlow对空间划分覆盖强，不能只靠换saliency宣称创新。
6. **实验**：同叶数 uniform tree、V-only adaptive、四路 adaptive、random leaf split；QA/每流误差/空间预算偏移，同时同真实成本比较。
7. **成本/风险**：无训练，CPU 控制循环可能非常慢，需一次建 integral moments 或 GPU 向量化；位置稀疏/原生预训练偏移风险。
8. **决策**：要求自适应结构优于uniform空间划分且真实成本可接受；四流max不胜V-only则只停止该消融，不代表整个空间结构机制失败。

### E10 保留全部 query 与 FFN 的视觉 attention KV landmarks

1. **问题/价值**：硬剪枝同时减少query、可读取内容和FFN位置；可能在仍需高清位置的任务上过早丢信息。仅压KV是一条不同成本路径。
2. **证据**：旧上下文替代减少高清queries并加低清context；本轮不删query，不加第二编码器，保持完整1024输出。当前无本地性能证据。
3. **假设/方法**：原生ViT层8至26保留全部Q及FFN，每4个相邻merge组内同phase的post-RoPE K/V取平均，真实attention形状4096×1024。全部簇质量4相同，不需要非恒定mass bias；所有位置/DS输出保留。
4. **近邻**：[Nyströmformer](https://arxiv.org/abs/2102.03902)、[Focal Transformer](https://arxiv.org/abs/2107.00641)。本实现只是KV pooling，不是Nyström三因子近似或Focal完整算法复现。
5. **差异/新颖性**：普通landmark/pooled KV已知；新增本地可检验问题是现代原生高分辨率VLM中保留query是否比早删或整体降分辨率具有成本价值。正结果本身仍不足以作为原创方法贡献。
6. **实验**：full、KV pooling，以及真稀疏harddrop；harddrop token/成本不同，报告质量—实际成本点，绝不标成同K/同成本。full576/784等强工作点用于实际竞争力；输出QA+完整延迟。
7. **成本/风险**：无训练；QKV投影、FFN和LLM仍全量，最多节省attention内积部分，可能完全不合算。post-RoPE平均相位相消是解释，但本候选不把inverse-RoPE作为独立贡献或重复systems14。
8. **决策**：QA优于同等实际成本点才继续；只降低attention FLOPs不推进。失败说明当前pooling成本路径不值，不能否定一切线性attention。

## 实验与新颖性两条门槛

本轮是探索。即使某个干预赢了，也只建立本地机制线索。后续需要官方强公开方法、独立确认、不同预算与底座、真实端到端成本。公开方法适配须披露；原始论文报告值与本机结果不能拼在同一公平比较表。

E03/E06/E07首先检验不同表示病理；E02是多流对应关系；E01/E04/E10检验真实编码器成本路径；E05严格单列bytes目标；E09检验空间结构。E08由另一实现者记录。所有项仍有新颖性风险，尤其已知近似框架的E04/E09/E10；不能把初筛胜出视作论文创新。

## 本子任务实现交付状态

`Qwen_vl/scripts/research20/representations.py` 已实现01/02/03/04/05/06/07/09/10，未实现08。纯feature入口为`compress_features`（02/03/06/07/09），需要真实前处理/编码/codec的入口为`prepare_special`（01/04/05/10）返回`(ctx, packet)`。01可直接调用`prepare_packed`。

2026-11-16 CPU验证：`test_representations.py` 27项通过，包括实际安装Qwen3 tiny vision的full逐位身份、hook恢复、FFN真实半行执行、KV真实降行、真实3bit码流往返及同bytes。它们不构成8B原生QA、速度或机制成功的证据。首次手工探查类名用错并报ImportError，未进入模型运行；已改用安装版真实`Qwen3VLVisionModel`。后续8B GPU门禁/QA/计时由主队列执行并逐条落盘。
