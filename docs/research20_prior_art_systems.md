# Research20：decoder / KV / 多问候选的查新与可执行假设

记录日期：2026-11-16。本子任务开始时实际分支 `codex/context-substitution`、HEAD `06dfdfd6`；`docs/project_handoff.md` 有未提交改动，idea_sweep/context_substitution 包及协议未跟踪。已分段完整阅读 handoff 389 行及旧30项 catalog；没有修改旧源码、结果或冻结文件。本文是候选构造和审查记录，**不是实验结果或新颖性认证**。最终20项协议与实际运行台账由主任务维护。

## 证据边界

- 可靠且有关：原生学生对EADP的若干真实QA收益可以复现；但13域中仅TextVQA/InfoVQA点估计胜R-res，且端到端慢于R-res。不能把胜旧EADP称为方法充分竞争力。
- 可靠但局部：压缩失败可由少量漏选视觉证据触发；bulk overlap不是充分指标。新的KV候选仍须看逐样本修复/破坏，不能只优化hidden/attention误差。
- 竞争解释未排除：删视觉token同时改变prefill文本表征和decode视觉记忆，旧大多数实验未将两者独立干预。KV-only压缩主要节省decode，不能继承pre-LLM剪枝的prefill节省。
- 局部失败：CatchUp本地两阶段Qwen适配基线过弱；不能据它否定所有可恢复路由。旧attention calibration的effective-cluster count失败，不否定key logits的二阶偏差机制。旧29只有V/DS缓存，不含LLM prefix KV共享。
- 约束：已有绝大多数QA回答很短。任何decode-only方向都可能在这里没有成本空间；首token来自dense prefill的分数必须单列，不能误写成全流程K256压缩结果。

## 本次直接排除/修订

以下原始构想不再作为新的独立方向：

1. 普通视觉压缩draft + full verifier：已有 [SpecVLM](https://arxiv.org/abs/2509.11815)、[ViSpec](https://arxiv.org/abs/2509.15235)及[视频SPECVLM](https://aclanthology.org/2025.emnlp-main.366/)。不因实现换Qwen3就声称贡献。
2. 普通跨请求KV复用/旧token刷新：[CONDUIT](https://arxiv.org/abs/2609.05821)已经研究改变前缀下的query-conditioned refresh；[VisMemo](https://arxiv.org/abs/2610.25136)已经研究近似视觉缓存和系统管理；[自适应视觉KV复用](https://arxiv.org/abs/2606.26631)已研究裁图位置重绑定和意图修复。19只保留一个工作负载交互假设，exact prefix reuse本身是基线。
3. 普通decode动态回看：[Quest](https://arxiv.org/abs/2406.10774)、[HybridKV](https://arxiv.org/abs/2604.05887)已有query-aware检索、静态/动态head。17修订为可核验惰性排序证书，与逐步动态检索生成身份对照。
4. 普通跨层KV低秩/残差：独立审查列出 [MiniCache](https://arxiv.org/abs/2405.14366)、[RISK-KV](https://arxiv.org/abs/2610.29544)、[DepthWeave-KV](https://arxiv.org/abs/2607.06523)、[CORAL-KV](https://arxiv.org/abs/2610.12514)、[xKV](https://arxiv.org/abs/2503.18893)、[BellowsKV](https://arxiv.org/abs/2610.35023)。原16淘汰，替换为视觉因果遍历×压缩交互。
5. 简单问题前置/echo：[Ask Twice, Look Twice](https://arxiv.org/abs/2607.15565)已直接研究。16不改变问题前后位置，只改变视觉span因果遍历，原mRoPE始终随token。
6. 普通K/V分离低秩：[Eigen Attention](https://arxiv.org/abs/2408.05646)、[Attention-aware Inference Optimizations](https://openaccess.thecvf.com/content/CVPR2026/papers/Ilhan_Attention-aware_Inference_Optimizations_for_Large_Vision-Language_Models_with_Memory-efficient_Decoding_CVPR_2026_paper.pdf)已有直接先例。原13固定keys重拟合values又被独立审查找到 [Attention Matching](https://arxiv.org/abs/2602.16284) 与[后续工作](https://arxiv.org/abs/2610.36520)直接覆盖，已降为强参考，最终13替换为尾部非零覆盖采样诊断。

这些淘汰是新颖性/可鉴别性决策，不是GPU负结果。尚未查全的最近邻均明示风险；未把搜索无命中当作原创证明。

## 统一执行语义

实现文件：`Qwen_vl/scripts/research20/decoder.py`，接口 `infer(engine, public, arm, cap, fixed, context=None)`。`arm={key, variant, k, seed}`。输入仅图片、问题等公开字段；没有标准答案参数。11–14、17–19默认完整native视觉与DeepStack prefill，之后改变KV；15改变prefill视觉状态更新；16改变prefill因果序列；20是两prefill干预诊断。所有新增候选首轮训练成本为0。13 seed11/23/37全部报告；原value-refit参考的闭式每请求拟合计入推理选择器，不称离线训练。

QA可共享输入编码缓存以降低探索成本，但必须标注；正式计时 `context=None` 包括预处理、vision、问题embedding、prefill、selector、decode。动态hook开销在decode项，probe capture在prefill项；没有将昂贵辅助计算移出总计时。输出逐条包含token ids、生成长度、分阶段ms、KV大小/选择索引/触发计数。完整模型、R-res、EADP、已冻结学生均由主runner保留，公开算法这里只是机制级适配，不能写官方复现。

## 11. 带符号attention响应集合抵消用于KV保留

1. **问题/价值**：attention质量不是token的输出影响；高attention但value接近当前输出的token可能冗余。旧gradient信号与普通attention分离为问题提供动机，尚缺本地原生KV证据。
2. **假设/方法**：对无答案的最后8个问题prefill query计算完整输出 `y`。先按单删扰动 `a_i/(1-a_i) * ||v_i-y||` 取每KV组top2K候选池，再定义带符号向量 `c_i=mean[a_i(v_i-y)]`，贪心选K使 `||sum_all_visual c_i−sum_selected c_i||²/(mean_text_mass+sum_selected mean_a_i)²` 小。初稿仅实现标量排名被root审查否决，现已实现集合向量目标；跨query平均与top2K池是显式近似，不声称逐query精确最优。
3. **最近工作**：[LOOK-M](https://arxiv.org/abs/2406.18139)视觉KV剪并、[Ada-KV](https://arxiv.org/abs/2407.11550)attention输出误差与head预算、[CONDUIT](https://arxiv.org/abs/2609.05821)attention×value-norm。
4. **差异/风险**：测试集合向量抵消是否超出单token标量排名，而不是仅把attention换norm；集合目标及贡献分析均有广泛先例，新颖性高风险。跨probe平均可能隐藏单个query严重损失。
5. **最小实验/对照/指标**：`influence/method` 对 `influence/scalar`、`influence/value_norm`、`attention_kv`，同完整prefill、同K、同探针queries；真实QA、repair/break、decode ms、selector ms、下一token KL仅作诊断。
6. **成本/难度**：0训练；prefill捕获query和每层浮点attention/value计算不免费，另有O(L H K·2K·D)贪心成本；先8B微基准测该最慢臂，再安排首轮投入。原模型参数不改；大量短答案不受decode剪枝影响。
7. **继续**：QA效应在独立探索父图有一致方向，且同成本比attention参考好；再测更长答案和K128/512。
8. **修改/停止**：只降hidden误差却无QA、selector淹没decode收益、或norm控制解释全部收益时停止本具体准则。

## 12. Key簇logit方差能否修正均值KV的Jensen偏差

1. **问题/证据**：均值key的softmax不等于簇内softmax总量；历史count校准只补簇大小，不能排除簇内logit异质性。尚无本地证据其影响真实QA。
2. **假设/方法**：固定raster分组压到K个mean K/V，decode logits加 `log(count)+0.5*s²*Σ_d q_d² Var(K_d)`。只用对角方差，明确忽略交叉协方差；不是完整Gaussian模型或精确上界。
3. **最近工作**：LOOK-M合并、[VisCache](https://arxiv.org/abs/2608.24063)非对称key剪枝/value融合、[Runtime-Certified Bounded-Error Quantized Attention](https://arxiv.org/abs/2605.20868)误差分解；它们使“一般分离K/V”与“一般误差控制”均不能宣称新。
4. **实质差异/未决**：干预softmax簇质量而非pre-LLM feature重建或旧effective count。二阶累积量展开本身是标准数学，只有识别VLM特有失败并带来真实成本优势才有论文价值。
5. **实验/对照**：`moments/method` 对 `moments/count`，同簇、相同mean K/V、相同完整prefill，只有方差bias不同。报告QA、簇logit离散度、修复破坏、bias kernel总成本及count-only baseline。
6. **成本/风险**：0训练；统计O(Nd)，每step O(Kd) bias并可能失去高效SDPA核，显存多一份variance；大方差时Taylor近似可能爆偏。
7. **继续**：收益集中高logit异质性样本且count对照不能解释，实际e2e无明显倒退。
8. **修改/停止**：收益只由额外bias总体增加视觉质量、方差与QA无对应、或bias成本过高；不得凭单一固定阈值继续调到最好。

## 13. 非零尾部覆盖的重要性采样视觉KV（替换value-refit）

1. **问题/证据**：确定性TopK将低prefill-attention证据永久置零；历史少数高价值漏选和 [MM-ShiftKV](https://arxiv.org/abs/2607.22586) 的query drift提示问题，但尚未证明随机覆盖能修复真实VQA尾部。
2. **假设/方法**：用prefill visual attention归一化与0.1均匀分布混合为proposal p；每head m次有放回抽样、合并重复n_i，decode视觉logit加 `log(n_i)−log(m*p_i)`，文本KV不采样。padding到m以支持原生cache，padding logits为−inf。
3. **最近工作**：[Stochastic Sparse Attention](https://arxiv.org/abs/2605.01910)已有随机attention稀疏；[Certified Sparse Attention via Perturbed Retrieval](https://arxiv.org/abs/2610.24991)已有概率检索与证书；[The risk of KV cache compression](https://arxiv.org/abs/2607.01520)研究稀疏重加权。
4. **差异/未决**：当前只检验prefill proposal对未知decode视觉证据的尾部覆盖价值，不声称Hansen–Hurwitz重要性校正原创。分子/分母各无偏，**softmax比率有限样本有偏**；按query未来需要变化会提高方差。与11确定性集合响应匹配不同。
5. **实验**：`importance_sample/method,count,no_weight` 同seed相同draw；attention TopK及全cache参考。seed11/23/37全报，比较seed均值与分布、尾样本repair/break、unique数、生成质量、latency；不挑最好seed。
6. **成本/风险**：0训练；proposal、抽样、去重和每step bias均计时。physical KV=m、unique≤m；不能按unique虚报省内存。稀有token的高importance权重可能放大误差和hallucination。
7. **继续**：跨seed尾样本净修复稳定，matched no-weight/count不能解释，且所有bias/抽样成本下仍有价值；进一步再查具体创新空间。
8. **停止**：均值不变只随机最好seed有利、方差极高、或公开随机attention方法已完全解释。此为候选初筛，不把经典估计量改名作为创新。

## 14. mRoPE相位是否误导KV内容多样性

1. **问题/证据**：原生位置对齐已审计可靠，但“保留位置”不等于key-space距离没有相位混杂。旧PPE实验主要是merge位置，不是selection metric的相位分解。
2. **假设/方法**：将完整cache K用对应native cos/sin逆旋转，按内容key做k-center代表选择；**执行时取回原始旋转K/V**，不把解旋结果直接当cache，也不把多个位置当成一个位置保全。
3. **最近工作**：[PPE](https://arxiv.org/abs/2510.22936)、CONDUIT、[PosPrune](https://ojs.aaai.org/index.php/AAAI/article/view/38020)。
4. **差异/未知**：同原生位置，仅改变代表选择的距离空间；对照post-RoPE k-center。普通位置bias纠正已被覆盖，只有特定phase-content因果证据和成本收益可能支持继续。
5. **实验**：`phase/method` 对 `phase/rotated`、attention TopK；同K、full prefill。索引改变率、空间覆盖、近位置/远位置重复、QA、selector成本。K=N门禁验证原始K取回。
6. **成本/风险**：0训练；perhead k-center O(KNd)，Python循环极可能慢，首轮是机制screen而非优化内核。逆旋转用当前层native mRoPE，不能假设标准1-D RoPE。
7. **继续**：收益与相位误排指标相关且能由更便宜prototype选择保留。
8. **停止**：只是换随机空间覆盖、没有QA或成本不可摊销。小样本负结果只约束本k-center版本。

## 15. 视觉token只作记忆，停止视觉query/MLP更新

1. **问题/证据**：视觉token在后层可能主要供文字检索，不必自身继续推理。旧28在ViT内做稀疏FFN，未覆盖LLM因果视觉prefix；现有研究已大幅覆盖一般跳层。
2. **假设/方法**：三条DeepStack注入完毕后冻结视觉residual states；每个后续层仍用该层K/V投影生成完整视觉memory，仅text运行Q、attention和MLP。与硬删除不同，所有视觉位置仍可读。
3. **最近工作**：[ALVTS](https://arxiv.org/abs/2606.14277)、[Learning to Skip](https://arxiv.org/abs/2311.15436)、[Rescuing Your Pruning](https://arxiv.org/abs/2610.33688)。
4. **差异/风险**：明确分开“停止视觉更新”和“撤销视觉可读性”；ALVTS已有token skipping，因此本版至多是memory/update分解假设，未认证原创。
5. **实验**：`freeze/method` 对 `freeze/compute_control`（全部计算后恢复视觉h，验证实现相同状态）、full和hard pruning；真实QA、TTFT、KV容量、repair/break。完整计算控制不是竞争力基线。
6. **成本**：0训练；省视觉Q/o_proj/MLP，但保留每层视觉K/V投影和cache；矩形SDPA/额外gather可能抵消。原生层计算局部替换的BF16核需8B GPU门禁。
7. **继续**：保持质量且TTFT改善，进一步检验无需重训的冻结条件或成熟后训练载体。
8. **停止**：视觉state演化不可省、虽省FLOPs但真实延迟慢；不得改称KV压缩，因为本版本KV仍完整。

## 16. 视觉因果遍历与压缩损失的交互（替换跨层KV残差）

1. **问题/证据**：LLM对二维视觉序列使用因果顺序；空间位置和因果可见性是不同变量。已知位置bias不足以证明重新遍历能改善剪枝，旧实验未分开这两个变量。
2. **假设/方法**：固定V/DS、同一uniform keep与原始mRoPE，将视觉span从逐行raster改为蛇形遍历；位置与四流始终跟随各token。问题顺序不变。
3. **最近工作**：PosPrune位置bias；[Feather the Throttle](https://openaccess.thecvf.com/content/ICCV2025/papers/Endo_Feather_the_Throttle_Revisiting_Visual_Token_Pruning_for_Vision-Language_Model_ICCV_2025_paper.pdf)检查视觉剪枝的视觉中心任务损失；Ask Twice研究问题/图像顺序，已排除直接echo。
4. **差异/风险**：本项主统计是 `(compressed_snake−compressed_raster)−(full_snake−full_raster)`，以分离一般重排收益与压缩交互。不同遍历只是此方向消融，不另凑候选。若无交互不应声称压缩方法。
5. **实验**：compressed与full分别使用snake/reverse/random(seed11/23/37)/raster；接口支持 `method`(snake)、`reverse`、`random`、`raster`及`full_`前缀，`full`兼容full_snake。保持同原图同特征同keep。报告全量QA、任务差异及source position trace，三个随机seed全报不择优。
6. **成本**：0训练；O(N) gather，预处理/ViT完全相同。分布外因果拓扑可能导致损坏；square-grid限制显式检查。
7. **继续**：非随机、可解释、在关系或跨行任务有压缩交互信号；再用真实任务/多预算复测。
8. **停止**：只改变不压缩full质量、随机同样好或现有位置bias方法已解释全部。一次失败不能否定一切视觉顺序学习。

## 17. 视觉KV TopK检索的精确惰性证书（替换普通动态检索）

1. **问题/证据**：每decode step都重扫全KV的selector成本可能吞掉稀疏attention收益。旧项目没有这一成本分解证据；不能从显存闲置推断效率。
2. **假设/方法**：每KV组使用平均Q的线性logit做TopK。初稿的 `2||Δq|| max||K|| scale < gap` 仅有实数证明，v1门禁不足以证明浮点安全；v2将双方检索规则锁为显式FP32逐元素product→sum→scale，绕开TF32矩阵乘。预存 `M_d=max_j|K_jd|`；令 `A=|s32|Σ|q_d|M_d`，`E=γ_(2D+1)A+FTZ绝对余量`，`B=|s32|Σ|q−q_old|M_d`。只有旧FP32边界gap的向下界严格大于 `2B+2E(old)+2E(now)` 向上界才复用。FP64 bound本身逐乘/差向外舍入且约简含γ膨胀；subnormal输入、非有限值、可能中间overflow均关闭证书。保证以所声明IEEE算术模型为条件，不声称平均softmax规则身份。[PyTorch数值精度说明](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html)明确FP32输出类型不保证矩阵乘内部使用全FP32；[NVIDIA浮点说明](https://docs.nvidia.com/cuda/pdf/Floating_Point_on_NVIDIA_GPU.pdf)解释dot-product归约与FMA的差异。
3. **最近工作**：Quest、HybridKV；[MM-ShiftKV](https://arxiv.org/abs/2607.22586)是prefill query shift，不能据此假设decode query稳定。精确排序加速可能已有通用MIPS先例，查新未穷尽。
4. **实质差异**：不是再提出dynamic retrieval；是保持dynamic baseline选集/输出不变时减少重复selector扫描。若证书近乎永不触发则直接否决此实现，不能调质量阈值制造命中。
5. **实验**：`lazy_retrieval/method` 对 `lazy_retrieval/dynamic`，逐token身份、证书命中、全扫描数、总selector/decode/e2e时间。固定长度16/64与自然EOS都报。门禁额外启用 `debug_selection_identity=True` 对每层每head每步全扫验证选集，记录checks/mismatches；该额外全扫与计时只用于门禁，正式部署计时关闭，不从部署总时长减去一个估计值伪造收益。
6. **成本**：0训练；完整视觉bank仍常驻，memory audit把bank+compact cache都算入。每步O(d)证书加控制分支，可能因小cache/松界而更慢。
7. **继续**：所有身份gates通过且真实命中与latency有改善，再考虑分块界；边界证书不能按QA答案调节。
8. **停止**：任何错误证书/输出不一致先判实现错误；无命中或开销更大则停止这一精确界，不证明所有时间复用无效。

## 18. decode视觉依赖变化驱动视觉KV退休

1. **问题/证据**：解码时visual dependence可能变化，但低visual attention不能证明视觉信息已进入text memory，也可能只是输出标点/语言惯性。旧QA短，实际是否有可用退休窗口未知；这正是首先要测的限制。
2. **假设/方法**：完整prefill、完整初始cache；原生decode最后层对已有视觉cache的平均attention mass≤0.1时，下一步永久压为固定prompt-query TopK。规则只看模型已生成文本形成的新query，不看标准答案；首轮阈值冻结，不在screen回调。当前实现只直接检验attention代理，不能将成功归因为“文本吸收”。
3. **最近工作**：[SIEVE](https://arxiv.org/abs/2608.10489)已有视觉内容进入text子空间的机制，LOOK-M已有视觉KV压缩。
4. **差异/未知**：测“何时可退休”的on-policy时间窗口而非prefill一次selection；简单attention mass是最小可执行代理。若要研究吸收机制，晋级后必须额外替换/消除generated-text KV中的视觉信息，且控制语言上下文破坏；本首轮没有这些干预，不能归因。
5. **实验**：`retirement/method` 对 `retirement/fixed,fixed_step=1/4/8`、立即KV压缩/full；在dev仅用无标签KV寿命/耗时锁定最近成本匹配fixed control，主面板同时报告完整曲线。只比较fixed_step=1会被更多KV访问量解释，不足以证明自适应。报告触发率、退休step、截断、自然答案长度、QA及总成本。0触发是有效结果，不算方法已加速。
6. **成本**：0训练；每步额外query/K读取，可能彻底抵消省下来的attention。当前mass probe未加入本step新key，明确这是已有cache代理。
7. **继续**：存在足够触发且质量优于同平均退休时机的固定策略、含额外读K仍有成本收益。
8. **停止/修改**：短答案无窗口、代理触发导致数值词/后续字段破坏、成本更高；只否定此代理，不否定text吸收一般现象。

## 19. 同页多问时，完整共享视觉prefix与query-specific压KV的交互

1. **问题/证据**：旧29证明V/DS可缓存但每问新LLM KV；单问R-res优势未必决定多问摊销边界。仍需真实不同问题，不可把相同问题重复作为工作负载。
2. **假设/方法**：同一image-first原生前缀KV只计算一次，每问从exact prefix继续自己的question suffix；各问随后做query-specific KV TopK。首问完整成本计入，prefix bank和各问cache都计显存。
3. **最近工作**：CONDUIT/VisMemo/自适应视觉KV复用。普通prefix caching完全已有；本项只是研究query compression在共享前缀下是否还值得做以及质量—成本边界如何变。
4. **差异/未知**：相比旧29共享层次从V/DS扩大到LLM KV；与公开工作尚无充分实质方法差异，优先定位为工作负载对照，不单独包装顶会贡献。
5. **实验**：`shared_prefix/method` 对 `shared_prefix/full`、fresh dense/原V-cache参考。相同页实际不同人工问题按预定顺序，1/2/4/8问总成本与每问QA；跨问题prefix命中、source SHA+prefix IDs身份门禁。
6. **成本**：0训练；首问全部native prefill，后问只question suffix；本实现若caller仍做fresh ViT，计时照实包含。cache bounded为每variant一张图，store bytes单列。
7. **继续**：在代表性重复问数下优于同样允许prefix reuse的R-res/学生，并有超出已有复用机制的问题。
8. **停止**：只有首问成本被遗漏才快、只有重复同问才有效、或简单full-prefix reuse已占据相同边界。不得把工程收益叫新压缩贡献。

## 20. 独立干预prefill文本污染与decode视觉记忆缺失

1. **问题/证据**：剪枝同时破坏文字contextualization和后续视觉cache；full/dense-keep/R-res分数不足以定位。当前最具体的未决因果解释之一。
2. **假设/方法**：运行同keep compressed prefill及dense prefill，再构造compressed-text KV + dense-visual KV；保留compressed第一token logits。对照compressed全部、dense prefill后只删视觉KV、full全部。
3. **最近工作**：CONDUIT/Rescuing Your Pruning及注意力恢复类工作已讨论state失配。这里提供明确二因素归因，不把两次prefill当高效方法。
4. **实质差异/未知**：避免将完整视觉KV插回后的收益全归因于省token本身；本轮是诊断候选，尚无deployable方案或新颖性结论。若后续方法直接照搬residual restoration则应停止原创主张。
5. **实验**：`graft/method`、`graft/hard`、`graft/dense_pruned`、full，固定uniform keep。按答案token长度分层；首token来源显式记录，因为单token答案无法被后续graft修复。
6. **成本**：0训练、graft方法臂两次prefill、完整visual KV占用；所有执行成本报告，**不能作为竞争力结果**。独立代码审查发现dense_pruned初稿多算了不使用的hard prefill，已在freeze前删去：该对照现在只付一次dense prefill，hard对照一次compressed prefill；不保留人为不利的参考成本。
7. **继续**：graft在多token真实答案稳定修复可支持decode可读性解释；dense-prefill-then-prune强而graft弱支持文本prefill污染解释，均只指导下一轮。
8. **停止/补实验**：样本都是单token答案或full本身错则信息不足；需要扩到独立长度更长任务而不是宣称机制无效。若两个恢复都失败，考虑位置/表示耦合与选集不充分竞争解释。

## 当前实现验证而非效果结论

`test_decoder.py` 使用安装的真实 Qwen3VLTextModel小配置、native DeepStack/mRoPE/SDPA：v1的42项CPU检查通过（5.91秒），v2另加入显式FP32误差上界/异常输入关闭证书和共享teacher-forced token数值门禁，共44项检查通过（6.21秒）。覆盖各机制与控制执行、native full-K身份、不同问题prefix cache身份、实际跳视觉计算与全算后冻结的身份、惰性检索与逐步扫描选集/生成身份、采样支持与seed身份、分子/分母无偏但比率有偏的枚举反例、集合向量选择确实不同于标量、全量raster身份、random遍历seed、退休固定步数、dense_pruned仅一次prefill，以及hook清理。

8B pilot_v1已产生18项门禁：17项通过，InfoVQA冻结计算臂在强制EOS后继续生成的第14个token出现分歧，但EOS前均为70%。根因尚待核实，不能直接称QA失败或直接认定仅数值误差。v2新增 `gpu_gates.freeze_numerical_gate`：相同输入token路径逐步比较logit max/RMSE、hidden max/RMSE/相对RMSE及argmax margin，再看自然EOS，并要求no-freeze/full-K null逐logit身份。上述CPU测试不替代8B正式门禁、延迟或真实QA，本文件不登记任何候选为“验证成功”。
