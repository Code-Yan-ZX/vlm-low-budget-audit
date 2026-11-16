# 新20方向独立审查记录（实施前草案）

2026-11-16。本审查由未起草候选的独立agent执行，先完成`research20_evidence_audit.md`。以下评审对象为协调者口头给出的两版候选；编号改变与替换必须保留，不能把早期被否决版本删掉。**这份表没有将任何候选标成创新已成立。**

## 首轮数据设计

建议接受复用context screen作主探索：Doc/Text/Info各16父图，共48；将具体item_id按固定hash取样并在新预测前冻结，避免取manifest前缀时顺序/分片偏置。实际初筛仍是方便小样本，不是独立验证；有信号才扩到既有240 screen。原context confirm240父图不读取、不调规则。

建议追加已观察的AI2D、ChartQA、POPE各16父图作适用性侧面板，总首轮最多96父图。AI2D/Chart提供图结构与推理；POPE事先8阳性/8阴性及父图分组，样本过小仅暴露灾难性退化，不能对F1作强统计声称。无适用性的方向不硬混入macro，必须事先说明，而非看结果删域。历史全量预测可按相同题目/提示/模型核对后复用QA参考；新真实计时不能沿用其他run的机器时间。

decode退休/检索方向需要自然长输出的另一个探索工作负载；固定强制16/64token是成本测量，不能冒充长回答质量。普通短VQA零触发时必须报“没有检验机制”，不能把输出与full一致当成功。多问cache方向须有每图至少3道原人工问，所有变体按父图聚合；第1问成本和第2+问摊销各报，冷启动不能藏掉。

## 当前20稿的机制去重与实施条件

| ID/草案 | 独立判断 | 必要鉴别或修订 |
|---|---|---|
| 01 源坐标packing | 可初筛，高几何混杂风险 | 相同源像素与token数；原位mRoPE、packing后新位置、普通crop/resize分别控制。源坐标一致不能保证新视觉编码器上下文一致 |
| 02 多流非同构凝聚 | 可初筛，与旧四流teacher不同 | V/DS分开assignment须仍输出同长度语义对齐；共享assignment、独立assignment和shuffle assignment；否则仅是不同聚合算子的容量收益 |
| 03 二阶矩双代表 | 与12同属矩匹配但可区分作用位置 | 03若只分簇后两个代表，需同2K单代表/随机拆簇/一阶均值控制；独立性在“特征分布的多模态近似”，12是attention归一化误差 |
| 04 softmax读出拟合 | 可初筛，但与13高度相邻 | 应明定04优化输入V/DS/token embedding，13只优化固定attention keys下的value；若两者都只是拟合AV输出，应合并为一方向 |
| 05 高频搬运 | 当前稿直接先例覆盖风险，要求替换或重大修订 | 不能把Braco已做的机制改名；新版本应明确不同干预而非调高频权重 |
| 06 图桥保留 | 可初筛，但不能复刻旧23路径保护 | 证明保护的是图连通割集/跨簇桥，而非普通空间coverage；同度/同score随机边、近邻覆盖与已选节点数量匹配 |
| 07 度量载荷解耦 | 可初筛，可能只是现有metric normalization适配 | 固定assignment比较raw payload与normalized payload；再固定payload比较原metric与校正metric；无此factorial不能识别解耦作用 |
| 08 CUR重构 | 当前稿容易成为04替换拟合目标 | 要么合并04作为重构目标消融，要么改成不同可部署机制；“换Frobenius目标”不足独立方向 |
| 09 四路误差四叉树 | 可初筛，注意与02/03信息指标重复 | 主要机制应是空间自适应编码/分配，不是四流loss；须同分裂树的一路/四路、均匀网格、像素复杂度树及实际编码成本 |
| 10 首层投影几何距离 | 高度接近度量改造07，可先做明确诊断 | 若只是把Wk/Wv metric代替cosine，属于07的metric消融；保留独立方向需要不同计算阶段/可证明部署优势，而不是换距离 |
| 11 cancellation-aware coreset | 可初筛 | 单token删除影响近似a/(1−a)(v−y)，a(v−y)不是完全新原理。必须对比a、a||v||及同算量输出误差贪心；固定query头与预算；不能漏计获取全attention的成本 |
| 12 簇内key均值+方差校正 | 可初筛，高先例/成本风险 | 先验证对角协方差/qᵀΣq校正是否改善softmax partition；log-count与zero-variance身份必需。运行时完整d²矩不可把FLOPs节省当真实收益 |
| 13 固定keys、value ridge重建 | 与04可能重复，但若作用对象明确可区分 | 固定keys与mass、只解value；普通均值、最近值、同预算随机query/训练query控制；拟合当前问题与未来decode query不等，拟合误差下降不是QA改善 |
| 14 deRoPE分配、保留原旋转keys | 可初筛 | 原始rotated keys若完整保留，key bytes没有压缩；如只选代表则需同代表数postRoPE clustering对照。解旋→重旋本身不能恢复合并后每个原位的相位 |
| 15 冻结视觉h、每层重投影新KV | 可初筛，必须与BellowsKV/skip类区别 | 主机制是节省prefill的视觉query/MLP；旧层直接KV复用、整token skip、每层新KV分别对照。DS注入时机归本方向消融，不能另计16 |
| 16 原跨层KV残差 | 要求替换 | DepthWeave-KV、xKV、CORAL-KV、BellowsKV已直接覆盖跨层预测/共享latent/残差。仅移植到视觉不构成充分差异 |
| 17 动态query KV回看 | 原稿要求修订 | HybridKV已有dynamic head chunk retrieval。可研究“输出误差预算驱动渐进展开”而不是最高相似检索，但须进一步核对runtime-certified attention；普通budget阈值变化不够 |
| 18 文本吸收后退休 | 要求明确decode阶段与可逆性 | SIEVE已用text-subspace解释visual残差来剪枝。若仅照搬投影，不够差异；若针对新生成文本退休、证据重新需要时恢复，可与同保留量固定步退休、不可逆退休对照。短VQA触发率必须报 |
| 19 当前问题压缩可共享prefix | 可作工作负载研究，高工程既有覆盖风险 | full-prefix缓存、V-only缓存、每问重新压缩、共享压缩均给同样缓存机会；独立多问父图；方法贡献不能只写prefix caching，首次预处理必须全计 |
| 20 dense视觉KV插回compressed prefill | 强诊断、尚非部署方法 | 四格：dense/dense、dense-prefill+pruned decode、compressed/ compressed、compressed-text+插回dense视觉KV。额外dense prefill全计；若用完整dense cache修复，只支持文本污染/证据缺失的归因，不能当高效方法成功 |

协调者原始第二稿12为“key logit几何+value残差预算 vs 同rank SVD”，20为“跨层视觉KV残差编码”；它们还分别受到TraceKV与DepthWeave/xKV直接覆盖。现12/13/20已修改，上表保留这个修订历史。

**总体审查结论：**现稿比旧30明显扩展到KV和执行状态，但仍存在07/10、04/08/13，以及03/12的家族内拆分风险。尚有05/08/16替代未锁定，17需重大修订；因此不能把这一稿直接称“20个独立机制已经通过审查”。这些问题不妨碍先实现无争议公共harness、门禁、数据冻结和基线。

## 实测与方法解释的常见陷阱

- 若方法保留full KV作候选池并只选择attention读取，报告活动token、驻留KV bytes、总KV bytes三者；不能叫K256内存压缩。
- 如果在GPU上解压成完整KV再调用SDPA，可用来检验失真，但不能报告为已部署压缩内核的效率。重建buffer峰值必须统计。
- 所有需要全attention/QKV的selector，都计入获取信号的prefill以及重复QKV计算；QA共享cache仅是探索执行优化，不是fresh成本。
- greedy text生成中“自生成问题/答案”是推理可用的，但gold答案或gold择优不可部署。额外提问、draft、反事实forward成本全计。
- 当前小面板最多检出强信号，CI跨0不代表等价；一次stop只是资源决策。支持继续必须至少有非平凡机制触发、真实QA净修复、对照不能解释、成本路线有希望四者。

## 独立原文查新补充（已打开原始arXiv页）

- [HybridKV](https://arxiv.org/abs/2604.05887)：2026-04，按static/dynamic头分别使用text-prior pruning与chunk retrieval；直接压缩17普通动态回看的新颖空间。
- [TraceKV](https://arxiv.org/abs/2611.15569)：2026-11-11，on-policy calibration、sensitivity SVD与global rank；原12泛化敏感度lowrank不够差异。
- [xKV v2](https://arxiv.org/abs/2503.18893)：2026-05修订，跨层共享低秩子空间与selective reconstruction；不能只对比普通逐层SVD。
- [DepthWeave-KV](https://arxiv.org/abs/2607.06523)：2026-07，跨层共享basis、token残差及输出error probes；直接覆盖原16/20的普通残差框架。
- [CORAL-KV](https://arxiv.org/abs/2610.12514)：2026-10，video生成cache的跨层预测与量化残差；任务不同，但结构先例仍需承认。
- [BellowsKV](https://arxiv.org/abs/2610.35023)：2026-10，共享hidden latent再由各层读取KV；15不能只把每层重投影共享hidden命名新机制。
- [RI-Prune](https://arxiv.org/abs/2611.06047)：2026-11-04，多图query relevance、跨图对应与representativeness。独立审查者提出的备用“多图对应保全”因此撤回，不能拿来补数。
- [CalibQuant v2](https://arxiv.org/abs/2502.14882)：2025-03修订，视觉KV极低bit量化与校准；普通visual-KV quantization不作为16的直接替换。

SIEVE、Runtime-Certified等其他搜索命中目前仅为风险索引，最终候选文档须读其原文方法部分确认准确重叠，不能把搜索未覆盖当作新颖性证据。

## 修订后补充审查

### 16改为固定选集的因果可见性重排

接受进入探索，定位为因果可见性假设，不能声称已建立新方法。固定keep和V/三DS，蛇形/反蛇形/random同时重排LLM视觉span，但每个token仍携带自己的原始mRoPE。主鉴别是compression×order交互：`(compressed_snake−compressed_raster)−(full_snake−full_raster)`，不能仅凭压缩snake高于raster归因于剪枝。full随机重排与三个固定random seed对照要保留，不能按答案挑最佳排列。所有text/visual mask、position、DS和cache索引必须共同排列；decode位置取原完整序列最大位置，不能按新compact索引重置。

### 17改为惰性精确TopK证书

接受进入探索，研究对象是省去重复选择器扫描的精确等价执行，不是普通动态检索。旧query为q0，其第K与第K+1分数差为gap；当`2 ||q−q0|| max_i ||k_i|| < gap`（分数统一含或不含sqrt(d)缩放）时，旧TopK在新query仍成立。要求：使用实际postRoPE query；每个head单独正确界；新key/changed key/数值tie强制重新扫描；每步当前query仍重新计算被选keys的attention，不可复用旧attention值。float界留保守rounding margin，并与逐步完整扫描参考做选集/每token输出一致性；发生false certificate是实现错误。1024视觉KV很短，证书同步与branch可能比GPU topk还贵，命中率、selector时间与E2E一起报告；其贡献最多先作为执行优化。

### 13的新增直接先例

已进一步读取 [Folding Attention Biases into Keys](https://arxiv.org/html/2610.36520v1) 的§2–3方法：Attention Matching本来就保留部分keys、拟合非负mass/logit bias，并对values作最小二乘重拟合。因此13“固定keys再value ridge”不能仅凭与lowrank不同而认定实质差异。原实现可作为AM类机制参考，但若保留独立候选资格，必须明确新的问题和机制。该先例也进一步支持04/13不能靠作用层略不同重复计数。

### 额外替代机制的提案（尚未锁定）

一个比继续改变coreset距离更不同的候选是**压缩引起的文本状态传输**：FIT原问题dense/压缩prefill收集文本hidden差异（无需答案），小低秩corrector从压缩文本state及部署可得统计预测修正；推理只修正文本文义状态，不增加视觉token。必须有同参数普通KD、随机配对teacher、视觉feature KD、恒等控制，训练载体通过val学习与真实QA检查，跨mask/预算验证。其新颖性仍受普通后训练/activation steering先例约束；它的独立性来自改变被修复的计算对象和部署结构，不是新损失名字。

另一个候选是encoder只压缩attention的K/V landmarks而保留全部queries/MLP，区别于hard token dropping；需Nyström/attention pooling、全Q全KV、同token-layer算量的drop控制。它主要检验encoder上下文近似是否能避开稀疏查询表征漂移，不能只把普通Nyström适配叫新方法。

## 最终修订审查：允许20个机制进入首筛，尚无创新性结论

2026-11-16，在上述独立否决之后，协调者修订了04/05/08/09/10/13/16/17/20。本审查接受以下**20个可区分的干预机制/因果问题**进入首筛；接受的含义仅是可以各自执行有信息量的鉴别实验，并非20个原创方法。旧版本及否决理由仍保留在上文，避免事后消除不利审查。

| ID | 最终机制及与相邻候选的边界 | 首筛必须保留的反解释控制 / 独立风险判断 |
|---|---|---|
| 01 | 源坐标packing；改变被视觉encoder实际编码的像素布局 | 源位置/新位置、相同源像素与token量，encoder上下文变化仍可能主导 |
| 02 | 各视觉残差流独立内容assignment，固定空间锚 | shared/spatial/permuted；不能仅凭四流提高说学到跨流补偿 |
| 03 | 特征二阶矩由双代表近似 | 相同总代表数的一阶/随机拆簇；与12区别在输入特征分布，而非attention partition |
| 04 | 视觉FFN仅代表计算，按内容系数向全token插值更新 | full/skip/nearest；改变FFN计算对象，与10 attention近似不同；插值及selector全计成本 |
| 05 | 四流量化误差跨残差注入反馈 | 同byte独立量化/打乱残差；实打包解包、scales/metadata全计；只检验失真传播，不能声称token/FLOP节省 |
| 06 | 图桥保留 | 匹配节点预算/度/score与普通coverage；若实际仅boundary saliency，结果中如实降低机制声称 |
| 07 | 聚类度量与实际payload解耦 | 固定metric/payload的factorial；原10首层投影距离归本项消融，不另计候选 |
| 08 | 压缩视觉prefill后的文本状态传输 | FIT144/VAL36无答案dense状态；no correction/mean delta/随机teacher配对/训练阳性对照；本轮只修prefill末token，不能声称修复全部文本状态或KV |
| 09 | 可变面积空间单元的自适应表示 | 均匀空间划分/只V误差/四流误差；核心是可变空间划分，四流指标只是消融，与02固定空间锚不同 |
| 10 | 视觉attention只近似K/V landmarks，保留全Q及全MLP | full attention/同attention计算量的token drop；不是07换metric，与04改变FFN计算轴不同 |
| 11 | attention输出抵消敏感的coreset | attention/a\|v\|/同算量输出误差；全prefill成本不可遗漏；近似influence已有先例 |
| 12 | 簇内key方差修正softmax partition | count/无修正/零方差身份；校正计算真实成本；与03分布双代表不是同一位置同一算子 |
| 13 | 非零proposal的有放回重要性采样，去重后按count/probability修正质量 | 三seed同draw加权/无权/count/TopK；必须说明self-normalized ratio有偏，sampling attention已有广泛先例 |
| 14 | deRoPE后分配但保留精确原位旋转keys | rotated clustering、相同keys和token数；不能把解旋本身称信息恢复 |
| 15 | 冻结视觉hidden但每层新投影KV | same-state full-compute/旧KV/完整视觉更新；DS注入时机只作消融；Bellows/skip先例仍强 |
| 16 | 同选集原位置的LLM视觉顺序重排 | compressed×order与full×order交互；raster/snake/反snake/三seed random；不同排列不另计方法 |
| 17 | 惰性精确TopK证书 | 逐步完整scan选择与生成完全一致；成本比较必须包含证书与fallback，零命中表示未实现收益 |
| 18 | 新生成文本吸收后的视觉退休 | 固定步数/等驻留量；自然较长回答及触发率；短VQA零触发不检验假设，SIEVE先例明确披露 |
| 19 | 当前问题条件下压缩可共享prefix | full共享、V-only共享及无共享都给相同cache机会；冷启动/后续摊销分别计，标准prefix cache是强替代解释 |
| 20 | 向compressed prefill插回dense视觉KV | dense/dense、dense-prefill-pruned decode、compressed/compressed四格；因果诊断身份，dense额外成本全报，无部署优势预设 |

13的数学边界：对视觉key作m次with-replacement抽样，proposal p_i严格正，重复次数n_i。聚合logit质量项为`log(n_i)−log(m p_i)`；它令softmax分子与分母的视觉部分分别成为Hansen–Hurwitz无偏估计，但其比值不是无偏attention输出。未采样的text keys保留原质量，再与估计视觉质量共同归一化；不能先把视觉单独归一再错误混合。padding槽必须−inf，物理m槽与实际unique数分开报告；同draw无权/count是最有力的配对机制对照。三个seed均报，不挑最好seed。

08的首筛范围限制尤其重要：最终normalized prefill末token的修正，只能影响首个输出logit及由它引起的后续自回归轨迹；它不修复prefix KV、其他文本位置、后续decode hidden。若状态MSE改善而QA未变，只支持此特定修正载体不足，不能否定文本状态污染或更深层修复。可部署输入只来自压缩prefill hidden，dense状态仅是FIT/VAL训练teacher；推理不能读取dense teacher。训练与阳性控制、每seed参数与预算、状态采集时间单独记录。

总体仍有三类高风险：05/13/17主要可能成为已知数值/执行技术的特定适用性研究；18/19新颖性受强先例限制；20目前是诊断而非高效方法。允许它们进入首筛的理由是它们能揭示明确的新问题或排除解释，不能以“凑齐20个”为理由将初筛结果升级成论文贡献。
