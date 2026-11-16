# 新20方向：已有证据、重复风险与复用边界审计

审计日期：2026-11-16（北京时间）。本文件是新一轮探索的只读证据审计，不是新方法结果。审计前检查 Git，再完整阅读 `docs/project_handoff.md` 的389行，并核对最新 run 的状态、报告、SQLite 与现有运行接口；未启动GPU、未改旧源代码或旧产物。

## 1. 当前状态与可信度

- 实际分支 `codex/context-substitution`，HEAD `06dfdfd6`（`Archive November pruning experiments and evaluation evidence`）。已有未提交状态：handoff修改，context_substitution/idea_sweep源码及协议未跟踪。不能将handoff中旧Windows路径、`m1-data-scaling` 或旧PID当作当前状态。
- 最新有效产物为 `Qwen_vl/outputs/context_substitution/run_20261116/`。status已结束，screen 1920、timing 288，SQLite只读quick_check=ok，无confirm行。`stop`/`not_promoted`是明确预注册资源决策，不是运行缺失。
- 前一轮 `Qwen_vl/outputs/idea_sweep/run_20261115/` 已结束。SQLite只读quick_check=ok，screen9000、confirm3456、side768，共13224 QA；计时4068；systems706。28阶段均executed；30候选中的25–29只做机制调用。计数独立复核，但本次未重新评分全部历史答案，也未重新核对全部冻结SHA。
- handoff的早期S2/M1机制来自历史执行图。`docs/e0_native_baselines_prereg.md` §3明确早期剪枝wrapper丢失DeepStack并退化为1D位置；它们只支持对应legacy设置下的现象，不能直接提升为原生Qwen3结论。M2另有已标记的RoPE无效记录，必须排除。
- E0报告及M13报告局部仍有历史“in progress”/占位；现有原生接口门禁与后续完整运行比这些旧占位更新，但门禁不是公开方法官方权重/训练设定的复现证明。

## 2. 可靠支持、尚未排除解释、仅设置失败

| 现象与证据 | 可以支持的结论 | 仍开放的竞争解释／边界 |
|---|---|---|
| 原生冻结bag学生三seed在Doc/Text/OCR相对EADP B1的9个点估计均正，8个配对CI严格大于0；79,443 QA | 一个常规梯度监督学生可真实学习并迁移，适合训练载体对照 | 不能把对照收益记给失败的ordered_pair或multimode；新颖性尚未建立 |
| 13集整体学生仅TextVQA、InfoVQA的点估计优于R-res，R-res在所有正式面板更快 | R-res是必保留强参考；单纯减少LLM token但保留整幅高清编码有成本障碍 | 不证明任意低清都足够，也不证明所有训练压缩都不如缩放；域差异与提示、指标、图像尺度同时存在 |
| DocVQA数值32题学生接近满分，5349题全量却低于B1/R-res；后续bag版本改善 | 小面板/特定题型结论不能推广，监督结构和载体有重要影响 | 旧32题与全量的题型、指标、提示不同，不能只归因某一个因素 |
| paired验证gold-mask own相对swap +41.790pp；整集交叉68对仅8组失败 | 问题条件选集差异、局部集合相容性确实存在 | ordered_pair和multimode三seed未改善部署QA；并未否定一般query/多充分集合机制 |
| detail-allocation在55个full成功/R-res失败样本中54个已有single候选成功，目标single失败/dual成功为0 | 该有限12候选池的双区几何没有进一步投入依据 | 不是一般多区域无价值，也不是oracle为可部署上限；完整高清ViT/答案择优均额外付费 |
| context dense−sparse +8.294pp，LR−sparse +3.692pp CI[0.311,7.189]，LR恢复44.51% | 固定选集下的完整编码上下文有价值；廉价上下文有局部恢复信号 | LR−zero CI跨0；额外内容与统计分布效应未完全分离；固定keep本身可能严重漏选 |
| context LR−R-res −15.945pp CI[−22.462,−9.382]，TTFT慢54.2%、16token慢11.6% | 该版本无当前竞争力，应停止直接放大 | 不证明一般稀疏编码/上下文替代不可能；dense_keep也远低R-res，不能只优化编码器补偿 |
| 旧30的#8确认+3.003pp，macro CI跨0，Text收益集中、Info−2.111pp | 768可作成本/精度工作点与基线消融 | 分辨率不是独立新机制，不能声称稳定跨域改进 |
| 旧30的#10确认相对29FIT匹配子集+1.565pp，但绝对macro65.116低于普通全量学生72.604及R-res71.967 | 仅保留局部差分监督线索 | 数据覆盖不足、Info负迁移、多个比较偶然胜者都未排除；不证明有竞争力 |
| 旧30的#15上下文、#19均衡探索获益在确认变为−0.016、−1.241pp | 初筛获益需独立确认，不能仅取最佳探索结果 | 不能把一次小样本反转当作对应机制普遍无效 |
| CF训练六组保留样本及原图均为0，普通carrier能在训练原图8/8 | 当前carrier过拟合/泛化失效，不能解释方法对比 | 闭环挖掘vs静态难例尚未得到有效训练载体上的检验；全零CI不是算法等价 |
| VisionZip区域约束四问全对22/56与匹配anchor对照相同，单问+7/224 | anchor覆盖解释主要完整页面收益，仍有局部约束信号 | PPE位置随簇变；不能纯归因内容绑定，不是官方SFT复现 |
| LayoutLite诊断仅5文档10对，普通QA smoke 0/6 | 该OCR代理不足以作真实QA筛选终点，应HOLD | 不能否定局部奖励或当成8B/K256评价；50%保留下字面覆盖接近天花板 |
| CatchUp适配LTC 0/16，stale 2/16；attention effective比count 0修复2破坏 | 具体适配和校准配置无推进信号 | CatchUp基线过弱、DeepStack兼容问题与小样本限制，不是官方方法定论；mask自身也改变答案 |
| 旧训练GPU常驻单worker三job122.33秒，双worker161.60秒 | 在该cached小学生训练工作负载，串行常驻实际吞吐较好 | 不可推为所有生成/批处理工作负载结论；需要新工作负载小规模实测 |

## 3. 旧30方向的去重边界

以下按核心机制合并，不用配置数量充当新机制数量。新候选如沿用这些机制，必须明确新增鉴别信息；普通重跑不能另算新方向。

| 旧ID | 机制家族 | 容易重复的提议 | 真正新增信息的最低条件 |
|---|---|---|---|
| 1、2、4、8 | 输入采样与分辨率 | 换插值、补边、分辨率或预算 | 只能做统一基线/消融；若新的采样算子须隔离几何、像素量、编码成本 |
| 3、5 | 可训练输入变换/低清KD | 更换损失权重、visibility mask、普通KD | 需可学习对照和真实QA；额外编码、teacher成本必须计入 |
| 6、14、17（部分16） | 一致性/等变训练 | 图像平移、字段编辑、prompt改写各算一新机制 | 明确不同因果不变量，及真实合法干预控制；否则同家族消融 |
| 9、10、11、12、13 | utility teacher与监督定义 | 别名、负答案、词权重、可靠度、软边界另立项目 | 与普通teacher、同数据同载体比较，并证明新增信号实际保全关键证据 |
| 15、16 | 问题编码/角色表示 | 多一层文本编码、不同embedding | 区分语义绑定与额外容量/预训练表示；额外推理成本全计 |
| 18 | 预算条件排序 | 多预算、多K阈值 | 多预算本身是评价条件；非嵌套集合的因果价值需单独证明 |
| 19、20 | 数据分配 | 平衡采样、主动teacher | 相同teacher预算下的有效数据选择；不是标签数量等于GPU成本 |
| 7、30 | 风险预测与路由 | 预测低清失败、预测修复/破坏 | 不能重新包装普通cascade；需对比廉价置信度和常数预算策略 |
| 21、22、23、24 | 结构保全 | 组块、字段、路径、负证据 | 并非天然独立新颖机制；须证明特定语义关系与simple coverage不同 |
| 25 | 实际crop上下文 | halo、global+crop | 老120次机制调用可复用；需新增部署选择和成本/真实QA，不能重算旧诊断 |
| 26 | batch预算系统调度 | 按总token预算调度 | 已有离线oracle；新增可部署调度、批处理吞吐及尾延迟 |
| 27 | 浅层ViT剪枝 | 换剪枝层、同keep跨深度 | M13与旧27已做；仅层数变化是消融 |
| 28 | 稀疏FFN | 保留全attention、少算FFN | 已有机制初筛；须真实稀疏算子与端到端收益，不可只报FLOPs |
| 29 | 多问共享视觉cache | 缓存V/三DS | 已有72次身份检查；新增跨问压缩信息复用/摊销策略及完整多问工作负载 |

## 4. 数据使用与保留确认边界

1. 历史13个公开benchmark、旧32题pilot、paired test64页、detail-allocation384页、所有已跑screen、旧30 confirm144图，均已成为研究探索证据。可以继续逐样本分析或重用为开发面板；不能重命名为独立验证。
2. 旧30 manifest每域dev2/fit48/val12/screen24/confirm48，总402父图。fit+val180已用于teacher及众多训练/选点。若复用训练或开发，要记录源role和当前使用，不能认为“换方法”恢复独立性。
3. context manifest Doc dev2/screen40/confirm40，Info/Text各2/100/100，总486父图。SQLite没有confirm输出，保留240图（40+100+100）用于**最终候选和规则锁定后的确认**。本次只统计role数量，未检查这些confirm的答案、图像或模型结果。
4. 不要为新20个方向无谓消费新Doc父文档：此前保守排除后仅剩87，已分82给context并保留5不用。优先复用旧探索图；需要新确认时才更换来源/数据集并重新记录排重。
5. 拆分单位是独立父图/文档，所有同图多问、图像编辑、重编码和augmentation随父分组。byte/RGB/dHash和父ID都记录；dHash是近重复筛查，不等价于预训练未见证明。
6. 20候选初筛必须报告所有结果、修复/破坏及效应区间。bootstrap按父图、域内配对，macro等域聚合；多个候选的探索CI不叫校正后显著性。确认前锁定候选/预算/路由阈值/seed及主要指标，预先控制确认比较数量。

## 5. 可复用输入、接口与产物

| 用途 | 现有路径／接口 | 复用限制 |
|---|---|---|
| 原生加载与baseline | `Qwen_vl/scripts/paired_pruning/runtime.py`: `load_engine`, `baseline_keep`（full/rres512/random/b1/b2）, `low_resolution` | load不在inference_mode中，训练显式enable_grad；旧导入可全局禁用grad |
| 原生公开推理输入 | `Qwen_vl/scripts/idea_sweep/runtime.py`: `public_item`, `prepare_context` | 仅dataset/item_id/image_path/image_sha256/question五字段；stock与显式PIL采样可切换，验证实际视觉token与三DS |
| 原生生成 | `paired_pruning.runtime.generate(engine, ctx, keep, max_tokens, ignore_eos)` | 保持原生三DS、3D mRoPE、排序keep、新KV；结果保存原答案与token、位置/长度审计 |
| 原学生 | `Qwen_vl/outputs/paired_pruning/run_20261111/checkpoints/bag_rank__seed_{11,23,37}.pt` | 全seed报告；无答案输入；用`paired_pruning.models.load_checkpoint`和`idea_sweep.runtime.scorer_output` |
| 训练cache入口 | `Qwen_vl/outputs/idea_sweep/run_20261115/cache/index.json` | complete=true、180行（144FIT/36VAL）；以index.rows给出的**当前augmented路径及SHA**为准，不能假定都在rows/ |
| 无答案输入cache | 同目录`cache/inputs/*.pt`，index.input_rows列出180行 | 含四流feature、问题embedding、三seed分数、native prep/消息；可复用，但正式fresh E2E延迟必须计编码 |
| 已标注cache | `cache/rows/`、`cache/augmented/`；`features._context(row, device)`可重建生成context | teacher只来自fit/val；缓存有26.23GB、720个pt（含重复阶段存储），不是训练GPU驻留需求 |
| 已有训练对照 | `idea_sweep/run_20261115/checkpoints/`共66正式学生checkpoint；ledger与每job日志 | 新模型应先能降低loss并验证真实QA不崩溃，不能依照失败carrier得出机制否定 |
| 统计评分 | `idea_sweep.runtime.score_item`→`student_transfer.metrics.score_item` | Doc/Info原生ANLS，Text原人类投票；AST引入的VLMEvalKit评分依赖也应纳入新freeze |
| 持久结果 | `idea_sweep.storage.Store`，`calls(phase,item,arm,cap,block,payload)` | 单调用commit、WAL/FULL、唯一键续跑；新run目录和新source snapshot，勿往旧DB写 |
| 源码/输入冻结 | `storage.freeze_phase/verify_phase`及`paired_pruning.artifacts.atomic_json` | 依赖闭包需完整，现context旧freeze漏列间接metrics依赖，不能原样宣称穷尽 |
| 旧逐样本参考 | `student_transfer/.../evaluation/results.sqlite`等，以具体run目录内实际DB为准；最新两个run为顶层`results.sqlite` | 跨run比较必须先按图/问题/提示/预算确认身份；不能直接拼接不同面板平均值 |
| 排重工具 | `context_substitution/data.py`: `Registry`, `load_history`, `verify` | 避免调用prepare生成新面板来消耗确认数据；继承历史所有role及失败/预留记录 |

新实现应放独立目录并引用冻结旧接口；现有旧源码不能就地修改。新候选的GPU烟测要覆盖full-retain身份、mask/position、实际token数量、多流对齐、生成终止、无答案访问，以及任何新增算子的非平凡生效。工程门禁仅防止测错对象，不算科学结果。

## 6. 对下一批队列的独立审查准则

- 每候选只有一个明确主机制；尺寸/K/阈值/层数作为消融。同一基础机制的多个使用场景不自动成为多个方向。
- 首轮允许小面板，但每一候选至少需要可执行方法、简单强对照、真正区分核心解释的干预以及真实下游生成；若只做离线分析，应明确不满足该候选部署初筛完成。
- 已有强公开方法需区分“官方复现”“Qwen3接口适配”“启发式类比”。论文存在性、最新版本和差异由独立查新核验，不能从旧文档链接推定新颖性。
- 答案oracle只用于诊断，部署策略只能用图像、问题和自身中间状态；自生成答案可用但成本和失败回退全计，不能借gold估计收益后当策略成绩。
- 正式延迟避免其他compute进程；生成、训练并发策略各自小样本测量，不能继承缓存训练的并发结论。报告预处理、选择、额外编码、prefill/decode及冷/热复用场景。
- 如果强对照没有正常学习、原生full明显异常或方法未产生预期干预，优先归类实现/载体故障，不判机制失败。低功效初筛停止仅为资源决策。

后续20候选独立批评应追加独立文件，记录原提案、发现的重复/先例/混杂、修订理由和最终实验对照；不得事后删除被替换方向。

## 7. 新20实际冻结面板与训练集交叉审计

2026-11-16再次独立核验`Qwen_vl/outputs/research20/run_20261116/manifest.json`及旧`idea_sweep/run_20261115/cache/index.json`的input_rows。以旧训练manifest补齐身份metadata，不读取图像、不评分、不检查确认答案。实际面板为screen96父图、dev9父图、expanded288父图、bundle12父图、多问36题/12父图、保留confirm240父图；这更新了此前“预计8个多问父图”的草案。

| 训练role | 独立父图 | 对screen / dev / expanded / bundle / multiquestion / reserved confirm的交集 |
|---|---:|---|
| FIT | 144 | parent_id、文件SHA256、解码像素SHA256三种口径全部为0 |
| VAL | 36 | parent_id、文件SHA256、解码像素SHA256三种口径全部为0 |

FIT与VAL之间三种身份口径的交集也全部为0，且各role内部父图、文件与像素hash均唯一。index.input_rows与训练manifest逐行核对dataset/item_id/role/parent_id一致。完整来源SHA和每项交叉计数已落盘`Qwen_vl/outputs/research20/run_20261116/training_data_overlap_audit.json`，`zero_overlap=true`。

该结果排除了此轮训练与评价的直接父图/文件/像素重复，不证明近重复绝对不存在、不证明基础模型预训练未见，也不恢复这些历史探索面板的独立确认资格。bundle和multiquestion共享12父图是有意的不同工作负载，报告不得把它们当24个独立文档。
