# Research20：开放机制探索协议与20项候选登记

2026-11-16。分支 `codex/research20-open-space`。本协议在本轮候选QA结果揭示前编写；具体运行冻结以run目录的source/config/manifest SHA为准。本文登记实验定义，不把已实现、CPU门禁、排队或探索获益写成验证成功。

## 1. 已有证据与独立批评

已按要求先核查Git/新产物，再完整阅读389行[project_handoff.md](project_handoff.md)。逐项证据、竞争解释、仅具体载体失败及旧30项去重边界见[证据审计](research20_evidence_audit.md)。重要事实是：R-res在已有真实成本比较中很强；正常学习的bag学生存在；特定CF训练载体、fixed-keep廉价context替代、有限窗口dual oracle失败均不等于整个机制被否定。旧确认集已经用于研究判断，今后只能称探索数据。

两名候选构造者分别查原始来源；未起草候选的第三位审查者先批评机制、直接先例、推理可得信息和反解释，再修订。完整否决历史保存在[独立审查](research20_independent_review.md)、[编码查新](research20_prior_art_encoding.md)及[系统查新](research20_prior_art_systems.md)，不事后删除。

主要替换：原04 softmax读出拟合与13重叠；原05频率残差被Braco强覆盖；原08固定anchor ridge与04只是目标变化；原10投影距离并入07消融；原13value refit被Attention Matching直接覆盖，降为参考；原16跨层KV残差被DepthWeave/xKV/CORAL/Bellows强覆盖；原17普通动态检索改成精确惰性证书；原20跨层残差改成因果诊断。普通packing、Nyström/pooling、空间划分、量化误差反馈、重要性采样、prefix cache均不声称首次提出。

## 2. 最终20项完整卡片索引

每一项完整定义均包含八字段：①问题及价值；②本地支持/缺失证据；③假设、预期现象和可执行方法；④最近原工作及原始论文链接；⑤实质差异及未确认的新颖性；⑥最小实验、必要对照和指标；⑦训练/推理成本、难度和风险；⑧继续、修改或停止条件。为避免两套不一致的长定义，01–07/09–10逐项引用[编码卡片](research20_prior_art_encoding.md)，11–20逐项引用[系统卡片](research20_prior_art_systems.md)，08完整卡在下节。系统卡部分将①②合在“问题/证据”，并将⑧拆成继续/停止；字段内容没有省略。

| ID | 核心机制／作用对象 | 完整八字段定义 | 主方法与机制对照 | 真正新增信息／最强替代解释 | 首轮成本目标与新颖性风险 |
|---|---|---|---|---|---|
| 01 | 编码前保序像素packing、恢复源位置 | 编码卡E01 | source / packed，同源像素；R-res/full参考 | 同像素位置恢复效应；完整上下文丢失仍可能主导 | 实际只编码256组；packing先例强，位置因果结果才有信息 |
| 02 | 多视觉流独立assignment、共享接收位置 | 编码卡E02 | independent / shared / spatial / permuted | 同anchors下跨流对应关系；不是多一条DS或改teacher | 高清编码后K256，额外3流距离成本；多流压缩新颖性未定 |
| 03 | 每簇均值±主方向两个代表 | 编码卡E03 | principal / mean copies / source extrema / random residual | 二阶变化是否关键；原生extrema或任意扰动可能足够 | K256；合成token离流形，数值近似本身已知 |
| 04 | 视觉FFN只算代表、重建其余更新 | 编码卡E04 | interpolation / nearest / skip / full | 旧28未测未算位置更新恢复的真实QA；不是换跳层位置 | 保留1024输出，FFN真半行；插值成本与LLM主导风险 |
| 05 | V→DS量化误差反馈 | 编码卡E05 | feedback / independent / shuffled，同bytes | 跨不同注入流误差是否可容纳；普通量化不是新贡献 | 1024输出，真实3bit码流；目标为字节失真，不能报token加速 |
| 06 | 稀少跨空间区域连接端点保护 | 编码卡E06 | boundary / ordinary edge / degree / random edge | 无银标特征图关系假设；普通边缘/coverage解释 | K256；实际仅boundary启发式，无保割或语义保证 |
| 07 | assignment距离与原始载荷分开处理 | 编码卡E07 | deflated metric / raw / random / destructive payload | 公共方向干扰距离而非应被删内容；任意正则可能解释 | K256；PCA成本，metric normalization本身已知 |
| 08 | 压缩诱发末文本state的学习修正 | 下节完整卡 | seed11/23/37 / identity / mean / shuffled teacher | 压缩文本state能否由部署可得state预测；常数均值可能足够 | K256、FIT144/VAL36，rank32真拟合；仅首logit受直接修正 |
| 09 | 可变面积空间二叉细分表示 | 编码卡E09 | adaptive / uniform / V-only；random作补鉴别 | 空间预算结构而非四流score；SpecFlow已强覆盖划分 | K256；CPU树开销必须计入，先检验结构价值 |
| 10 | 视觉attention只压KV、保留全Q/MLP | 编码卡E10 | pooled KV / full / true harddrop成本点 | 保全高清query有无真实质量—成本价值 | 1024输出；普通KV pooling已知，可能仅省小段attention |
| 11 | signed attention响应集合抵消 | 系统卡11 | vector set / scalar / value norm / attention TopK | 集合抵消区别于单token重要性；近似influence已有先例 | dense prefill后K256；贪心selector可能极慢 |
| 12 | 簇内key方差校正softmax质量 | 系统卡12 | variance+count / count；零方差身份 | key logit异质性区别于单纯count；标准累积量展开 | dense prefill后K256；每步bias可能损失高效kernel |
| 13 | 非零尾部proposal、有放回采样校正 | 系统卡13 | weighted / count / no-weight同draw；TopK，3seed | 随机尾覆盖能否修复未知decode证据；不挑最佳seed | dense prefill；physical256、unique≤256；经典估计量不算创新 |
| 14 | deRoPE只改变选择几何，保留原K | 系统卡14 | deRoPE / rotated k-center / attention TopK | 相位是否误导内容多样性；空间coverage可能解释 | dense prefill后K256；k-center实现高成本 |
| 15 | 冻结视觉hidden、各层重投影KV | 系统卡15 | frozen / same-state full compute / full / hard prune | 停止视觉更新与撤销可读性分离 | 全视觉KV，省visual Q/o/MLP；skip先例强 |
| 16 | 原位置随token的因果遍历×压缩 | 系统卡16 | compressed/full × raster/snake/reverse/3random | 必须检验差分中的差分；一般重排质量变化不能归因压缩 | K256与full对照；原生拓扑分布偏移风险 |
| 17 | TopK稳定性的精确惰性证书 | 系统卡17 | certified reuse / complete dynamic scan | 保持同规则选集和生成身份，只省重复扫描 | full bank+compact cache都计；零命中/同步成本可能否定本界 |
| 18 | 生成后视觉依赖proxy触发KV退休 | 系统卡18 | mass trigger / fixed step1/4/8 / immediate / full | 必须排除只是访问更多KV；首轮不证明“文本吸收” | 自然长输出与触发率必需；SIEVE先例强 |
| 19 | 可共享视觉prefix与当前问题压KV交互 | 系统卡19 | shared+compressed / shared full / V-cache / fresh | 相比旧29共享到LLM KV；普通prefix cache是强解释 | 12页多问冷/热分报；新颖性目前不足，工作负载证据 |
| 20 | dense视觉KV插回compressed文本state | 系统卡20 | graft / compressed / dense-prefill-pruned / full | 二因素分开文本prefill污染与decode证据丢失 | **诊断候选**，两次prefill全付费，不作为高效方案成绩 |

不同K、分辨率、层数、阈值或loss权重只作上表所属机制的消融，不额外算候选。03近似输入特征分布，12近似attention归一化；02改变固定空间槽的跨流assignment，09改变空间单元；04省FFN轴，10省attention KV轴；07是pre-LLM特征度量，14是原生KV相位因果问题，后续若只能归为同一种归一化收益应合并解释。

### E08完整卡：压缩诱发的末文本状态传输

1. **问题及价值**：视觉压缩在prefill过程中可能污染文本状态，仅改善被保留视觉内容不一定修复首个答案logit。若这种偏移可由压缩状态预测，可在不恢复视觉token的情况下小成本修正。
2. **证据边界**：旧context固定keep显示上下文重要，但并未定位为文本state；当前没有部署修正效果。E20将提供独立因果诊断，但不依赖E20结果才执行E08。训练载体失效的历史要求有正常可学习对照。
3. **假设/方法**：仅用已曝光FIT144/VAL36的input-only视觉cache，分别运行dense和固定空间pool K256的原生prefill，采集最终normalized末文本hidden及dense−compressed差。FIT统计中心/缩放；固定rank32随机投影后ridge拟合，seed11/23/37全执行，ridge ratio=1e−3不按screen调。推理只从compressed hidden预测修正，再算首个logit；后续native decode与prefix KV不改。不是随机权重载体或只写训练计划。
4. **最近工作**：[Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248)、[Representation Engineering](https://arxiv.org/abs/2310.01405)已覆盖activation干预；[Rescuing Your Pruning](https://arxiv.org/abs/2610.33688)是剪枝状态恢复的强相关先例。普通hidden KD/回归都不是原创。
5. **差异及未决新颖性**：本最小版本具体学习由视觉压缩诱发、无答案的paired state偏差，而非行为prompt方向；但低秩hidden correction是否超出现有恢复方法未确认。仅末token修正是很窄的测试，不能声称全部文本state或KV已恢复。
6. **实验/对照/指标**：同一固定空间pool packet比较无修正、FIT mean delta、paired corrector、打乱teacher配对；三个固定seed全报。相同ridge载体用真实public hidden的已知线性目标作可学习阳性控制；其通过只证明数值训练正常。FIT/VAL状态MSE、真实QA、首token变化、修复/破坏与新成本分开报告；VAL不选最佳seed。若proxy好QA无变化，不叫成功。
7. **成本与风险**：180例各两次prefill用于teacher，已有ViT cache采集成本披露为历史复用，绝不当免费新训练；闭式solve仍是训练，记录秒数、参数、bytes和全部seed。推理新增低秩映射及首logit计算，全部计时。仅144例可能泛化不足，首token外错误不可直接修复。
8. **继续/修改/停止**：阳性控制通过且VAL paired residual优于mean/shuffle、真实QA净修复及真实成本有价值才扩大。阳性失败归实现/数值载体；VAL失败归本容量/数据设置；MSE改善但QA不变归当前末state载体证据不足；不能据一次失败否定文本污染假设。

## 3. 数据与隔离

- **主探索96父图**：已曝光Doc/Text/Info各16，共48；再取已曝光AI2D/ChartQA/POPE各16，共48。固定tag的SHA256 item-id排序，按父图去重；POPE预先8 Yes/8 No，不按预测挑选。主三域等权macro与三个侧域分别展示；不能看结果后删除失败域。每域小样本CI仅表示不确定性。
- **长QA探索12个bundle**：来自已曝光父页的真实人工问题，每页拼接全部三问，要求编号逐行回答；保留原各题答案，逐槽ANLS与整bundle全对、解析失败和自然输出长度分报。这是新prompt的探索，不能称原始单问benchmark分数。固定16/64 token只用于成本，不冒充长回答质量。
- **复用探索12页×3问**：同页真实不同问题，预先固定顺序；所有问随父页分组。第1问冷成本、第2–3问热成本和三问总成本分别报告。若改成4问，必须在首个候选预测前修改/冻结manifest与本协议，不能事后挑有利问数。
- **确认240父图保留**：来自context run原confirm的40 Doc+100 Text+100 Info。只读取身份元数据用于排除，不查看图/答案、生成或评分。最终候选、规则、预算和确认比较数量锁定之后才启用；本轮screen和历史confirm都不能重新声称独立。
- **训练**：仅E08使用历史FIT144/VAL36；记录parent/image SHA/source role。其他19项训练0；per-request拟合/selector/probe仍计推理成本。公开学生三seed训练来源与预算沿历史manifest披露。

新manifest、data_usage和每条预测记录父图、源item、图像SHA、prompt SHA、模型身份、实际visual count、cache作用域与代码版本。跨历史导入QA必须证明图/问题/提示/模型/接口相同；不能直接拼不同设置平均分，导入不计本轮新增GPU次数。

## 4. 统一质量与成本

竞争力参考保留full、R-res、EADP、bag11/23/37，以及适用的DivPrune/CDPruner/VisionZip类公开机制。它们在Qwen3原生接口的适配不是官方权重/训练recipe复现；原论文报告值不与本机结果拼成公平表。uniform/random/count/nearest/full-compute是机制对照。Attention Matching/value-refit为公开相关参考，不再计新候选。

真实生成质量用自然EOS，保留token IDs、原始答案、解析及本任务官方适用指标；按域报告修复/破坏及具体样本，不只平均分。first-token受dense prefill帮助的decoder方法必须明确，不能将KV256误称全流程只处理256视觉token。20永远标诊断，05单列实际bytes目标。

正式成本从fresh请求开始，包括processor/图像变换、selector/probe/位置处理、所有视觉编码、prefill、decode、pack/unpack与任何额外prefill。模型一次加载成本单列。QA可公平共享V/DS减探索资源，但这种cached调用不用于fresh延迟。正式测量无其他compute进程竞争，随机交错顺序、多个block；记录GPU/CPU/软件、污染标记、生成长度、TTFT、E2E和峰值allocated。显存占用不是吞吐代理。

同K用于局部机制比较；竞争力看实测质量—成本工作点。full视觉576/784点（输入边长768/896）与full1024、R-res256一起用于查找接近实测时间的参考，而非假定FLOPs相同就是同成本。04/10保全1024视觉输出；05保全1024；11–14/17–19可能有full prefill和额外bank，均如实披露。不存在匹配实际成本点时报告未匹配，不插值出未经测量的优胜。

统计用逐父图配对差、修复/破坏与域内父图bootstrap CI；多问/bundle内题目始终一起重采样，再等域macro。seed变化与父图采样不混为独立样本，报告每seed和均值/范围。20次候选比较易产生偶然胜者，探索CI不是多重比较校正后显著性；晋级需要效应、成本、域一致性与机制对照共同支持。确认时预先限制候选数和主要比较并调整推断，禁止最佳seed报告。

## 5. 阶段投入与运行状态

1. **pilot和门禁**：先3域dev测串行、batch4、双并发真实吞吐及token身份；各比较使用同shared视觉条件，formal fresh延迟另测。新机制先跑8B原生小门禁，CPU测试仅防接口错误。孤立side QA、长bundle和训练负载各自估时，不把小学生并发结论套到8B。
2. **锁预算后全20首筛**：用pilot实测调用时间乘实际catalog×workload数量并记录余量，冻结阶段wall/GPU预算、批大小、队列和arm定义。优先级决定顺序，不删除低优先级候选首轮资格。若资源上限触及，留下每项已执行/失败/未执行计数及续跑点；未运行不能写负结果或完成。
3. **证据驱动扩大**：先补实现/对照缺口；有净修复与机制证据者再扩既有240 screen、多K、多seed、必要训练与第二底座。不得20项一开始全部充分训练，也不得一次小样本未达资源门槛就宣称机制不可能。
4. **独立确认**：候选与超参锁定后才申请使用保留confirm；若当前仅诊断信号，不为了“完成”消耗确认集。此前资源投入、所有候选和坏seed公开报告。

新run独立目录；SQLite逐调用commit、唯一key恢复；失败单独落盘，旧结果和旧源不覆盖；每phase冻结完整依赖闭包、catalog、sourceSHA、config、data、硬件与日志。任何bug修复导致旧预测语义改变时开新attempt，不静默混合。状态表至少列20项的expected/completed/failed、QA/成本scope、实测GPU与wall资源、repair/break、替代解释、问题分类（实现/训练不足/机制不足/成本/新颖性）及继续/修改/补鉴别/停止依据。

## 6. 实施前映射检查记录

编写时已看到01–20 catalog、execution、表示/decoder/E08实现；CPU门禁通过不代表8B首轮完成。检查后主协调者已补E13各seed同draw的count/no-weight、E08各seed打乱配对、E18固定step1/4/8及E09 random树。reuse数据初稿代码`[:4]`看似四问，经核对源数据每页实际只有三问，manifest共36调用，与本协议一致。E01仅source/packed+R-res/full，本轮未测普通crop控制，不能报告已排除裁边解释；i01_source与i10_harddrop为相同输入相同计算，QA可按显式alias复用并记provenance，不能算两次新模型调用。

## 7. pilot_v2期间的只读执行审查

2026-11-16；本节仅记录静态独立审查，未更改正在冻结运行的代码，也未把待修问题写成已修复。审查版本：`run.py` SHA256 `9ac6d274ae20c9c76c4b08cf95f232fa0efa7391c59f5fbc5ebe5a4aa2e3ced1`，`execution.py` `6ad68eb5bb8b4946f2485191ee0f585c41cb754495e23c0b1da71514ea90c7d1`，`catalog.py` `bab99e0cf36ab2c01b5c0b91b76eea2e0d53c414de7a476984d79458db5ef643`，`feature_cache.py` `033b64734a4346abc0a4f34679cabf49b768c45316fe414a53f9483302c4fa39`，`decoder.py` `39968b16cf8ff2896f85098280c919a378d84467a489e1d78b2049b195a8fe18`。后续修订须另记freeze/attempt。

覆盖核对通过：screen为94臂＝15参考+79候选/消融，20个ID都存在。各ID臂数依次为`2,4,4,3,3,4,4,8,4,2,3,2,9,2,2,12,2,4,2,3`。bundle31臂×12页，multiquestion8臂×36问；默认正式timing50臂×6域×3block×3cap（1/16固定、128自然EOS），另warmup50次。它们是预定调用数，不是完成数。94×96＝9024个screen结果单元可包含384条严格匹配历史QA及明确alias；不得把这些复用单元计为新增推理。

核心机制映射与端到端总时钟没有发现遗漏准备、选择器、额外视觉编码、codec、额外prefill或prefix deepcopy。E08首次checkpoint读取发生在总时钟内，后续缓存命中不重复读取；训练teacher收集和闭式拟合另有台账。19在full/attention/shared-prefix之间提供了相同V/DS-cache开关，每arm先清空缓存，首问实际付费；cache命中仍核对图SHA及精确processor pixels。SQLite失败不写成功行、每调用commit和已有行不覆盖的基本语义成立，队列末状态明确不是完成宣称。

| 优先级 | 发现、证据与影响 | 正式结论前应处理 |
|---|---|---|
| P1 冻结/续跑 | `run.snapshot`没有base model metadata/weight stat；pilot_v2冻结表中还缺`model/divpruner.py`、`model/cdpruner.py`、`scripts/student_transfer/metrics.py`、AST读取的`utils/matching_util.py`及`dataset/utils/yorn.py`。仅校验已列文件无法阻止续跑时模型或评分依赖静默改变。 | 正式screen前增加模型身份与实际依赖闭包核验；训练状态收集的source清单也须绑定native模型实现。保留旧pilot freeze，不原地改写。 |
| P1 18成本公平性 | `decode_retirement`的fixed分支仍逐步计算Q/全KV softmax/visual mass，之后才按固定step触发；部署的固定step策略不需要这些探针。 | 固定策略的正式成本采用无probe版本；现有版本只能作为匹配探针的机制对照。不能用人为加重的fixed成本证明自适应速度优势。 |
| P1 19成本公平性 | `_shared_prefill(variant='full')`同样启用`capture_queries`，但full分支不使用probes。完整prefix基线本不需要选择器query重算。 | 提供无probe的full-prefix成本；保留带probe控制时明确其不是优化竞争力基线。 |
| P1 同路径重复 | 当前runner尚未实现已确认的`i01_source→i10_harddrop`QA alias，会把相同生成重新执行。 | 明确来源记录的alias导入或调度去重；计时可以按指定重复block执行，不能把QA重复称新增机制信息。 |
| P2 续跑资源记录 | multiquestion恢复通过直接`execution.run`重放已完成问，绕过`request`的独占检查、失败记录与资源计时；即使某页某arm全部完成仍整页重放。 | 完全完成组直接跳过；只重建未完成组所需缓存；重放遵守资源检查并单列实际恢复成本。原stored结果不应覆盖。 |
| P2 成本分项 | 01把query embedding分项写0，实际计算被总时钟及selector余项覆盖；E08首次checkpoint load在总时钟内却不进分项。decoder计入tokenizer.decode，common/E08总时钟止于字符串解码前。 | 总成本未因这些漏算模型操作，但分项不能据此解释硬件瓶颈；统一或披露字符串解码边界，单列首次corrector加载。 |
| P2 基线优化程度 | 02 shared控制重复建立相同V assignment四次；19尚无R-res/学生的同等prefix/V-cache多问工作点。 | 02共享矩阵成本若用于竞争力须只算一次；19目前只能说明缓存层级/问题压缩交互，不能声称胜过最强多问基线。 |
| P2 数据阶段门禁 | screen/bundle/timing入口本身不验证已通过的pilot门禁或已锁资源预算，可单独启动。 | 正式launcher必须绑定对应source的门禁与预算文件；若靠外部调度保证，保存这一证据而非宣称runner强制了门禁。 |

可披露而不应误报为失败：04/10仍将1024视觉输出送入LLM；05只降低码流bytes；11–14等dense prefill决定首token，短答案可能不给decode干预足够检验机会；15的BF16数值门禁与post-EOS强制续写必须分开解释；17保留full bank；20是双prefill因果诊断。正式timing只抽每域一个dev父图及seed11部署点，足以初估实现成本，不足以证明整个任务的尾延迟或所有seed成本。现report明确ledger wall不是GPU小时，也承认共享准备/恢复/失败等不全在ledger；仍应补运行级资源记录满足完整投入披露。


## 8. 正式首轮冻结前的执行记录

本轮没有把94个配置称为94个方向：catalog仍只有20个机制，其余是必要对照/seed。开发预跑v2实际完成94/94调用，无异常；三域24项8B接口/数值门禁通过，但15仍有非零BF16/算子数值差异，17证书复用尚零命中，二者不被写成机制成功。08已实际收集FIT144/VAL36共180对状态，三个rank32闭式拟合及阳性学习门禁完成；真实VAL误差较恒等高17%–22%，保留该负证据并继续原定真实QA。

成本审查已促成v3去除固定退休控制的无用mass probe、full-prefix控制的无用query捕获、count控制的无用方差/Q计算。模型snapshot、权重size/mtime（并非全权重内容hash）、metadata SHA和约650份依赖源由audit_sources纳入冻结与续跑校验。01 source/10 harddrop首筛QA以显式provenance alias复用，正式成本各自执行。完整多问页续跑直接跳过，部分页的cache重放单独记录资源。逐调用状态查询改为SQL COUNT，避免反复反序列化全部历史预测。

资源计划见run/resource_plan.json：screen9024条记录，含384历史QA与96同路径alias，预期8544次新调用；自然长输出bundle372次；真实12页×3问、13公平缓存/分辨率/学生参考臂468次；正式6域×3block×(fixed1/fixed16/natural128)共2700次，另50次warmup。由开发预跑外推的screen串行约90分钟仅是估计；先分配6小时模型进程wall，按实际活动记录复核。该wall不是GPU kernel时间。确认240图继续保留。

同图双路并发仅在实际候选的三域身份与吞吐门禁通过、且实测更快时用于无hook的纯特征臂。其共享wall/峰值显存按pair只记一次，不能作部署延迟。所有正式timing、特殊编码及KV hook串行独占。多问补齐R-res/bag11的fresh与V-cache参考，并增加R-res+prefix-cache工作点；first问、图像cache验证、prefix拷贝、额外驻留buffer均记录。

字符串解码边界的小差异单列披露：decoder总时钟包含tokenizer.decode，common/E08在token IDs准备好时截止；真实tokenizer对6/16/128/256 token各100次CPU测量的中位数0.010–0.064ms，不用于宣称低于毫秒的速度优胜。方法级阶段时间与总elapsed共同保留，总时钟优先。
