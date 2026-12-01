# 廉价视觉上下文替代：首轮机制与成本实验

日期：2026-11-16。用户已授权安排并执行实验。此协议在新面板模型输出产生前冻结；本轮不训练新选择器或底座。

## 研究问题与边界

在预训练 Qwen3-VL-8B 中，相同高清像素、保留位置和最终 K256 下，能否用独立低清视觉通路的逐层上下文，替代被省略高清 token 对保留细节表征的作用？这一问题尚未得到正结果，也没有建立新颖性。

M12/M13、idea_sweep #25/#27 的早剪/裁图/深度结果作为已有证据引用；不把这些比较重命名为新发现。TEVA/ARTA 已有粗细交互，Rescuing Your Pruning 已有后训练恢复和成本分析。普通粗细混合编码、feature KD、提前剪枝都作为对照或后续竞争要求。

## 数据

DocVQA、TextVQA、InfoVQA 原始 TRAIN，独立父文档/图像。最终计数：DocVQA dev2/screen40/confirm40，TextVQA、InfoVQA各dev2/screen100/confirm100，共486。最初计划每域202，共606；数据阶段审计完整Doc TRAIN有5272个父文档，旧实际/预留输入已覆盖5176，另9个旧inventory父文档继续保守排除，仅余87。因此在新面板任何模型输出产生前，将Doc固定为82，另5个不用；不放松排重，也不降低其余两域规模。该变化依据输入库存，非模型效果，原失败数据准备日志与来源快照保留于attempts；具体审计见data/doc_history_parent_audit.json。Doc样本量较小限制功效，不能据此得出通用无效结论。

所有 role 均在任何新模型推理前固定。保留完整人工答案别名或投票，不按模型正确性筛图。历史 manifest 的父文档、字节、RGB、dHash 近重复排除，具体历史覆盖、排除原因和来源 parquet revision/SHA 见 data audit。固定发布 shard 的方便样本，不是全 TRAIN 均匀样本，也不能排除底座预训练见过数据。

Screen 是机制探索；confirm 只有在冻结的 screen 决策 GO 后才自动使用。未晋级时 confirm 保持无模型输出，不训练、不选 checkpoint。不能用 screen/confirm 调整方案后仍称独立确认。过去13集已用于研究，只能作为后续冻结方法的公开扩评，另需新确认数据。

## 固定几何、输入与对照

- 高清为项目 stock smart-resize→square→1024 RGB，同一图各臂完全相同。细节保留规则是64均匀网格锚点加192个未选的像素方差高位置；只读取图像像素，无答案、teacher、完整高清特征或模型输出来选位置。所有固定选集臂共享原始空间位置和相同256个2×2 patch组。
- 低清上下文由同一高清 RGB 缩至256×256，产生64个merged groups/256 patches。它参与视觉编码但不额外进入LLM。其全部视觉计算、预处理及额外attention均计入实际成本；不能仅以LLM K256声称同计算量。
- full1024：完整高清原生V/三DS，无压缩参考。
- rres256：项目标准512px低清原生256 tokens，强速度参考。
- dense_keep：完整高清编码后取固定256，昂贵上下文参考。
- sparse_keep：直接在视觉编码前取相同256，后续所有视觉层稀疏执行。
- lr_context：上述相同细节patch，每层query读取细节自身和独立推进的低清上下文KV；低清上下文不接受高清细节反向更新；低清KV的空间位置映射回高清源图。
- zero_context：相同形状、相同低清计算，但注入的context KV清零，排除多加槽位/算子的影响。
- wrong_context：同域预固定下一个独立父图的低清上下文，不读取donor答案；仅机制对照，其额外donor准备成本不得冒充部署效率。
- mixed_context：普通粗细patch拼接共同逐层更新，作为已有粗细编码思路的可执行基线；不是官方TEVA精度复现。

均保留原生三个DeepStack输出、原3D mRoPE与每问新KV，greedy QA上限128；截断不从主分母删除。确定性无训练方案只跑一次，不把重复确定性推理当三个训练seed。

## 顺序、记录与GPU门禁

1. 数据、协议、代码、模型配置/权重stat和环境冻结；CPU测试与历史证据索引。
2. GPU门禁：全保留稀疏路径对stock视觉输出identity；K256稀疏路径对已有M13 L0一致；各臂V/三DS形状、有限值、K与位置/cache审计；普通粗细基线/逐层context实际执行计数；QA生成及cap1/16固定长度验证。
3. 独占GPU计时：每域2dev图，8臂，cap1/16，2次预热、3个配对block。输入hash、全部预处理、全部实际编码、选择器、prefill/decode都计入。固定1token和16token分别报告；QA自然生成耗时不代替等长计时。仅支持物理GPU0；每次正式计时前后检查其他计算进程，若出现竞争则原样记录被污染尝试、等待空闲再执行，不把污染尝试纳入正式计时。GPU进程检查本身位于计时窗口外。
4. screen240图×8臂=1920条QA，SQLite逐条提交、可按相同freeze续跑。运行异常保存失败状态并停止，不按结果删除难样本。
5. 只在输出齐全后计算预定决策并冻结。满足机制和成本条件才自动运行confirm240图×8臂=1920条；否则记录未晋级原因。

## 探索门槛

域内父图配对bootstrap10000次，同时报告域和三域等权macro的95%区间；原生Text投票、Doc/Info ANLS按现有官方实现。多重比较未校正，探索门槛不等同于论文显著性。

- dense_keep−sparse_keep macro≥3pp且95%下界>0，确认本面板存在上下文相关差距。
- lr_context恢复至少50%的正向dense−sparse差距，且lr−sparse95%下界>0。
- lr优于zero、wrong各≥2pp，优于mixed≥1pp，且最差域相对sparse不低于−2pp。
- 成本可行性：lr的TTFT及固定16token耗时均≤dense_keep的90%；相对R-res，lr准确率macro≥+2pp且TTFT≤110%、16token≤105%，或macro不降且TTFT≤90%、16token不增。数字是本轮预定投入门槛，不是顶会录用标准。
- 缺数据/错误/HOLD不算通过；机制不满足即STOP_THIS_SUBSTITUTION，不能否定一般上下文机制。机制成立而成本不满足则STOP_CURRENT_EXECUTION，不能先假设未来内核必然救活。

## 后续条件阶段

本轮机制与确认通过后，才准备同训练量普通KD/merge、最相关公开强方法的统一比较及训练协议。再通过才扩到多预算、第二底座和预定多数任务。此阶段尚未启动，不把待条件立项写成正在训练，也不承诺SOTA或顶会录用。

## 复现

`CUDA_VISIBLE_DEVICES=0 bash Qwen_vl/scripts/context_substitution/run.sh`

默认run：`Qwen_vl/outputs/context_substitution/run_20261116/`。状态 `status.json`、GPU门禁 `gates.json`、协议 `protocol.json`、逐次输出 `results.sqlite`、报告 `report.json/md`。旧实验输入、源码、权重和输出保持独立保存。
