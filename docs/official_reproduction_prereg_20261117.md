# 两篇官方视觉压缩方法的有界复现

2026年11月17日。用户在两篇选择与资格报告后明确要求“那去复现吧”，授权本协议中的环境准备、官方权重下载、必要实现修复、门禁及推理。不训练，不恢复PACE或其它旧队列，不增加第三篇方法。

## 目标与范围

复现Q-Zoom官方Qwen3-VL-4B checkpoint的实际行为与完整请求成本；对Hi-Lo官方Qwen3-VL-8B先做实现资格，门禁可靠才评测。本轮是原实现与公开评估recipe的小型复现面板，不是原论文全部数据集、训练或全部表格的复现。

原源码固定于 `outputs/research_reassessment/run_20261117/upstream/`：Q-Zoom `ff84b1188933a75b8b49b3dc4a7c8cffdf602329`，Hi-Lo `29265e3b13ef89ecfd2cbd8803f1678a2ce1bdb6`，保持字节。新代码位于 `scripts/official_reproduction/`，新run为 `outputs/official_reproduction/run_20261117/`。这两组路径均相对 `Qwen_vl/`。

## 数据与推理条件

TextVQA_VAL、DocVQA_VAL、ChartQA_TEST各96个父图／文档，每父最多1题，按question与parent的SHA固定排序选取，不按gold、旧预测或压缩失败选题。不访问预留240确认图。直接解码本地官方TSV原始图片字节至新目录，不做PIL重编码；记录原始源、已有物化图与SHA差异。公开GPU manifest不含gold；完整十票／答案另存CPU targets。该面板使用公开旧暴露数据，只作复现与诊断，不称独立确认。LMU TSV与作者lmms HF revision尚未逐行／像素核为完全相同，因此是官方实现加公开task recipe的小型评估适配。

Q-Zoom使用作者chat evaluator的任务文本处理与短回答提示、Qwen3原始base processor/tokenizer及官方阈值。自然生成上限Text128、Doc32、Chart16；batch1，保留EOS、截断、空回答和失败记录。Q-Zoom官方ROI开关伴随system prompt等设置差异，on/off整体比较不能单独归因ROI机制。

Q-Zoom五个条件：官方最终checkpoint ROI on，max576/min256；同checkpoint官方ROI off，同预算；原始4B底座max256、576、2304三工作点，min不超过max且最高256。原始底座revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`，Q-Zoom最终checkpoint revision `75ad1edb070c04d2a4e40a93235c4a1d904eec16`。最多1440条主自然QA。

Hi-Lo通过实现门禁后评测keep10%／20%，candidate30%、prune layer2、fusion0.3、topk0.1、threshold0.05，及同8B底座max256、576、2304三工作点，最多1440条主自然QA。作者没有发布完整benchmark harness、任务prompt或明确输入上限；本轮max2304的资源上限及统一采用Q-Zoom任务prompt／caps／原生metric（qzoom_task_matched）是公开说明的评估适配，不能冒称精确复现论文数值。native aspect ratio与动态token数保留，不强制K256。

## 实现资格

环境放disk2并隔离旧env，按作者版本准备；任何偏差单列。Hi-Lo未定义变量只在独立新版本机械修复并保留diff，不改固定源。先做真实tiny CPU模块与prefill/cache检查，再做8B GPU身份检查；若需要重新设计attention／decoder或算法定义不清，停止该方法，不把失败当科学负结果。

Q-Zoom按固定源码的prefill gate、条件ROI编码／插入、KV复用／回放及最终decode执行；不自行添加第二次完整答案生成。先检查载权重missing/unexpected keys、base原生生成身份、输入位置及门控状态。记录分支是否触发、实际视觉token和ROI；失败保留，不换题调阈值。

每篇集成门禁最多32次自然生成、含必要的短身份与重复检查。未通过不执行该方法主QA；另一篇不受其阻塞。门禁与warmup单独记账，不能混入主QA数量。

## 完整成本与预算

每篇选每域4父图共12题，按无gold哈希固定。五条件×12题×3重复×cap1与固定16 token，共每篇最多360次计时。固定长度只作成本比较，不计质量。每条件最多2次warmup；所有请求重新支付图像打开、处理、选择、encoder、ROI、prefill和decode，不跨题缓存视觉特征。模型加载和编译另列，首logits与固定长度请求总成本分别记录，显存报告tensor／allocator峰值并注明范围。

每篇post-load累计上限7200秒，包含门禁、warmup、QA、timing和可能编译；下载、安装与模型载入单列。最多2880主QA、720固定计时、64门禁、20 warmup是两篇都通过时的总上限；未通过的阶段按实际完成报告，不为了填满数量扩跑。每token检查停止与预算；不能越界后自动续队列。

只有一个GPU owner，模型／阶段串行，启动前读取GPU竞争情况；不结束他人进程。桌面GPU时序标为探索，不假装复现作者设备速度。每条原始输出在评分前flush并fsync，分析器故障不能丢掉已生成答案。输入、源码、实际模型和当时导航执行前快照冻结，绑定快照而不是可变入口live路径。

## 分析与停止

按域报告原生指标、逐父图修复／破坏、截断和完整预测；质量与实际成本前沿同时看，不直接跨4B／8B归因方法。小面板不支持1pp非劣或SOTA宣称；本轮不按成绩自动扩样。模型实现失败、评分失败、机制证据和方法贡献分开。

实现若不可靠，保留失败并停止对应方法；若强参考已覆盖质量成本前沿，登记停止对应问题构造；只有可解释的真实缺口、廉价路径与最近邻差异同时明确时，才提出一个新机制假设。此次不自动执行尺度交叉探针、训练、其它预算扫参或新候选。

## 首次I/O失败后的执行修订

Q-Zoom base attempt1在主QA前因ASCII默认文本编码不能保存Unicode回答而停止，post-load30.54195秒：12次门禁、6次warmup、19条已持久化timing，另1次timing生成完成但落盘失败、原输出不可恢复。它是执行失败，不是模型或质量负结果。旧源码、协议、日志和事件保留。

执行v2仅显式UTF-8写入、复用已通过门禁及已持久化timing、续跑未完成请求；模型、算法、输入与正式条件不变。重载模型每个base臂额外1次恢复warmup（共3）单列；落盘失败的1次timing算实际计算、不算有效结果。方法7200秒总post-load继续累计，主QA与有效计时目标不扩张。修订在下一次GPU载入前冻结于 `protocol_qzoom_execution_v2.json`。

## Hi-Lo实现资格的实际版本

Hi-Lo最小v2另修一个已CPU复现的因果边界：当fusion subset全在当前query之后时，有限最小mask值会使subset softmax均匀，产生未来贡献；v2只将严格未来的boost置零，合法边权、选集、top-k、threshold及fusion强度不变。原发布源、v1及各失败／通过记录均保留。正式运行限定eager；固定作者TF commit配本机torch2.10，区别于作者torch2.6／FA效率环境，全部结果标为最小因果修复与评估适配。

8B GPU身份门禁先后加载stock与keep1/fusionoff，共4次cap8生成。固定输入／输出token和cache长度逐位一致，首logits最大绝对差≤0.5（另记是否逐位相同）；阈值在GPU输出前冻结。每模型post-load120秒、整脚本600秒，上述时间计入Hi-Lo7200秒账本。成功凭据才允许后续主阶段，详见 `protocol_hilo_execution_v2.json`。

## Q-Zoom条件分支的阳性控制

trained attempt1完成8次普通门禁，两个固定输入均按官方阈值选择低清路径，重复输出一致，但因未覆盖ROI插入而停止，主QA0、post-load4.35965秒。执行v3复用这些门禁，在同一固定首图仅作2次cap8固定长度阳性控制：暂把Engine的high_res与ROI阈值设为0，检查crop编码网格非空、视觉token实际增加和cache decode；finally恢复官方0.10／0.15，再以原始cap8复核默认输出逐token一致。控制不计质量、定位或正常路由触发，主QA不改阈值。若仍不能插入或执行cache，不换图／继续调阈值，停止Q-Zoom方法阶段。总门禁仍在32次内，时间累计扣账；v3在控制执行前冻结。
