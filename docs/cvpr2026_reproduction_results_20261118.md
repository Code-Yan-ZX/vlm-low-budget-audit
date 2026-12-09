# CVPR2026 官方实现有界复现：HAWK 与 Hi-Lo 作者环境资格

2026-11-18。用户本轮明确要求寻找该领域 CVPR2026 论文并逐行复现，随后明确允许停止占用 GPU 的 Ollama。执行分支 `codex/research20-open-space`，HEAD `68e46b68`。既有 dirty、历史 handoff、旧推理源与输出保留。协议：[cvpr2026_reproduction_prereg_20261118.md](cvpr2026_reproduction_prereg_20261118.md)。

## 完成事实与证据等级

HAWK 当前官方发布实现的本地有界复现完成：96题×3条件=288主QA、216独立计时、14门禁、3暖机，共521次。2026-11-18北京时间15:34:04完成，worker exit0，post-load718.211秒／3600秒；模型加载另计49.045秒。全部自然回答正常EOS，无空答、截断或失败。没有训练、旧队列或下一GPU任务。

主分析 `analysis_hawk_v1` complete、0异常；独立重算288条评分、216计时及72条资源补充全部一致。独立源码/输入审查178冻结项通过，521条实际输入、位置、cache、输出切片和EOS复核通过。14次门禁包括最大实际输入N2255、stock/keep1首logits和输出逐位相同、真实剪枝重复相同、保留原生mRoPE和压缩cache、cap1/16实际长度。

这属于**当前作者公开实现可复现、局部质量成本行为得到验证**。没有重做离线head权重消融、组件因果消融、完整benchmark或原CVPR执行树，不是新方法或论文全表复现。

## 选择依据与逐项对应

- [HAWK，CVPR2026官方页面](https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_HAWK_Head_Importance-Aware_Visual_Token_Pruning_in_Multimodal_Models_CVPR_2026_paper.html)，[官方代码固定版本](https://github.com/peppery77/HAWK/tree/3af20714738cb339f687fd9d110a39b257418104)。主篇以离线head重要性加权第一层无RoPE文本→视觉QK选择分数；本轮不重新拟合权重。
- [Hi-Lo Prune，CVPR2026官方页面](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_Hi-Lo_Prune_Look_at_What_Youll_Lose_before_Pruning_with_CVPR_2026_paper.html)，[官方代码](https://github.com/sealost/Hi-Lo_Prune)。只检查作者FA2环境资格，不重复旧eager面板。
- 另核实了[When Token Pruning is Worse than Random，CVPR2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_When_Token_Pruning_is_Worse_than_Random_Understanding_Visual_Token_CVPR_2026_paper.html)及其公开LLaVA路径，本轮未选其计算，没有继续扩候选池。

HAWK Eq3–7、scorer/选择、生成状态、native evaluator与成本口径的源码对应见run内 `audits/hawk_paper_code_map_v1.json`。当前release在论文之后发布，保留作者逐头L2、ceil取整及V2/V3生成状态修正；正文未明确的实现细节没有被静默改成“更像公式”。作者离线校准不是零成本，本轮仅复用发布权重，未复现该一次性成本。

## 本地任务质量

Qwen2.5-VL-7B-Instruct，同一冻结快照，BF16/SDPA/batch1；采用作者native evaluator像素上下限1280/16384视觉token对应预算、max_new_tokens2048、原VLMEval提示与实际采样配置。三域各32不同父图，均是已暴露公开探索数据，不是独立确认集。原始TSV图像字节及官方prompt AST均复核，但未证明作者HF图片物化逐张相同。

| 数据集／原生指标 | Full | HAWK保留20% | 直接缩图参考 |
|---|---:|---:|---:|
| TextVQA／十票共识 | 94.06 | 90.94 | 81.56 |
| ChartQA／固定官方relaxed accuracy | 84.38 | 87.50 | 93.75 |
| RealWorldQA／本地exact matching，无外部judge | 68.75 | 68.75 | 53.12 |

分数单位为%。不做跨域总分或1pp非劣、显著性、SOTA声明。TextVQA保留原十票；ChartQA忠实ms-vlmeval0.0.18的 `process_line`，包括其预测/目标参数调用顺序，不混用另一版scorer。RealWorldQA保留原选项/文本匹配，未调用付费或外部judge。

相对full，HAWK的修复/破坏为Text0/1、Chart1/0、Real1/1；缩图为0/4、3/0、0/5。它们首先是原生指标变化，不能全部解释为视觉信息增减。

## 完整请求成本与资源事件

原216计时包括外部Ollama自动重载竞争，**不提供干净的三重复速度证据**。启动时GPU已连续空闲；Ollama随后于15:22:27重载，用户明确允许停止后执行 `ollama stop qwen3:32b`，timing75时已核空。未停止服务、桌面或其他进程，未补跑污染数据。

在尚未执行最后一轮时登记 `resource_analysis_prereg_v1.json`（timing135<144），固定选repeat2全部72条，仅作单重复描述，不按速度挑样本。保守窗口15:26:21.391—15:28:01.416，9条双侧覆盖遥测、最大间隔15.164秒，未采样到其他compute；这只满足采样资格，不能排除间隙进程、graphics、温度/时钟及残余状态。

下表来自该72条：各域4父图、各条件每图一次、固定16个新token的完整请求毫秒中位数，**不是自然回答时延或正式稳定加速比**。

| 数据集 | Full | HAWK20 | 直接缩图 |
|---|---:|---:|---:|
| TextVQA | 2123 | 1878 | 845 |
| ChartQA | 1983 | 1729 | 815 |
| RealWorldQA | 2401 | 2134 | 927 |

计时从开图前至回答解码同步，包括预算计算、processor、传输、完整视觉编码、选择、prefill及decode。轻量位置/cache观测hooks及首logits同步保留。后置诊断哈希、序列化及持久化不计入请求时延，但计入累计post-load边界；模型加载单列且不计post-load。与作者demo仅包generate的计时不直接比较。cap1、全部216、逐题值和allocated/reserved峰值均另存原始报告。

HAWK20实际K为ceil(.2N)；直接缩图按原图尺寸计算近似同视觉token预算，网格舍入后不是精确同K。例如Text计时图N中位1320，HAWK K264、缩图实际N247。显存allocated含常驻模型；reserved受allocator历史影响，不能声称80% token剪除就有80%整机显存节省。

## 失败例与解释边界

另存 `audits/hawk_failure_cases_v1.json`：按冻结manifest顺序，每类至多前2题，类A HAWK分数高于缩图、类B反向、类C full高于两者且未选过；不按视觉故事挑图，最多6题，不足不补。原图AI核对不是独立人工或官方judge，也不更改原生分数。

实际选出4题，C无合格题，不补选：

| 题目 | 三臂原回答（Full／HAWK／缩图） | AI原图核对 |
|---|---|---|
| Text37237，墙上紫色文字 | lavazza／lavazza／IDENTITA | 紫字为LAVAZZA；IDENTITÀ为另一区域红字，缩图答错目标 |
| Text37607，最上方货车 | toyopet rk75／toyopet rk75／TOYOPET RS3 | 原图车型为RK75，缩图型号错误 |
| Text35145，衣服上的文字 | up／bud／up | 衣服为UP，瓶身为Bud；HAWK答错目标 |
| Chart572，11%与7.2%的平均 | 0.091／0.091／9.1 | 平均9.1%=0.091，存在单位表示歧义；保留原0／0／1分 |

前三题确认输出内容/目标有错，没有证明内部具体哪些像素或token导致错误。第四题不支持把缩图收益全解释为视觉信息恢复，也没有证伪官方指标。RealWorldQA未在固定前2规则中入选，不替换案例以均衡数据集。

## Hi-Lo：停止于环境资格

隔离环境安装作者精确TF commit及utils；torch2.6无对应FA2.5.9.post1官方wheel，仅做一次原版源码构建。900.018秒硬上限时17/49编译项，未生成wheel，终止自有build进程组，环境准备总957.089秒。CPU原生processor导入通过，CUDA未初始化、模型未加载、0新GPU调用。不换FA2/backend、不携带旧eager未来边置零修复，不自动再编译。

这是**构建资源/时间资格未过**，没有新的Hi-Lo质量结论，不能用于否定原论文。HAWK初次安装av缺wheel及支持依赖补齐日志也均保留；这些环境问题与算法失败分开。

## 继续与停止判断

当前HAWK工作点停止扩跑，保留为可用官方强参考。此次实际观察支持“高清后剪枝与直接缩图有任务相关质量—成本权衡”：HAWK在Text/Real指标较高、完整推理成本明显高于缩图，Chart则缩图指标较高。不能据此说HAWK始终无效，或把token节省当端到端等比例提速。

HAWK论文要学习的是明确且可消融的“各head作用不同，区别加权是否改善选择”假设；本轮没有重新验证其因果贡献。已知高清编码开销、任务差异或数值格式问题也不自动构成新颖性。尚无新方法立项资格，不训练、不自动安排新GPU或候选扫掠。若未来恢复计算，需先提出独立于现有动态分辨率/选择文献的单一问题，并明确比较预算、完整成本和证伪门槛。

## 原始证据

run：`Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/`（本地归档,未入库:`Qwen_vl/outputs/cvpr2026_reproduction/run_20261118`）。

- `freeze_hawk_v1.json`（含完整权重字节SHA）、`freeze_hawk_v2.json`、`execution_hawk_v2.json`、导航/source snapshots。
- `hawk_attempt1/{gate,gate_checks,warmup,timing,qa}.jsonl`、`GATES_PASS.json`、`environment.json`、`status.json`；`gpu_launch_v1.json`。
- `analysis_hawk_v1/{report.json,report.md,scores.jsonl}`，`resource_analysis_v1/`，全部封口遥测与phase anchors。
- `audits/hawk_prelaunch_audit_v1.json`、`hawk_independent_results_v1.json`、`hawk_analysis_comparison_v1.json`、`hawk_failure_cases_v1.json`。
- `hilo_setup/environment_outcome_v1.json`、`preparation_v1.json`及完整环境/构建日志。
