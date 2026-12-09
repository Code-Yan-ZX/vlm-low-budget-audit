# 多页视觉缓存首轮资格结果

日期：2026年11月16日。对应[研究计划](research_decision_20261116.md)与[执行协议](prefix_lifecycle_prereg.md)。这是强参考资格检查；没有提出或验证新方法。

## 完成与核验

固定3份完整文档、34页、6题；四参考共24条自然QA，另24条固定16token计时及10次负控/身份生成，全部完成，无缺失、重复或生成截断。execution_v2于北京时间20:47:17完成，监测进程正常退出。

execution_v1因默认nvcc10.1编译失败，0QA，原记录保留；v2仅使用已有CUDA12.6，真实CUDA pack/dequant/append/repack及root bank未变门禁通过。两题stock模型与分支prefix greedy序列相同，maxabs logit差0.28125/0.3486328125，均通过预定0.5，不作逐位等价声明。

v2 post-load341.50秒，含首次JIT205.56秒；为v1保守计40秒，累计记账381.50秒，低于3600秒。模型载入v1约6.12秒、v2约5.41秒另记。11项native与8项分析CPU测试通过。训练、旧队列、候选池均未启动。

## 本机探索成本

构建取3文档均值；warm问题取6题固定16token调用均值。每份会话为冷构建加两次fixed16问题请求。以下不含统一模型载入或首次后端JIT；它们在上文总预算中单列。TTFT为问题prefill后首token logits就绪代理，不是网络端到端TTFT。

|参考|冷构建秒|warm TTFT毫秒|固定16token每问秒|两问会话秒|prefix驻留GiB|臂峰值allocated GiB|
|---|---:|---:|---:|---:|---:|---:|
|完整BF16共享prefix|8.61|161.7|1.022|10.65|2.322–2.696|21.27–22.06|
|完整packed4bit共享prefix|8.69|193.4|1.518|11.73|0.653–0.758|19.60–20.13|
|R-res共享prefix|2.29|75.3|0.751|3.79|0.590–0.682|17.61–17.81|
|四流2×2 mean共享prefix|4.79|75.7|0.756|6.31|0.590–0.708|19.60–20.13|

4bit的tensor驻留约为BF16的28.1%，但完整反量化到SDPA的当前实现warm查询更慢；不能称融合4bit kernel，也不能把该慢实现外推为低比特机制无效。模型权重、构建临时状态及活动问题分支使总峰值并不按KV压缩比例下降。不可将共享storage的branch与bank机械相加。stock DynamicCache在append时会torch.cat出活动分支的新prefix副本，当前分支延迟与峰值也不是paged共享缓存的部署下界。

R-res在这3份文档的冷构建约2.29秒，mean仍需全原生视觉编码、约4.79秒。两者warm成本接近；固定mean后保留完整四流、逐问重算会是额外弱对照，本实验已避免。桌面图形竞争及单次时序未消除，不能据此宣布正式加速倍率或服务吞吐。

## 质量边界

完整官方GPT答案抽取未执行；原回答字面proxy分别为27.95%、31.88%、27.95%、8.50%，不能当官方成绩。full与q4在figure问题上的同义输出长度变化即可改变proxy，因此q4的较高proxy不构成质量收益。

额外完成独立AI盲化参考核对：只给问题、reference和匿名输出，没有提供arm映射或raw events。它不是预注册人工核对，也不是官方judge；人工步骤仍未完成，形状类别及地点粒度的歧义保留。

|参考|明确正确|明确错误|歧义|
|---|---:|---:|---:|
|完整BF16共享prefix|2|3|1|
|完整packed4bit共享prefix|2|3|1|
|R-res共享prefix|3|3|0|
|四流2×2 mean共享prefix|0|3|3|

全部text-only负控均回答Not answerable，字面proxy为0；这不能单独证明每题的视觉因果贡献。未按该结果换题。完整BF16在数值差问题答0.02而reference为0.45，另两题拒答；q4和R-res也没有修复这些错误。原生参考本身质量不足，当前6题不足以识别一个重要的压缩专属损失。

## 决策与停止

不从本轮进入新压缩机制、训练、扩样或下一批GPU。先前P1只是条件保留；本面板未满足继续立项门槛：full可回答的有效对照题少，R-res未呈现明确质量损失，单会话完整prefix峰值约21–22GiB亦未形成A40容量压力。mean退化是此构造的结果，不能否决一般可学习压缩或视觉记忆。

资格面板只有134份可核PDF中不超过20000视觉token的3份短token尾部，不能代表全部长文档、高并发、带CPU offload的部署。更长文档上的问题资格仍未决定。下一项工作先做CPU/文档像素核对：检查full失败与歧义题的页面可读性、标准答案及回答粒度，明确是否存在full能答且简单参考破坏的案例。无需立刻再耗GPU；不得根据本轮失败样本替换成“独立确认集”。若以后提出更长文档或并发新场景，须另写真实压力、完整量化强参考及有界协议，不自动续本run。

独立反方审查亦建议不立刻追加GPU；见最终成本/决策审查（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/audits/independent_cpu_v1/final_bounded_cost_review.md`）。

## 原始证据

- 完整分析、逐题输出与成本（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/analysis_v2/analysis_report.json`）
- 均值、范围与AI核对解盲映射（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/analysis_v2/derived_summary.json`）
- AI盲化核对原件（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/analysis_v2/independent_ai_blind_review.json`）
- 执行与原始events（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/execution_v2`）
- CPU与运行前独立审查（本地归档,未入库:`Qwen_vl/outputs/prefix_lifecycle/run_20261116/audits/independent_cpu_v1`）

科学源码和输入115项live SHA均未变；127项freeze副本均匹配。Quanto显式使用隔离runtime_deps下的cuda/build，覆盖TORCH_EXTENSIONS_DIR；4项JIT生成文件变化单列，实际.so与.o SHA记录于postbuild审计，未回改v1/v2freeze。历史handoff字节和用户既有dirty保持。
