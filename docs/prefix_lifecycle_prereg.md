# 多页文档视觉缓存资格实验协议

日期：2026年11月16日。状态：CPU数据及runner独立审查通过，执行前冻结为execution_v1协议；实际完成数量以该attempt事件为准。研究决策见[本轮计划](research_decision_20261116.md)。这是强参考与工作负载资格实验，不是新方法验证。

## 问题与授权范围

检验未知后续问题下，完整文档的共享图像prefix、真实packed低比特KV、低分辨率prefix和四流空间mean压缩prefix的质量及完整成本。用户已恢复本次有界准备与推理；训练、旧队列和候选搜索不启动。

## 数据

固定MMLongBench-Doc官方Git revision d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384的1082题与135文档版本。HF revision 2ff6aa9237fc777b6627dc57a486e9225ac5fb86有1091题，只记录版本差异，不混入题目。

本地项目外PDF仅在字节与官方Git blob匹配时复用。按官方144dpi完整渲染各页，使用当前模型processor的原生动态分辨率，盘点135文档名册，其中134份本地PDF与官方blob匹配并可统计长度，mi_phone.pdf缺失、不作长度推断。只从不超过20000视觉token、至少2页且至少2题的完整文档取样，不按答案、证据页、模型失败或旧预测筛选。当前满足条件3文档，全部取用；每文档按不含gold的题目hash固定2题。身份固定为0e94b4197b10096b1f4c699701570fbf.pdf（15页、16875视觉token）、2310.07609v1.pdf（10页、19610）、2303.05039v2.pdf（9页、17100）。data/manifest.json SHA256为03646ff57cb2da839276e32be30d823306872719662b678cff93851f5bb2940a。6题中2题跨页，不以此信息改选。

不能把本地已有其他项目的1073题修订标注当官方原版；本轮数据可能已有项目外曝光，按探索资格面板而非未观察盲测。独立确认父图不使用。模型pretraining暴露不作排除声明。

## 四个参考

|参考|构建与后续问题|必须计入的状态和成本|
|---|---|---|
|full_prefix_bf16|全页原生编码，完整有序LLM图像prefix建立一次；各未知问题从同一未污染prefix分支|processor、全部视觉编码、完整prefill、分支复制或恢复、问题prefill、decode、GPU与CPU驻留|
|full_prefix_q4|相同全页及顺序，真实后端packed4bit缓存；后续按实际接口反量化读取|量化构建、scale/zero与BF16残留、临时反量化、复制、峰值；释放不属于部署的full源cache|
|rres_prefix|所有页像素预算约为原生四分之一，保持全页和顺序；共享其完整prefix|全部处理与编码、真实token数、同等缓存机会；不是固定K256|
|feature_spatial_mean_prefix|每页merged视觉grid按2乘2分块，主V和三DS同算术mean；边界按实际元素数，无复制padding；代表位置预固定左上原mRoPE。共享压缩prefix|全部原生编码、mean与压缩prefill、分支读取；构建后释放full四流源bank，不能人为每问重算制造弱臂|

q4仅能称当前实现的packed存储加反量化参考，不能称优化融合4bit内核。理想融合低比特仍是未实测边界。使用独立target依赖，不升级旧环境torch或Transformers。CPU能力审查不通过时不伪造量化，不省略此臂后形成方法结论。

多页token用真实image-token mask，不把第一到最后图像之间所有文本当视觉token。主V、三DS和原生3D mRoPE采用一致索引；全部页面在LLM按文档顺序共同prefill。问题顺序固定，问题之间不共享答案历史。

## CPU和GPU门禁

CPU必须核验数据版本、PDF/page SHA、完整文档、无gold进入processor和selector、实际视觉token数、原生template渲染后prefix在不同题间完全相同、backend真实可用、参数与字节预算、冻结源依赖及独立审查。

全部6题另做固定text-only负控，保持问题与suffix，仅删除图像。负控不用于删题或换题；成功只能提示语言先验解释，失败不能独自证明视觉因果贡献。

GPU先在固定首文档的两题核stock完整生成与分支prefix的next-logits及实际短生成身份；核对DeepStack数量和长度、3D位置、cache长度和原prefix分支前后未变。数值门禁提前固定为first-position logits的max absolute difference不超过0.5，且自然生成最多8token（遇EOS停止）的greedy序列完全一致。RMSE与KL仅作记录，不事后设阈值或放宽0.5。此为BF16拆分prefill的有限数值与输出保真，不称逐位一致。q4单独验证实际packed存储和可用生成，不要求近似缓存与BF16逐位相同。门禁失败保留原尝试，修复另存版本，不覆盖失败。

## 规模与资源

首轮3文档乘2题乘4臂，最多24条主自然QA；max_new_tokens为128，贪心，截断留在主分母。额外调用上限12，独立计数；计划6次text-only负控加两题各fresh与prefix身份调用共4次，合计10次，不能算入24条主QA。固定长度计时只做cap16，每题每臂1次，最多24条，与24条自然QA分开；问题prefill结束即首token logits就绪，单列TTFT。首次后端编译和warmup如发生，阶段与成本单独记录，不能冒充稳态吞吐。

累计post-load3600秒，包含门禁、所有臂构建、问答和计时；载入及隔离backend编译另外记录，不得隐去。按单次调用边界检查预算并停止，不启动下一调用；超预算当前调用如需终止只作用于本run自己的进程，保留中断证据。单一ledger owner，逐次原子保存。

观察其他compute进程、显存和桌面竞争，不杀他人进程、不改显示配置。竞争期数据单列为探索，不能称正式可重复加速。没有可用资源时留下可续跑的明确状态，不无期限启动后台候选。

## 质量和成本

保存问题、原始输出、token IDs、实际长度、EOS、截断、逐臂数据身份、全部计时和状态。gold独立读取评分，不进入推理模块。官方GPT答案抽取不在本轮执行；直接原回答的官方字面metric只作proxy，另对24回答做固定rubric的盲化人工核对，不冒充完整官方评测。

真实质量报告逐问得失、full是否正确、text-only是否可答、文档全问正确率、简单参考修复与破坏；不从3文档做总体显著性或1pp非劣结论。人工核对按reference、answer_format、完整问题与原回答判断，歧义保留。

成本区分冷构建、问题到来后TTFT、自然整次请求、固定长度输出，以及会话总量。T_session等于首次处理编码和prefix构建，再加每问选择、恢复或复制、问题prefill及decode。GPU峰值、臂结束驻留、CPU bank、索引、metadata、复制和反量化workspace均报告。prefix源身份hash与研究审计放性能计时外，单列audit时间，并另报含审计walltime；不能把短序列减少审计开销算作推理优势。stock全模型门禁的双cache与临时像素必须在正式臂测量前释放并重置峰值。跨臂科研复用不得替部署成本免费。

## 决策

CPU或集成门禁失败时停止并记录具体原因。完整共享prefix已满足目标、源bank和重算没有成本余量、或full无法回答目标细节时，停止当前场景推进。若只有实现差异、弱probe或错误官方recipe，结果登记为参考修订。

仅当真实压力和强参考后的损失仍存在，且有部署时可获得的改进信号，才提出下一项机制实验。首轮结果不能自动触发训练、扩样本或第二轮候选池。

## 冻结与输出

父run目录为Qwen_vl/outputs/prefix_lifecycle/run_20261116，实际执行attempt为execution_v1；失败不覆盖原attempt。CPU独审decision.json已通过，11项native及8项analysis CPU测试通过。执行前把本协议、研究决策、现行入口和AGENTS复制到run的navigation_snapshot，冻结实际输入及代码依赖；旧handoff只记录当前SHA，不改字节。运行状态、结果和独立审查均留新run，不回写历史原始输出。

## 环境修复附录（v2启动前）

execution_v1因默认nvcc10.1不支持当前编译参数，在真实量化tensor门禁前停止，0QA，post-load约34秒。原attempt及snapshot保留。execution_v2只显式使用已有CUDA12.6、MAX_JOBS=2及独立编译目录，不变更科学run/core、数据或数值门禁；CPU编译资格通过不代表CUDA运行已通过。为v1预留40秒，v2 post-load上限3560秒，累计不超过3600秒。工具链版本、SHA与修复附录均在启动前留run记录。

## 执行完成记录（不变更门槛）

v2于2026年11月16日20:47:17完成24主QA、24fixed16计时及10次负控/身份生成。全部集成门禁通过，v2 post-load341.50秒，加v1保守40秒共381.50秒。原始events、冻源及每次失败均保留。[结果报告](prefix_lifecycle_results_20261116.md)登记停止当前面板、不自动续GPU。额外AI盲化参考核对明确作为辅助检查；预注册人工核对尚未执行，官方GPT抽取亦未执行，不能将AI结果标为完成这两项质量流程。
