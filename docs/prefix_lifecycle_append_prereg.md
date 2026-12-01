# 同一文档剩余题追加协议

日期：2026-11-16。用户最新指令“实验在跑了么 直接往里面去加呢”授权在同一研究主run追加有界推理；原24主QA已完成，不处于运行。此次追加不恢复训练、旧队列或候选搜索。

## 新增信息与样本

首轮仅6题，full质量不足可能包含小题样本与手工prefix接口两种解释。本轮先排查接口，再对同3份完整PDF的全部剩余官方题补齐，检验是否存在full能答、简单压缩却破坏的可定位细节。不是独立确认集，也不把已知失败题替换成成功题。

仍用官方Git d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384的1082题版本、原144dpi全部页面及native动态分辨率。3文档共23题，旧6题之外剩余17题（5/6/6），全部追加，按无gold的题目hash固定顺序。新manifest无gold、gold单独存放，不改旧manifest、pixels、源代码或结果。新数据路径为主run下supplement_v1/data，实际attempt为supplement_v1/execution_v1。

## 执行顺序与门禁

1. CPU核官方23题=旧6+新17、Qids无交集，完整PDF/page SHA与原run一致；全部新题的共享prefix一致，不只比较前两题；独立审查新包与总数。
2. 使用当前真实Quanto后端先过原CUDA pack/dequant/append/repack门禁。
3. 用stock原生完整model.generate、原全部页面和原prompt，对旧doc2/doc3的4题做greedy、自然EOS、cap128完整生成，逐token对比execution_v2已存full_bf16_prefix输出（显式校对EOS约定）。原始stock输出先落盘。这4次仅作接口诊断，不进入17新题质量分母。不一致先停止并保留，不自动修后重跑A，也不以此换新题。
4. 通过后为新17题做固定text-only负控，不用于删题或改选；全部四参考与首轮相同，给予相同共享prefix机会。
5. 每文档前2道新题做stock完整前向与共享prefix cap8自然生成对照；最大logit差≤0.5且greedy token一致，RMSE/KL仅记录，不改门槛。检查前不读取质量gold。每个文档共同prefill全部页面，不能逐页独立KV拼接。
6. 4bit为真实packed存储、读时反量化后SDPA，仍不称融合低比特内核；R-res为所有页各边减半；mean为全部V及三DS同2×2算术mean，保留原mRoPE代表位置、释放无必要源bank。模型、decode、原suffix均不调参。

## 数量、预算与记录

17新题×4参考=68条主自然QA（cap128，greedy，EOS正常，截断留主分母），另68条固定16token计时。额外4次旧stock接口诊断+17text-only+12次短identity生成=33次。总生成上限169，CUDA tensor gate不算QA。任意门禁失败则实际数量相应少，不把排队视为完成。

本次追加单独post-load预算900秒，含门禁、构建、量化、全部生成和计时；模型载入另记，若发生新编译，时间单列并计入900秒，不另补时。估计数分钟，不必用完预算。deadline与STOP_REQUESTED在阶段/调用边界及stock生成的每个新token检查，不启动超额下一调用；不杀其他进程。桌面环境时序只作探索。原主run381.50秒保守账保留，不挪入此新授权预算。

复用已隔离的依赖与已审CUDA12.6工具链，不改全局环境。旧run/core及失败字节保持，新包单独冻结。JIT build产物与科学source分开记录实际路径/SHA，Quanto显式build目录覆盖TORCH_EXTENSIONS_DIR的事实保留。执行前复制导航和协议入新attempt，运行进度可接手，只有一个ledger owner。

## 分析与决策

合并时报告旧6、新17和全部23三个清楚分母；文档仍只有3，不做总体显著性或非劣结论。主质量待人工核对，官方GPT抽取未执行；raw字面proxy、独立AI盲化参考检查均不能冒充人工/官方成绩。疑义保留，原始输出完整保存。

若stock旧题不一致，只能定位集成误差，不登记压缩机制负结果。通过接口后，若full仍很少能答，或R-res/完整4bit没有留下可解释压缩损失，则收束，不自动继续扩展。只有至少两份文档出现full明确正确、简单压缩明确破坏的具体案例，且完整4bit或普通prefix未已覆盖相应质量—实际成本需求，才足以提出下一条可证伪机制假设；这也不自动启动训练、GPU或候选池。保留该3份短token尾部对真实长文档/并发代表性不足的边界。

## 实际启动记录

追加execution_v1因root启动参数模型路径错误，在模型载入前停止，无loaded事件/0QA/0post-load消耗，记录保留。使用同一已审源码及正确本地模型路径的execution_v2于北京时间2026年11月16日21:03:30启动，runner PID3682694、monitor3682687；900秒预算不变。模型路径已验证目录、config及4份权重存在。当前是否通过门禁、完成多少主QA以该attempt的events/status为准，启动不代表完成。

## GPU完成记录

追加execution_v2于北京时间21:08:36正常完成，68主自然QA、68fixed16及33次额外生成齐全，post-load290.13秒，21:08:38监测确认exit0。4条旧题stock完整生成逐token匹配，6对新题cap8身份检查通过；运行采样中该A40进程最高29914MiB，GPU利用率达到100%，结束后模型退出。自动CPU分析21:08:37正常退出，但原append分析器因错误期待parent前两文档而标partial；实际登记且冻结的目标是第2/3文档，4条全匹配。保留原分析器和analysis_v2，修正验证读取冻结targets后另输出analysis_v3，不重跑或改写任何模型回答。

完成状态复核：analysis_v3已生成且complete；独立逐行复核68/68/33、169总生成、全部门禁和115项immutable源码/输入与snapshot SHA通过。旧partial报告由预期控制题集合错误引起，修正版读取冻结target并加强raw token来源校验，未改变任何回答、质量或成本数值；修复源码/错误报告另存，未新增GPU计算。
