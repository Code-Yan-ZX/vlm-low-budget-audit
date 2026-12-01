# R-res 两条修复思路：训练与全量评测协议

2026-11-19，北京时间。用户在讨论低清读出修复与高频残差后，明确要求“可以实验去尝试一下，直接跑全量的数据集吧”。本协议落实为两个独立候选及各自匹配对照；此授权覆盖必要训练和全量评测，取代此前不启动新 GPU/训练的讨论边界，不恢复任何旧候选队列。

## 问题、条件与归因

统一使用当前 HAWK 全量的 Qwen2.5-VL-7B-Instruct 固定权重、作者本地 Transformers 4.52.0、BF16/SDPA、原生位置/cache、相同 processor、提示与生成参数。R-res 使用该 run 的 rres20 原生动态缩放：根据高清原生几何计算 ceil(.2N) 像素预算；实际低清 token 数受原生网格取整影响，不宣称严格等于高清剪枝 K。

| 条件 | 实际操作 | 对照意义 |
| --- | --- | --- |
| rres20 | 不训练，完整低清编码/解码，原生 keep-all | 新 run 内重跑的主参考 |
| qk_targeted | 离线按 TRAIN 校准集的低清与高清答案 CE 梯度，比较各 GQA 组归一化 abs(activation×gradient)；取低清减高清敏感度最高的8组。只训练这8组的 Q/K rank8 LoRA，部署时合并权重 | 分辨率敏感读出适配候选；不是因果头消融或 Seen but Unsaid 的官方复现 |
| qk_random | 固定 seed，逐层选择数量与 targeted 完全相同的随机 GQA 组；相同结构、数据、顺序和更新数 | 排除普通定向小参数训练和层选择优势；可能有随机重合，明确报告 |
| frequency_hf | 从原图按低清网格的2倍高宽采样，提取有符号 H/V/D Haar 残差，依原生时空/merge顺序打包，以 rank16 小投影加到原生 patch embedding 后；一次低清 ViT，不新增 token | 编码前原图残差信息候选；明确使用原图额外细节，不是相同低清像素的信息恢复 |
| frequency_lf | 从同一原图缩至低清高宽，以规范化 RGB 重复三份，使用完全相同的小投影及训练 | 区分高频输入与普通低清输入适配；HF/LF 预处理成本分别实测 |

7B 实际布局为28层、28个query头/4个KV头、head_dim128。一个GQA组为同层7个Q头和1个K头；8组对应56个跨层Q头实例、8个K头实例，Q/K LoRA参数各臂共524288。选择器仅训练离线使用，部署不计算梯度、校准或完整高清 encoder。不能把稀疏头适配简单等同于“模型完全免训练”。频率模块参数按实际 vision hidden 维度记录。

## 数据、训练与选点

评测完全沿用现有 HAWK run 冻结输入：TextVQA_VAL 5000、ChartQA_TEST 2500、RealWorldQA 765，共8265题/5437父图。manifest、24图计时面板与私有 targets 逐字节复制，不改评分与题目。

训练仅用官方 TRAIN：本地 lmms-lab/TextVQA revision `9c0699cd19768ac5ab97568f6b3cbac4c0062884` 首TRAIN分片，及作者 ahmed-masry/ChartQA revision `af8b6f5c08c95085271561c2a3f9d15f2b5a9031` 首TRAIN分片 human 部分；不取 augmented。Text/Chart 各256 fit、32 val，总512/64个独立父图；每域16校准题从fit内按hash选，共32，明确复用训练集。所有分割对本次评测和240保留图的原文件/RGB SHA及可解析父身份排重。优先避开可核实历史使用图；无法解析的历史身份及底座预训练暴露不能排除，见 preparation_audit.json。

训练目标为原人工答案序列的 CE（包含 im_end），TextVQA 使用十票多数答案、平票字典序；原十票完整保留。评测仍使用原十票共识分，不能把训练单答案转换为评测单答案。无需虚构人类可读性、因果局域性或负答案标签。

四个训练条件固定 seed20261119、batch1、AdamW lr1e-4/weight_decay0、clip_norm1、3epochs，共各1536更新/累计6144。random.Random(seed) 对每个 epoch 的完整fit索引重新 shuffle，四臂共享同一1536步名册。每256步及最终点评估全部64 val，以部署合并状态的平均答案 CE 最低点选一个 checkpoint；不按TEST准确率、最好seed或任务选择。一个训练seed属于探索性比较，不能代替多seed稳健性。最新断点每64步保存，固定顺序、optimizer及CPU/CUDA RNG恢复；不可把恢复后的验证分冒充初始验证分。

视觉与语言骨干保持冻结。QK更新仅在指定投影的低秩参数；频率更新仅小投影。训练允许原生非重入gradient checkpoint，推理不使用。模型合并后权重行以保存的原行恢复，不能通过BF16减法近似还原。checkpoint、训练轨迹、验证明细、实际更新次数与耗时分别耐久保存。

## 执行顺序与完整性门禁

当前HAWK全量任务继续，不停止它或其他GPU进程。新CPU队列等待GPU无compute进程、至少38GiB可用且连续两次观察满足后启动。新任务独占执行：加载→接口门禁→离线校准→四个固定训练条件→五臂全量计时与QA→CPU报告。没有基于小面板准确率的筛选晋级；只要实现/数值门禁通过，四个训练条件全部进入全量。

GPU门禁至少覆盖三个任务及最大原生网格：零初始化 QK/HF/LF 与原生 rres20 的首logits及固定16生成身份；原生网格、实际token数、mRoPE/prefix/cache、生成长度和一次低清视觉编码必须成立。CPU包含真实tiny Qwen native CE与答案位置、非重入checkpoint梯度及冻结权重测试；CPU通过不冒充真实7B GPU门禁或训练完成。真实训练逐步验证有限损失与非零adapter梯度。接口/OOM失败先保留源/日志，失败不是对方法的科学否定。

主QA为8265×5=41325，另24图×5条件×2长度(cap1/cap16)×3repeat=720正式计时、5暖机及有界门禁。自然回答cap2048，同旧HAWK作者采样参数、seed20261118；截断仍保留主分母。每次原回答先提交SQLite，再做完整性判断和最终评分，失败与竞争尝试不删除。计时竞争最多3次尝试；全部额外原图读入、缩放/滤波、H2D、adapter、视觉编码、prefill/decode在请求时钟内。QK合并、离线选择与训练单列成本，不能冒充部署开销。

排队最多96小时；worker自真实启动累计96小时，独立supervisor硬停止包含加载的额外1小时上限，总生成尝试46000；续跑不重置预算。只运行本协议，不安排训练规模/学习率/seed/预算扫掠、旧队列或自动下一阶段。若排队超时或实现失败，清楚报告实际完成范围。

## 结果判断与保存

三任务分别使用冻结 ms-vlmeval0.0.18 原生评分。主比较为每候选对 rres20，以及 targeted−random、HF−LF；报告修复/破坏、父图配对2000次bootstrap95%区间，未经多重校正。不同指标不随意宏平均。24图成本先对每父图取3次中位，再对8父图取中位，另报自然生成长度与总请求耗时，不能称全benchmark吞吐。

旧Full/HAWK作为相同冻结recipe的分开执行参考，仅在该任务完成时列完整分；主R-res在本run重跑，并核对已有原回答是否一致。所有公开benchmark已被观察，不能称项目独立确认。一个数值改善不自动构成新颖性、SOTA或因果机制成立。

新目录为 `Qwen_vl/outputs/rres_repair/run_20261119/`。新源码位于 `Qwen_vl/scripts/rres_repair/`，冻结后从run内可执行snapshot启动。可变导航复制进snapshot，不将live导航作为推理依赖。原handoff、冻结源码、旧SQLite/输出和用户既有修改保持原字节。
