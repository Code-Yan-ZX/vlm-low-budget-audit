# CVPR 2026 公开实现逐行核对与有界复现

2026-11-18。用户提出寻找本领域 CVPR 2026 论文并逐行复现，授权本轮官方源码核对、隔离环境准备、门禁和有界推理。保留旧结果与历史 handoff；不训练、不恢复旧队列、不扩大候选池。

## 选择和可复现范围

主篇 HAWK，CVPR 2026，官方仓库 `peppery77/HAWK` 固定 `3af20714738cb339f687fd9d110a39b257418104`。当前代码于论文之后以 reproduction code 发布，包含作者公开的 generation-state 修正。复现当前官方发布实现，不能宣称重现 CVPR 原始实验二进制或全部表格。正文公式与代码的逐头 L2、floor/ceil 差异如实登记；保持当前默认，不以复现名义改算法。

另对已经跑过本地 eager 适配的 Hi-Lo 做一次作者 FA2 路径资格检查，固定旧源 `29265e3b13ef89ecfd2cbd8803f1678a2ce1bdb6`。仅保留未定义变量处的机械 long cast 修复（v1），不携带 v2 的未来边置零或重新设计融合 mask。不重复此前 1440 条 eager QA。

新 run：`Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/`；新驱动：`Qwen_vl/scripts/cvpr2026_reproduction/`。执行前把代码、输入、模型身份及可变导航复制冻结至新 run；不把 live 导航作为推理依赖。

## HAWK 环境和任务

Python3.10、torch2.5.1+cu124、torchvision0.20.1+cu124（只读继承本地 vllm_prod）；新 venv 安装 TF4.52.0、tokenizers0.21.1、qwen-vl-utils0.0.11、HF hub0.31.4、Pillow11、NumPy1.26.4；调用作者 setup_runtime 生成项目局部 patched TF，不修改旧环境。CUDA build 为 cu124，作者示例 cu121，但 README 允许匹配安装的 CUDA build；A40 与作者 A100 的速度不直接对齐。

同一 Qwen2.5-VL-7B-Instruct 本地快照 `cc594898137f460bfe9f0759e9844b3ce807cfb5`，BF16、SDPA、batch1，作者发布的 28 头权重、L2 归一化、ceil 保留数。采用作者 native recipe：min_pixels=1280×28²，max_pixels=16384×28²，max_new_tokens=2048，use_custom_prompt=False。保留作者 evaluator 的 top_p=.001/top_k=1/temperature=.01/repetition_penalty=1 与 checkpoint 的实际 do_sample/EOS 设置，记录有效 GenerationConfig，不误写成 greedy。每请求固定随机种子并检查重复稳定性。

TextVQA_VAL、ChartQA_TEST、RealWorldQA 各32个不同父图，96题。前两集复用此前288题面板中的无答案 hash 前32；RealWorldQA 从旧全量评估名册按 SHA256(question NUL parent) 选32，排除240确认图身份、重复父图和源像素。全部来自已暴露公开数据，不是新的确认集。复制原 TSV 图片字节，不重新编码。人工答案只用于 CPU 评分，不进入 GPU manifest、选择或生成。执行 ms-vlmeval0.0.18 原始 build_prompt 的 AST；Text/Chart 原始问题加官方单词/短语 suffix，MCQ 用原选项及缺失值处理。旧 Q-Zoom 的首字母处理、提示和短 caps 不继承。

作者 HF 图片物化与本地原始 TSV 字节未证明逐张相同，明确是官方实现和 recipe 的本地小面板复现，不冒称原表数值复现。

## HAWK 有界生成、计时与门禁

三个条件：native full（作者 keep_ratio=1 路径）、native HAWK keep_ratio=.2、直接整图缩放参考。缩放参考仅根据图片尺寸和同一 smart_resize 规则计算 native N，再以 ceil(.2N)×28² 为像素预算，保持宽高比；不支付高清编码、不访问答案。网格舍入使其实际 N 可能与 HAWK K 略异，逐条报告，不称精确同 K。这个参考是本地补充，非作者原表条件。

最多288条主自然 QA；2048 上限保留，EOS、空答、截断及失败不删。质量阶段逐题对三臂按预定 hash 轮换顺序，fresh KV/processor/encoder，不跨问复用视觉特征。

每域 hash 前4题，共12题×3臂×3重复×cap1/固定16=216条独立计时。固定16不计质量、不当自然回答延迟。每臂最多1次暖机。完整请求计时从开图前至同步完成，包含尺寸预算、预处理、视觉编码、scorer/选集和生成；模型加载、冻结哈希、后置诊断与持久化另列。作者 demo 计时只包 generate，作为不同口径保留，不直接混比。记录 tensor allocated/reserved peak，注明包含模型与 allocator 历史。

门禁最多16次生成：stock 与 keep1 的输入、首 logits 和生成 IDs 身份；真实 keep.2 分支两次重复、实际 K、保留原位置、压缩后的 KV/cache_position/rope_deltas、输出切片和自然 EOS；固定16长度正确。先在 CPU 计算实际输入大小，至少覆盖选定面板最大 N 的实输入资源检查。若超显存或必须降低 native 上限才能运行，记录资源资格失败，不静默改 recipe。身份首 logits 逐位相同、生成 IDs 相同；真实剪枝重复要求选集和生成 IDs 相同，有限 logits 和实际 token 数一致。门禁失败不进入对应主阶段。

HAWK 全轮累计 post-load 上限3600秒，包含门禁、暖机、质量与计时；每 token 检查 deadline，超预算中断明确标记，不当正常 EOS。一个 GPU owner 串行执行，不干扰桌面或其他进程。若需要改变评分、位置/缓存语义、重估 head 权重或训练，停止此轮。

## Hi-Lo 作者路径资格检查

隔离 venv 只读继承 TTTank 的 torch2.6.0+cu124，安装精确 TF commit `e2e8dbed13c6a8455fd85c15c9fa91c99d609010` 和 utils0.0.14；FA2.5.9.post1 无 torch2.6 官方 wheel，只允许一次源码编译（CUDA12.6、MAX_JOBS4、最多15分钟），全部环境准备最多30分钟。不以更换 FA2 版本或 attention backend 追求通过。

环境通过才从原288题按无答案 hash 每域选8，共24题，stock FA2 与 Hi-Lo keep.2/fusionon 各24自然 QA；沿用旧注册 task prompt/caps/像素上限以鉴别后端差异，这仍是评估适配，不是作者全部 benchmark recipe。另4次 stock/keep1-fusionoff 身份及4次真实分支重复，共最多56次生成。累计 post-load 上限300秒，模型加载另列。观测 FA2 下实际 fusion mask 分支、分层 cache、N/K、有限 logits；不把 eager 未来边控制套到作者 FA2 路径。

若环境失败、身份失败、需要改算法语义或公开实现仍出现严重退化，保存未解决差异并停止；不得自动恢复旧大面板。资格通过也不自动扩跑或转为方法贡献。

## 分析与研究判断

按域报告官方 TextVQA 共识、ChartQA relaxed accuracy、RealWorldQA 本地 exact matching（无外部 judge），全部逐题答案与修复/破坏并列；小面板不作1pp非劣、总体显著性或SOTA声明。质量不良先区分接口/配置失败与稳定行为；忠实复现、机制证据和新方法贡献单独记录。只有可重复真实缺口和明确文献差异才考虑一条后续假设，不依据本轮结果扩大候选或训练。
