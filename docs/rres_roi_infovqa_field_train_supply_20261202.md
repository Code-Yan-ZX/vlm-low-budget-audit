# InfographicVQA 原题的字段与数字对照供给

冻结版本的原始训练分片 08–15 共 7,984 条人工原题、1,433 个图像名。按原题答案唯一匹配的官方 OCR 数字、题面中唯一出现的印刷标签和字框选出 315 条单字段候选，覆盖 210 张图。53 张图存在至少两道不同数字和标签的候选原题。要求四个 28 像素闭包在同一 112×112 局部图中不重叠，且其中没有别的 OCR 数字时，保留 2 张图。两张通过身份核验和独立盲审。缓存分片 00–07 有 11 张双字段候选图，未找到满足同一画布约束的图。 [原数据版本](https://huggingface.co/datasets/lmms-lab-encoder/DocVQA/tree/539088ef8a8ada01ac8e2e6d4e372586748a265e/InfographicVQA) · 新分片普查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_train_supply_20261202/report.json`） · 缓存分片普查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_train_cached_supply_20261202/report.json`） · 双字段盲审（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_boundary_train_adjudication_20261202/merged_review.json`）

每个字段分别占用同样的 16-token 局部视觉预算时，找到 19 张图、73 个可选原题对。每处裁框中，标签和数字的闭包不重叠，两个闭包均无第三个 OCR 数字。按固定 SHA 排序每张图保留一对，供独立盲审核验标签是否直接指向数字。这个窗口与共同画布窗口的两个图像身份重叠，合并推断时按父图去重。验证集已在项目内整图评估，新窗口只使用上述训练分片中没有查到项目既有问答暴露的父图。原图名和编码、解码 RGB 以及 dHash 近重复在可查的项目档案、旧训练样本和全部 500 张验证图内核对。训练分片是上游数据的划分，本轮未训练模型。 按字段裁框的 19 图物理审核（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_train_crossed_intake_20261202/report.json`） · 共同画布运行输入（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_train_joint_compatible_20261202/manifest.json`）

同一接收裁框下交叉同图的两道原题，保持每个像素臂对两题的视觉输入相同。分别恢复数字或标签，并保留两者全低清与同时恢复。用目标数字、另一条原题的已核验印刷数字和其余答复登记转移。较早的 ST-VQA 双题设计只比较低清和原图联合框。这里可在数字入口仍保持低清时直接检验标签恢复是否改变选中字段，并用同一视觉输入上的另一原题检查这种变化是否跟随题意。 [较早 ST-VQA 双题方案](rres_roi_stvqa_dual_union_20261202.md)

## 两个字段同时输入的等视觉预算对照

保留共同低清整图，同时送入同一父图的两个独立字段裁框。每个字段占 8 个视觉 token，局部合计仍为 16。Qwen3 的候选画布为 128×64 或 64×128，Qwen2.5 为 112×56 或 56×112。两处原图裁框不相交，按原图数字的位置固定图像顺序，两个短答案提示均采用同一顺序。数字和标签在裁框内完整呈现，投影短边至少 7 像素，各自带保护边且原生合并单元互不相交。恢复区域使用同一裁框原图像素，不添加文字标记。 共同物理布局（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_geometry_20261202/report.json`）

独立盲审接受的 14 对原题中，Qwen3 有 13 对、Qwen2.5 有 12 对满足两裁框几何。同一对原图裁框在两模型均可用的有 12 对。所有可用对的两个不同印刷数字均有相同数字格式。把印刷标签替换为统一占位符后，仅 1 对原题句式完全相同。这限制了跨题对照的语言匹配程度。Qwen3 / Qwen2.5 分别完成 130 / 120 条 CPU 处理器重放，逐条含共同整图和两张局部输入。两题同臂共享逐位相同的视觉入口，反事实臂共享同一个 mRoPE 布局。同一臂的两个字段均产生非零变化，标签恢复臂的两个数字合并组均与低清逐位相同，数字恢复的对称检查亦通过。 Qwen3 入口收据（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_qwen3_20261202_v2/processor.json`） · Qwen2.5 入口收据（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_qwen25_20261202_v2/processor.json`）

先比较两个数字仍为低清时同时恢复标签，是否把原先答成另一条原题对应数字的答复改回当前目标。仅恢复两个数字、同时恢复、完整局部原图与全低清作为同入口对照。父图留一票并报告净转移。这个实验让两个字段同时进入局部视图，三张显式图像的提示封装和位置结构不同于单裁框实验。各臂等的是视觉 token 数与位置，跨布局的实际端到端成本另测。几何与 CPU 处理器核验均未发起生成请求或加载模型权重。

## 双向交换同页标签

以两个完整原图局部视图为基准，保持两个数字的原图像素、整图低清上下文和接收位置。将两个印刷标签的自然像素块互换，固定接收范围为注册标签投影框外扩 1 像素。两个区域均须完整且不触及其他官方 OCR 词。对两向缩放分别核验轴比例、边缘均方根差和颜色中位差，且实际交换后的像素由固定 PP-OCRv4 独立认出供体词。两道原题共享同一个交换后视觉输入。主结果是两道原题的回答是否都随所问标签移动到另一个原始印刷数字。该设计允许整图和未被改动的局部结构提供原始指代信息。 物理与 OCR 协议（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_label_swap_20261203/protocol.json`）

13 张图中有 2 张同时通过两向的裁框、外观与 OCR 门槛。两张均有等剂量置换对照。对照对每个原生 16 像素 patch 保留有符号 RGB 差的向量分布、变化像素数和平方能量，实际移走 95.15% 至 98.26% 的能量，并且固定 OCR 未认出任一原标签或供体词。四条原题的三种条件保持两处完整数字合并组与未交换自然基准逐位相同。两处数字仍来自原图。资格筛查没有读取 VLM 答复，CPU 小样本只支持交换干预的物理可行性。 逐图资格及剂量（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_label_swap_20261203/report.json`） · 三臂原生入口（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_label_swap_20261203/processor.json`）

## 独立分片的双字段复验供给

固定发布镜像的训练分片 16–23 共 7,978 条原题、1,448 个图像身份，全部原始文件物理字节与发布 LFS 哈希相同。先按图名、编码或来源 URL 排除 2 条与历史档案匹配的原题，余下找到 31 张同时具备两道原题和可分离标签、数字的候选图，覆盖 50 个题对。对之前分片 08–15 的 1,433 张图全部建立编码、RGB 像素和 dHash 目录。对 31 个候选逐张核验该目录、既有项目身份、完整验证集和队列内身份，没有查到重复。 前一分片图像指纹目录（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_train_08_15_identity_pool_20261203/report.json`） · 复验分片几何与身份审计（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_natural_holdout_intake_20261203/report.json`）

28 张图支持两模型共用同一对 8+8-token 原图裁框，3 张只满足逐字段交叉裁框。按预先固定的裁框优先级和哈希顺序，先取前 24 张两模型共有候选图，每图两道原题，发布 6 批问题与实图供盲审。此步验证几何与历史身份，盲审仍需确认两个印刷标签是否分别直接指向对应数字。分片名称属于上游数据，本阶段未读取 VLM 答复、发起生成或训练。 连续盲审批次冻结（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_natural_holdout_intake_20261203/freeze.json`）
