# 低视觉预算下的字符证据和字段定位

研究问题是实际低视觉预算下，错误发生在把源图压成低清输入时，还是发生在模型从输入中定位字段与读出字符时。在 305 张已接触 TextVQA 图上，固定语言侧 B 布局时，更密视觉编码相对原生特征最近邻复制提高 4.59 pp。ZoomGainBench 的 128 张外部图上，三臂为 9／9／8，未过预定门槛。保留视觉供体交叉作为鉴别实验。自动局部路由此前未超过强整图对照，继续投入的依据将来自可重复的机制。 TextVQA 交叉（本地归档,未入库:`Qwen_vl/outputs/rres_merger_crossover/run_20261202/analysis/report.md`） · 外部复验（本地归档,未入库:`Qwen_vl/outputs/rres_same_pixel_external/run_20261202/analysis/report.md`）

## 可辨别的两种证据

1. **像素压缩导致不可区分。** 源输入同问、目标数字不同，核验降采样后完整 RGB 和模型入口逐位一致。现有一对合成 6／8 在 247 个视觉 token 达成，两张原图同一裁框的独立 OCR 仍给对应的数字。扩展前需要更自然的照片背景、独立读者以及不形成碰撞的等预算配对。该见证支持工况下存在不可区分输入。 处理器复核（本地归档,未入库:`Qwen_vl/outputs/rres_patch_source/cpu_practical_collision_feasibility_20261202/verification.json`）
2. **字符和字段定位。** 从 HierText 人工词框取得已知字段。在同一实际 247-token 栅格上，若同时标出两个字段并只通过提示选择目标，两条真实答案可逐题核验，选择了另一字段的错误可直接计数。若两字段首字符不同，比较直接提取正确首字符和整词答案中首字符的正确率，保持所评字符、目标和输入栅格一致。预先核验两个标记都落在文字之外、目标区 RGB 无变化，并以相同布局核验原生生成。题面不提供目标词或候选字母。 [官方 HierText 标注](https://github.com/google-research-datasets/hiertext/tree/70b6620b2b112597d8219e11eee9773a1403827c/gt) · 本地候选冻结（本地归档,未入库:`Qwen_vl/outputs/rres_budget_boundary/cpu_hiertext_seed_20261202/manifest.json`）

最初固定 64 个主候选与 64 个备用父图，实际网格统一为 247 个视觉 token。前八张备用图下载、逐图复现处理器 RGB 并完成历史精确和近重复排查。其目标词外接框高 1.71 至 10.54 像素。用同一行、不同首字符和外接框间隔至少 2 像素做初筛，主候选 40/64、备用图 35/64、预检图 4/8 符合。已物化图像按实际面积 193,648 像素载入，绘制标记后保持原网格。 实图预检（本地归档,未入库:`Qwen_vl/outputs/rres_budget_boundary/cpu_hiertext_pregate_20261202/manifest.json`） · [正式协议](rres_hiertext_binding_protocol_20261202.md)

## 当前实测后的选择

正式 45 张自然图的双下划线提示未观察到稳定的字段选择优势，也未观察到直接首字符相对整词派生的净收益。固定 64-token 接收预算时，Qwen2.5 和 Qwen3 对原图裁框分别 3/4、4/4 对双正确，逐位相同的低栅格分别 0/4。同强度非碰撞对照在 Qwen2.5 的低清和原图均为 4/4。后续用未接触照片和多种字形验证同一证据协议，再评估未编辑自然文本中已知位置的原图取样收益。 正式提示对照（本地归档,未入库:`Qwen_vl/outputs/rres_budget_boundary/underline_formal_20261202/analysis/protocol_decision.json`） · 构造对双模型复验（本地归档,未入库:`Qwen_vl/outputs/rres_budget_boundary/qwen3_collision_20261202/analysis/cross_model_decision.json`） · 同强度非碰撞（本地归档,未入库:`Qwen_vl/outputs/rres_budget_boundary/collision_foil_20261202/analysis/report.json`）

现有工作已经展示同一低清车牌的不同数字重建，也已比较同尺寸的低清插值与原图截取。另有工作报告整词可读时字母定位仍出错。当前可以检验的差异是原生 VLM 完整入口逐位相同、两个真实目标标签以及固定接收网格下的逐对答案。论文层面的证据仍需多种字符对、新父图、源图盲读以及同强度非碰撞条件下的实际低清读出。 [Explorable Super Resolution](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bahat_Explorable_Super_Resolution_CVPR_2020_paper.pdf#page=2) · [What Does a Zoom Actually Add?](https://arxiv.org/html/2611.26904v1#S3) · [BlindTest](https://arxiv.org/html/2407.06581v6#S4.SS3)

## 论文选择与真实问答门槛

主问题收窄为：在低视觉预算下，何时需要获取更多源图细节，何时只改变同一低清证据的编码和语言侧读出路径就足以改答？用固定接收布局下的特征交换识别编码和映射的作用，用固定位置和接收网格下的低清／原图替换识别源像素的作用。构造碰撞提供不可辨识的边界示例。Ge 等已报告原图区与低清二区的比较，也做了特征复用及固定倍率切扫。论文贡献需要比同框裁图更进一步，验证在同一 checkpoint 和接收布局下的干预能否得到可复现、可预测的真实问答差异。 [特征交叉发现轮](rres_roi_readout_protocol_20261202.md) · [独立复验](rres_roi_readout_confirm_20261202.md) · [最近比较](https://arxiv.org/html/2611.26904v1#S3)

第一步的真实问答试探保留 TextVQA 原题和完整缩略图。比较原生整图、现有题面升清，以及同一个略省 token 的完整上下文加 16-token 低清／原图裁框。两条裁图臂使用同一已知词框、物理边界、视觉接收布局和总预算，低清裁图取自实际进入请求的上下文 RGB。逐题核算实际 token，两图合计不超过该题原生整图。先用几何齐全的已接触父图验证接口、强对照和已知位置上限。选样依据字高和几何，不看历史答案。按官方共识评分和父图配对变化报告质量，并实际测预处理、首 token 和固定输出 16 token 的端到端时间。此步可复用已归档双图单次视觉编码接口。 [双图成本与身份协议](rres_crop_probe_20261120.md)

- 原图裁框相对同位置低清裁框至少提升 5 pp，且 95% 父图区间下界大于零，才进入独立原题复验。若已知位置的原图裁框还比原生整图和题面升清高分，且门槛内的实测成本有空间，才继续做自动定位和部署比较。自动方案最终在包含定位成本的同一引擎中比较，并保留无需放大的守护题。
- 要把固定布局的特征效应作为论文核心，也须在真实原题上检验 `repeat64 − pixel64`。保持两臂的上下文、裁图、语言侧 64-token 布局和总预算完全相同。先验证原生网格能否容纳这对条件，再在另一批未接触父图及不同模型上复验，并在作答前冻结一个用于预测逐题方向的可观测条件。获益和损害都进入分母。
- 如果已知位置的原图干预仅在孤立转写有效，真实问答的固定布局交叉也未复现，停止以当前方案为论文主线。如果机制在真实问答复现而已知位置的原图干预也缺少质效优势，按机制论文推进，自动路由保持历史结果的范围。

## 试探后的优先级

独立新图的特征复制相对逐像素放大为 +6.25 pp，区间跨零，且逐图正确性与原生 16-token 完全一致，保留作辅助证据。56 张 TextVQA 开发图的固定总预算四臂已过源像素门槛。原图裁图相对同位置低清裁图 +8.93 pp，相对题面升清 +17.86 pp，三个最小字高题贡献了五个修复中的三个。原图裁图臂逐题总 token 不超过原生，在 8 个计时父图的全请求中位数为 815 ms，题面升清为 866 ms，坐标由人标提供。论文暂定主问题为有限视觉预算在整图上下文和局部源细节间怎样分配。先复验源像素收益与预先设定的字高预期，自动定位在已知框上限独立成立后推进。 独立词框复验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/nested_confirm_20261202/analysis/report.md`） · 真题试探报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/operational_oracle_20261202_v2/analysis/report.md`） · [下一轮确认设计](rres_roi_operational_confirm_design_20261202.md)

160 张新题的独立确认支持这条主线。固定裁框下原图相对低清增加 7.75 pp，原图裁框相对题面升清增加 14.75 pp。预定的小字组与守护组的来源效应相差 14.65 pp。已知框的配对端到端时延约比题面升清少 53 ms，是增加定位开销前测到的差值。定位开发的两项质量前提通过。另一路把控制对照迁移到独立 VizWiz 原题和人标证据区域，候选元数据已冻结。 [独立四臂结果](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · [VizWiz 迁移设计](rres_roi_vizwiz_transfer_design_20261202.md)

自动定位的方向裁窗和连通域选框均停在旧开发图覆盖门槛。接下来检验题面所指的较大物体能否约束到实际载字部位。已接触的 10 道已知框修复题中，7 道目视可指出明确物体和载字部位，2 道受多个候选影响，1 道官方题面与标框参照物不一致。这是供实验设计使用的已知位置诊断。下一项鉴别要比较同一个物体的整框和题面指定部位，以及同一物体的等面积错部位，保持 16-token 裁框和原生总预算。用真实读图和定位耗时检验能否保留强对照上的优势。已有 Grounding DINO Tiny 的项目 CPU 定位中位数为 1.61 秒，只适合能力参考。TEVA 已使用题面提议、对象检测与同预算动态采样，因此新证据应落在载字部位的选择及同一物体内的鉴别上。 方向裁窗筛查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_operational_support_20261202/report.json`） · 连通域筛查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_operational_locator_cc_20261202/report.json`） · [TEVA 正式论文](https://openaccess.thecvf.com/content/ICCV2025/html/Jiang_Token-Efficient_VLM_High-Resolution_Image_Understanding_via_Dynamic_Region_Proposal_ICCV_2025_paper.html)

VizWiz 的 64 张原题上，同框原图减低清为 −3.12 pp（−7.81 至 0.00）。61 张标注证据框在原生整图至少高 24 像素，多边形可覆盖文字周围支持区域。两次降分均为读出不同的数字。该结果给源像素效应的跨数据集主张划定实际边界。另在 24 张已知位置的旧 TextVQA 题上固定全部接收量与坐标，只改源采样，4／8／16 样本得 83.33／91.67／100.00，16 减 4 为 +16.67 pp（+4.17 至 +33.33）。原图对照为 95.83%。同一张图的源采样改变会影响部分答案，此结论与跨数据集的普遍增益有不同证据要求。下一项外部检验需要真实问题和逐词标注，以可比的目标字高和原生预算明确选图。 VizWiz 结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/vizwiz_transfer_20261202_v2/analysis/report.md`） · 同题采样干预（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/glyph_dose_20261202/analysis/report.md`）

承载物表面 CPU 筛查中，人工指定表面给 6/10 道旧修复题提出可用框，实际选中 4/10，自动结构规则为 2/10 提出、1/10 选中，停止该实现。若进一步做无标注方法，需要同时改善候选覆盖和在同一预算下的选择，使用端到端时延比较。 承载物表面对照（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_operational_carrier_surface_20261202/report.json`）

下一份外部名册优先用 ST-VQA 原题及 COCO-Text v2 人工逐词几何。扫描固定镜像全部 26,074 条训练问答后，按原图 ID、答案唯一匹配人工可辨英文词、实际同预算双图布局筛出 2,480 个不同的候选父图。原生字高低于 6、6–9、9–12 像素的逐档父图分别为 85、406、433，单个父图可能跨档。下一轮固定每图一题，使用 COCO 原始图重新核对可比字高与实际网格，并执行历史图像排重和结果盲核。完整名册仍需实图筛查。 实测来源与对齐记录（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_cocotext_probe_20261202/report.json`） · [ST-VQA 数据论文](https://arxiv.org/html/1905.13648) · [COCO-Text 发布](https://bgshih.github.io/cocotext/)

## 外部复验后选题

给定低视觉预算和已知字段，何时需要从原图重取样，何时扩大现有像素的接收尺度就足够？TextVQA 的来源效应为 +7.75 pp，ST-VQA 的 +2.47 pp 区间跨零，VizWiz 为 −3.12 pp。ST-VQA 和 TextVQA 的小字组都有 36 图，公共上下文中的框高中位 7.33 与 8.45 像素，原图框高中位 9.45 与 19.00 像素。这个差异决定优先检验原图可提供多少额外像素，跨语料的差异仍有题型、图质、答案口径与选择差异。原图垂直框高在两个人工逐词数据上可测，文本旋转和成像模糊另行控制。 [TextVQA](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · ST-VQA（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_transfer_20261202/analysis/report.md`） · VizWiz（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/vizwiz_transfer_20261202_v2/analysis/report.md`） · 输入几何核对（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_source_sampling_support_20261202.json`）

下一轮在新父图上交叉源采样与局部接收尺寸。保持问题、实际送入的完整上下文、已知物理词框、112×112 局部画布、16 个局部视觉 token 和总预算固定。局部内容用 56×56 和 112×112 两档，前者居中使用同色填边。源采样优先用原图同一矩形的原始采样和预设低通剂量，现实锚点使用实际共享低清上下文。用父图配对分析分别量化源采样效应、接收尺度效应及交互，同时检验 `原图＋小接收` 对 `低清＋大接收`。原图词框本身不足 16 像素时，以本图可用原图采样为上端并核验实际低／高样本数，保留真实小字分层。字号变化会同时改变前端的空间范围。现有 10 张 ST-VQA 图、40 次 CPU 调用检查了现实锚点和两种尺寸，四臂的上下文、输入 token、掩码与 mRoPE 一致，实际局部 16 token，总预算逐图低于原生 0–3 token。此轮没有测问答质量。 接收网格可行性（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_receiver_lattice_sizes_20261202.json`） · 四臂处理器实测（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_receiver_size_2x2_20261202/report.json`）

论文证据需要作答前冻结一个可测条件，并在留出原题上预测哪类图需要源像素。已有论文比较过同框原图与已见像素，测过接收字高和识别准确率。贡献应集中在原生总预算下，两种干预的逐题对比与外部可预测边界。若新父图上复现，再用不同视觉编码器复验。同当前 64 张四臂输入的 GLM-4.1V-9B-Thinking 处理器已有精确 CPU 验证，其推理长度和时延需独立记账。Merger 保留为字符证据仍可读时的机制证据。自动部署要有无人工框的全量质效结果，本轮转写差定位 10 道历史修复题只选中 2 道，停止该实现。 [同框来源的最近工作](https://arxiv.org/html/2611.26904v1#S3) · [接收字号工作](https://arxiv.org/html/2611.01517#S2) · 定位筛查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_operational_ocr_disagreement_20261202/report.json`）

字段位置作为后续配对对照。排除 186 张同批已物化或盲核图后，新候选中 112 张 ST-VQA 照片同时具有几何相近、可平移同尺寸裁框且干扰词未在题面出现的同行人标词。6–9／9–12／12–24／24–64 像素各有 23／27／37／25 张。完成同承载物盲核后，可以在同一张图中比较正确词框和等面积干扰词框，记录错字段转写率和源采样交互。小于 6 像素档没有满足条件的候选，另行报告这个样本边界。 字段配对筛查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_field_pair_feasibility_20261202/report.json`）

## 同图采样干预后的论文路线

64 张新 ST-VQA 原题的正式结果支持已知字段的源采样效应。局部大尺寸原图相比半采样高 +12.67 ANLS 点（+5.56 至 +20.49），小尺寸原图相比大尺寸半采样仍高 +7.97 点（+2.08 至 +14.58）。大尺寸的实际低清是更强的现实对照。小尺寸原图对它为 −1.76 点（−7.83 至 +3.97），大尺寸原图胜出 +2.95 点（+0.09 至 +6.77）。论文应呈现从真实低清到较强像素损失的效应变化。 八臂报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/report.md`）

单用原图与低清几何比预测收益未达门槛。正式问答前冻结的 PP-OCRv4 用原图转写置信度和两次转写是否分歧标出 12 张小字图。在 36 张小字图的三档等权比较中，标出组比未标出组多获益 +11.97 点（+2.78 至 +24.01），剔除单个标出图的档后为 +17.96（+4.17 至 +36.01）。这给出一个外部可验证的预测。计算分歧已经访问两种像素，且需要已知词框，部署的取样、定位和两次 OCR 开销应另行计算。 辅助登记（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_receiver_ocr_witness_20261202/analysis_plan.json`） · 复核结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/ocr_witness_validation.json`）

该固定规则回顾性应用到 160 张已运行 TextVQA 原题，先冻结 320 条 CPU 转写再合并答案。36 张小字图中标出 7 张，组内原图相对低清多 +57.14 共识分点，未标出组多 +8.28，合并对比差 +48.87（+9.95 至 +85.71）。9–12 px 档未标出任何图，三档等权对比不可估计。整组 15 道原图提分题中只标出 4 道。可将规则作为特定子群的观测信号，检测覆盖有限。 回顾性实测（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_textvqa_receiver_ocr_transfer_20261202/report.json`）

下一轮优先在另一个保留原题和人标证据的语料上检验冻结 OCR 规则，同时平衡原生字高、词框方向和可用源采样。EST-VQA 的固定发布版本提供英文场景原题和人标四边形，待物化和盲核。可以在同一字高档提前平衡预测触发和未触发，保留全部候选、淘汰原因和自然触发率，再让一个冻结模型按同框同预算回答。向官方打分口径对齐时采用逐答案文本正确性 TC，证据位置由协议提供。跨架构的 GLM 小试用于核验可迁移接口，完整复验需要独立长尾问答和清楚的生成截止。 [EST-VQA 官方数据与评分](https://github.com/xinke-wang/EST-VQA/tree/533eb7aad1dbb4610a0179ff8d4135fc19d998ac) · 候选几何普查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_estvqa_source_feasibility_20261202/lower_budget.json`） · [跨架构预检协议](rres_roi_stvqa_glm_pilot_20261202.md)

EST-VQA 在请求 196 的兼容网格上有 21 张高源采样小字候选，本轮盲核录取其中 16 张。固定 OCR 规则在 16 张全部未触发，13 张的原图和低清转写逐字一致且原图置信度达标。另三张有转写分歧但原图置信度低于门槛。高几何比覆盖约 2.49 至 9.99，单独按比例选图仍无法组成预测触发组。现在按相同预算寻找两个 OCR 预测组，在任何 Qwen 作答前冻结样本和均衡条件。额外的 EST-VQA 小字元数据候选只有 16 张，可先测实际转写和覆盖率。这批已盲核图可检验未触发组的真实问答表现。 EST-VQA 预检（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_estvqa_receiver_ocr_pregate_20261202/report.json`） · 剩余候选（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_estvqa_source_feasibility_20261202/remaining_small_k196.json`）

## 字段交叉诊断

优先推进固定视觉预算下的字段级因果诊断。论文需要用同图干预回答两个问题。新取到的源像素何时能恢复字符？字符可取时，模型是否会随原始题目切换到对应字段？两条证据共享真实问题、完整上下文、冻结模型和逐题核算的视觉预算。同框采样先在 TextVQA 与受控 ST-VQA 剂量干预上取得证据，外部实际低清的收益幅度有限。同一载体上的字段对照同时报告正确答案与指定错字段。相同视觉输入上的双原题对照直接检验随问题切换字段，并和固定接收的源像素干预结合。最近工作已比较原图与实际低清缩放、研究过文本位置错读。论文的新增证据须落在原生总预算内、同一自然照片和真实问题上的干预组合，以及独立父图与第二架构的复验。 ST-VQA 源采样对照（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/report.md`） · [同一载体干预](rres_roi_stvqa_field_binding_adjacent_20261202.md) · [同像素双原题](rres_roi_stvqa_dual_union_20261202.md) · [原图与已见像素比较](https://arxiv.org/html/2611.26904v1#S3) · [Read the Object](https://read-the-object.github.io/paper.pdf#page=12)

EST-VQA 的两批小字候选合计触发 2/32。16 张已冻结未触发图的同框原图效应为 +1.25 TC 点，区间跨零，1 提分、1 损分。OCR 分歧继续用于限定候选，现有命中率不足以把它作为主贡献。Merger 的分层和交换结果用作解释控制。自动选框需要克服现有召回与成本差距，保留历史诊断。 EST-VQA 正式问答（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/estvqa_receiver_qa_20261202/analysis/report.md`） · 转写扩展（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_estvqa_receiver_ocr_reserve_20261202/report.json`）

40 张原题的六臂结果未通过联合门槛。正确局部相对同承载物错框提高 7.36 ANLS 点，错框有三次明确读出干扰词，原图相对同框低清均为零。CPU 回顾显示固定 PP-OCR 已读对 31/40 个正确低清框，原图为 33/40。两个来源的图像确实不同，但这套按可盲审同物体选出的面板较少出现可能受益于源细节的图。现有结果允许讨论错框能改变少量答案。它不足以判断源细节与问题所指字段之间的交互。 六臂正式结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_field_binding_adjacent_20261202/analysis/report.md`） · 固定 OCR 回顾（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_field_ocr_reanalysis_20261202/report.json`）

下一决策使用同一视觉输入的双原题与目标特异的源采样操控。先按原题、字框与低清可读性选择留出父图。把两词放入同一局部画布，对同一图分别只恢复字段 A 或字段 B 的原始采样，另一字段、完整缩略图、位置和总 token 固定。每种图像状态各问两道原题。检验正确率变化是否跟随问题所指的字段，且记录两道题互相误读。ST-VQA 同行双原题已穷尽 42 张实图候选，13 张通过盲审，未达到先导规模。TextVQA 当前口径的独立元数据候选只有 4 张。只有新父图及另一冻结架构复现目标特异的差异，才将联合机制作为正式论文主张。如果固定预算的同图交互无法复现，现有样本量与对照仅支持范围更窄的源采样研究。 双原题资格终态（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_two_question_field_exhaustive_20261202/cpu_stop/audit.json`） · TextVQA 供给（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_textvqa_dual_union_census_20261202/report.json`）

用于下一次预注册的主量是两个字段交叉问答的父图差值。对 A 题用“只恢复 A”减“只恢复 B”，对 B 题用“只恢复 B”减“只恢复 A”，两者等权平均。统一保留“两个都低清”和“两个都恢复”用于解释地板、天花板及情境。两处恢复区域分别从独立人标框映射到同一 112×112 画布，掩膜不交叠，掩膜外及共享整图上下文逐位相同。比较逐题 ANLS、两题双正确和输出另一字段的比例。另保留识别器可读性和合并前后读出层作为解释性记录。未补足自然两题时，优先按同一载体不限单行重新做供给核查，保留既有同行面板的失败状态及全部入组条件。 同图源采样实测（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/report.md`）

两个方向分别报告，每个方向都应随目标字段恢复而受益。若只恢复一个字段后仅剩一个字段可读，这个交互也能由字符可读性产生。字段读出的额外证据来自经独立盲读确认两个字段均可辨的条件，在其中仍观察到随原题指代变化的确切错字段输出。保持两个恢复区域的支持范围与操作一致，避免某一处裁块边缘成为提示。相邻行筛查有 9 张通过且没有问答输出。另立逐字段先导，纳入两批合计 22 张合格图，并保留同行、相邻行的对子证据口径。 相邻行资格终态（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_dual_union_adjacent_20261202/cpu_stop/audit.json`） · [逐字段恢复先导](rres_roi_stvqa_paired_field_source_20261202.md)

逐字段恢复在 19 张正式图上的交叉效应是 −3.62 个 ANLS 点，A 题为 0，B 题为 −7.24。逐图回看，两张 B 题降分图中的一张，在恢复 B 后答出同一物体上的 A 字串。另一张答出了包含 A 和 B 的拼接文本。14 张四个局部输入均可独立读出两词的图中，低清局部的 28 道原题已有两道精确答成另一字段。当前停止将对称的局部恢复收益作为投稿主张。下一轮优先在未观察的自然图上把两个候选字段限制为相近字号、格式和空间位置，保持问目标 A 与问目标 B 的视觉入口一致，估计增强另一可读字段是否会引起字面的错字段转移。 19 图正式结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_paired_field_source_20261202/analysis/report.md`） · [Guided Reading 近作](https://arxiv.org/html/2609.25770v1#S3.SS2)

实景标牌队列只在 10 张开发图中找到 2 张视读可确认的双指代，暂转向文档价格的关系控制。CORD v2 的作者同行和层级标注可以固定两题都读取同格式价格。下一轮改变一个无关商品的可读价格，同时保留问题所指商品及其价格，观察错误答复是否逐字跟随变动。原值重绘控制同一位置和编辑痕迹，交换问题验证真实目标的值也会随编辑改变。这里的机制贡献取决于无关字段引起的精确换答，以及能否在独立版式上复现。 实景资格终态（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_read_the_object_field_stage_20261202_v2/adjudication/report.json`） · [CORD 诊断](rres_cord_price_binding_20261202.md)

现有 CORD 实图的第一例可以用同一张收据的真实数字图块构造可辨的新价格。参与变更的两个等尺寸区域之外的局部 RGB 逐位一致。现有目标商品和价格都保留在原行。同一图上交换问题可给出一个明确的目标条件和一个保持另一商品价不变的干扰条件。先扩充采用同一操作的开发图并独立盲核价格和名称，之后固定样本及阈值做冻权问答。 六图和首例编辑（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_cord_paired_price_stage_20261202/adjudication/report.json`） · 首例编辑的像素与转写（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_cord_digit_swap_witness_20261202/report.json`）

## CORD 实测后的选题决定

24 张 TRAIN 候选的两批筛选分别通过 2/6 和 8/18。改价题正确跟随新价为 2/2、8/8，另一题采用新干扰价为 0/2、0/8，旧干扰价跟随新值也为零。两批各自冻结后完成 16／64 次正式问答与各 8 次门禁。四臂两题全部正确，说明严格可读的开发样本有天花板。当前字段竞争协议停止扩展，ST-VQA 和 CORD 保留为机制边界。 [CORD 先导协议](rres_cord_digit_swap_pilot_20261202.md) · 首批结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cord_digit_swap_20261202/analysis/report.md`） · 扩展结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cord_digit_swap_expansion_20261202/analysis/report.md`）

主问题收窄为固定原生视觉预算时，哪些源图细节值得重新采样，以及这种决策能否在独立真实问答中提前预测。已知词框下，原图相对实际低清同框在 TextVQA 为 +7.75 个共识分点，在 ST-VQA 为 +2.95 个 ANLS 点，在 VizWiz 为 −3.12 个共识分点。较强的半采样干预说明源图采样会因果影响答案，保留给真实低清输入的比较确定实际效应。已有工作研究了原图裁图与同框放大，投稿所需的新证据是独立复现的逐题收益预测，或能胜过等预算单次常规采样的干预。Merger、字段和自动定位已有结果作为边界与强对照。 [TextVQA](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · ST-VQA（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/report.md`） · VizWiz（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/vizwiz_transfer_20261202_v2/analysis/report.md`） · [相关工作](https://arxiv.org/html/2611.26904v1#S3)

八对构造字符的 CPU 对照中，双相位和等采样点常规裁框都解除 8/8 碰撞，均没有成对读对。匹配最终接收面积时，独立 OCR 认对双相位 1/16、常规原图裁框 16/16。停止当前双相位布局。只按低清裁框 OCR 的平均置信度回放 25% 原图访问配额，在 TextVQA 和 ST-VQA 分别比同配额小字优先多 +0.38 共识分点与 +0.17 ANLS 点。当前信号在已接触问题上只略高于字高，作为后续强基线。 等采样点数 CPU 检查（本地归档,未入库:`Qwen_vl/outputs/rres_natural_roi/cpu_complementary_phase_feasibility_20261202/report.json`） · 等接收面积 CPU 检查（本地归档,未入库:`Qwen_vl/outputs/rres_natural_roi/cpu_complementary_phase_receiver_check_20261202/report.json`） · 置信度等配额回放（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_low_crop_confidence_replay_20261202/report.json`）

同一低清 RGB 的半尺寸转写分歧已完成开发回放。25% 配额下，TextVQA 和 ST-VQA 分别比全低清多 +3.13 共识分点和 +1.65 ANLS 点，均低于字高与低清 OCR 平均置信度两条基线。停止这版规则。逐题回看相同配额的事后上限为 +9.00 和 +2.95 点，已有 ST-VQA 面板中可检测的排序差异较小。 转写分歧回放（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_low_crop_stability_replay_20261202/report.json`） · 事后上限的逐题差值（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_low_crop_confidence_replay_20261202/report.json`）

下一项机制候选检验同一字高下原图实际保留的笔画是否决定补采收益。先用已接触小字图验证图像与 OCR 接口。固定整图上下文、题面、物理框、接收尺寸和视觉 token，比较实际低清、原图及只滤去目标字高频的原图，同面积邻区滤波作为编辑控制。另在未接触原题提前按低清字高和原图可辨细节分层，用自然原图与实际低清同框比较，验证收益能否提前区分。同批保留原生整图和题面升清。两项均成立才在第二语料和第二视觉底座确认。若进入方法路线，按同一原图访问配额对齐字高、低清 OCR 和读答置信度，所有定位与 OCR 成本进入计时。近期工作已经包含模型置信度引导的补采和裁剪／压缩路由。 [重取样置信策略](https://arxiv.org/html/2611.26904v1#A11) · [裁剪与压缩路由](https://arxiv.org/abs/2611.14469)

此处的补采配额表示采用原图裁框的题数。TextVQA 已知框的低清裁框与原图裁框端到端中位数为 812.71 ms 和 812.74 ms，两臂都打开原照片。若将配额选择写成效率贡献，需要实际受限的原图访问路径，并测量原图解码与传输、额外 OCR、定位和推理全程。 [已知框计时](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`）

## 目标词滤波实测后的判断

TextVQA 的 18 张已接触小字父图在独立 OCR 七例转写损失和逐图匹配剂量下，邻区滤波比目标滤波高 33.33 个共识分点（+11.11 至 +55.56）。与邻区等量编辑相比，干预落在目标位置才掉分。这个先导保持局部网格和预算，对给定词框的局部像素作用提供了因果证据。完整原图与低清的实际来源效应是 +40.56 点，同一 Gaussian 滤波消除了其中 8 个提分题里的 4 个，并使 2 个低清本来能答对的题降分。滤波结论需要用原图中直接替换同框真实低清数据的实验验证自然来源效应。 六臂报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stroke_filter_gray_20261202/analysis/report.md`） · [下一轮预注册](rres_roi_stroke_actual_transfer_20261202.md)

近期工作的近邻包括整块同尺寸原图与实际低清裁框比较、在固定表示上引导并阻断目标证据使用，以及在一致预算下对比目标与等面积邻区删除。当前可检验的差异是同一裁框内使用真实低清与原照片像素做目标区局部的正向去除和逆向恢复，逐图用相邻自然像素的等剂量交换控制，并在项目此前未答的原题集合上完整保留正效应、负效应及无效题。两种视觉底座与自然收益的可预测性仍决定论文贡献范围。 [何为放大收益](https://arxiv.org/html/2611.26904v1#S3) · [可读证据和问答](https://arxiv.org/html/2609.25770v1#S3.SS2) · [R³Sieve 的等预算目标删除](https://arxiv.org/html/2611.24060v1#A2.SS3)

## 实际低清替换外部复验后的方向

43 张独立 ST-VQA 原题的正向条件没有过门槛。邻区减目标 −1.86 ANLS 点（−9.30 至 +5.58），逆向目标减邻区 +3.49（0.00 至 +8.72），原图减低清 +2.33（0.00 至 +5.23）。两个原图邻区替换损失会影响正向对照。全样本中只有一题两个位置对照均提分，该题的自然原图增益为零。对原图与实际低清的高频对比量在固定 25% 补采配额下只有 +0.58，低于字高 +1.74 与低清 OCR 置信度 +1.16，停止当前频谱排序。 正式八臂报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stroke_actual_transfer_final_replay_20261202/analysis/report.json`）

3 个自然补采提分都来自原图 OCR 可读而低清 OCR 读错的 8 图。三个案例中任一互补区域单独改用原图像素都达到完整原图得分，词框内的真实像素移除未消去这三次自然提分。新的鉴别问题是补偿来自落在人标框边缘外的重采样信息，还是来自更远的图像线索。同一张图固定布局，逐圈增加用实际低清替换的目标范围，并独立测近边与远处原图环带的逆向恢复。首先在这三个已接触见证做诊断，再在未查看答案、以冻结 OCR 转写事先划分的真实问题上检验。人工框和联合 OCR 所需的原图访问仍分别记录。 三个互补见证和环带可行性（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stroke_actual_transfer_followup_20261202/report.json`）

## 独立先导后的选题决定

优先检验**固定低视觉预算时，哪些已知位置的小字问答错误需要补采原图像素，起效的像素落在哪里**。把低清像素复用、局部原图恢复和整图升清放在同一原题上比较。Merger 的局部特征交换只有在发现可重复的行为差异后才有清晰的解释对象。现有自动选框在全量 TextVQA 低于原生 0.45 个共识分点，当前先做机制鉴别。工程路线需要在独立真实问答中测到定位、读图和推理合计的成本优势，并胜过原生整图及题面升清。 [基线和部署结果](RESEARCH_CURRENT.md)

三个已看过答案的例子中，一张只恢复目标 28×28 合并单元以外的实际原图像素便达到完整原图得分。24 张新图中，紧词框 OCR 仅原图读对的 6 图，模型在两锚点全得满分，闭包外补采损害一题。其余 18 图逐臂同分，完整原图在整个名册没有新增提分。外侧起效保留作开发例证。停止单独用紧框 OCR 分歧入组，该先导没有足够的低清错答来估计补采恢复。 开发例证（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stroke_ring_grid_witnesses_20261202/analysis/report.md`） · 独立先导（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stroke_ring_fresh_pilot_20261202/analysis/report.md`）

回看此前的独立 TextVQA 实验，36 张小字图中同框低清有 13 张字面错答，其中 8 张由同框原图救回，包含 6 张原生整图与题面升清也字面错答的题。独立 ST-VQA 接收尺寸面板的 36 张小字图对应 5、3、1 张。面板各自保留，回看只用于估计新队列的有效病例数。 锁定复算（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_source_lowfail_yield_20261202/report.json`）

下一轮先按父图身份、自然文字、字高和可容纳两种等预算裁图的几何冻结窗口。对全部合格照片保存原生整图、题面升清、同框实际低清和同框完整原图。条件分析用实际低清锚点的归一化字面错答，锚点答复签收后再解封原图和干预结果。保留完整队列的平均分、各阶段分母和低清已正确题的损害。机制比较在未见干预答案时锁定同像素重编码、只恢复目标视觉单元、只恢复单元外和邻区等面积等实际残差对照。优先区分完整原图带来的可用收益与干预能归因的位置。下一轮的进入条件是独立合格图中至少 12 个实际低清字面错答、其中至少 6 个完整同框原图字面救回。通过后再核验目标恢复相对等剂量邻区是否在独立父图上有净收益，并在另一视觉底座复验。

项目已有 TextVQA TRAIN × TextOCR 的完整元数据交叉没有剩下能同时满足未开图、原题唯一词框、字高小于 12 像素、匹配预算布局和整图升清对照的父图。新队列来自仍未开图的 ST-VQA 储备。保留 40 图已取图窗口的所有排除，不用这 24 图补充病例。新窗口按此前各档冻结哈希顺序取剩余的小字父图，6–9 和 9–12 像素分开登记。按预定档内顺序取图，正式筛查前保留固定的完整窗口。 冻结的 ST-VQA 候选储备（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stroke_ring_fresh_supply_20261202/unopened_reserve.json`）

Ge 等已区分复用、同像素重编码和增采原图，Cheng 等也已在固定文字图块时通过更换合成场景改变转写。论文候选的增量集中在自然原题、真实模型入口的原生网格约束，以及对新像素空间位置的同图干预。若自然救回只发生在已知位置且局部效应不能独立复现，这组数据保留为机制边界，重新选题。 [放大来源分解](https://arxiv.org/html/2611.26904v1#S3) · [固定图块的场景对照](https://arxiv.org/html/2609.34781v1#A8)

151 张独立 ST-VQA 通过四臂病例门槛，实际低清错答 18 道，完整原图精确救回 6 道并损害 2 道。原图减实际低清 **+2.98 ANLS 点**（+0.58 至 +5.83）。六组救回答复均包含实际字符变化。两种强整图也答错的四道中，完整同框原图修复了公交车目的地、衣服的字母、滑板贴纸字母及摩托车上方的单个数字。六个救回例中的五个具备不接触其他标注词的完整目标闭包。人工词框和固定裁图预算界定该结果。 完整实验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_replay_20261202/analysis/report.md`） · [闭包方案](rres_roi_source_lowfail_positions_20261202.md)

论文主线可进一步聚焦在**补采来的视觉细节怎样成为目标位置上可用的小字证据**。123 张合格图中只补目标单元相对实际低清为 +2.93 ANLS 点，只补外围为 +0.60。五道干净闭包的完整原图救回题中，目标单元恢复五题，外围两题。两道外围救回的例题只交换供体的目标槽位即可答对，只交换外围槽位保留低清错答。目标原始 patch 投影完全相同，差异在第一个视觉块出现。第一次测试到有效目标移植分别在零基视觉块 3 和 7，两个例子的有效表示在 merger 前已形成。位置剂量不同，层间移植限定于两个按已见结果识别的案例。后续先用同图第二底座复验路径，再换独立原题验证范围。 位置效果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_positions_20261202/analysis/report.md`） · 目标槽位（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_slots_20261202/analysis/report.md`） · 层间干预（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_slots_sweep_20261202/analysis/report.md`） · 第二底座名册（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_source_lowfail_glm_window_20261202/window.json`）

另一批独立原题把原生整图实际预算降低到 80–90 个 token。97 张中，完整原图补采精确救回 22/36 道低清错答，只补外围救回其中 3 道并损害 7 道低清已经答对的题。三道外围救回全部进入预定表示干预。`W` 和 `H` 的目标位置供体输出独自足以救回，`M` 的两个单组移植都未救回，完整局部输出的精确重放救回。三个外围位置单组移植均未救回。主线应同时解释**来自外部的像素何时经视觉编码留在目标位置，以及何时依赖目标与外围编码输出共同作用**。当前强证据是在两个预算下用独立照片复现同一 Qwen2.5 视觉编码路径，其他冻结模型的同图问答单列。 独立六臂（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_budget96_20261202/analysis/report.md`） · 三例已锁定的层间复验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_budget96_slots_20261202_v2/analysis/report.md`） · GLM 同图实验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_glm_scoring_20261202/analysis/report.md`）

高预算同图复验中，GLM‑4.1V 和 Qwen3‑VL 的实际低清各错 5 题，只补外围精确救回各为 0。两模型各有两道完整原图救回，两道都可由目标单元单独恢复。原 Qwen2.5 的两个外围见证在 GLM 低清均答对，Qwen3 低清答对一题，另一题四臂均错误。当前跨架构结果约束外围救回的普遍性。下一项跨域检验已固定 76 个 InfographicVQA 候选，保留人工原题、官方 OCR 词框和相同 16-token 局部预算。这些候选均没有已登记问答或已入组图片重合，其中 20 张曾被旧实验程序读取用于指纹筛查。原问题的词框指代和近重复需要在问答前盲核。 GLM 复验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_glm_scoring_20261202/analysis/report.md`） · Qwen3 复验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_positions_qwen3_20261202/analysis/report.md`） · 跨域候选冻结（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_source_lowfail_infovqa_budget96_window_20261202/window.json`）

## 信息图复验后的论文取舍

**主问题更新为低视觉预算下，数值字形和字段选择分别由哪里提供证据。** 55 道独立原题上，只补目标相对实际低清在 Qwen2.5、Qwen3 分别提高 22.55、20.42 ANLS 点。Qwen2.5 的紧词框准确残差加回比同足迹的等量置换加回高 11.05 点（+3.77 至 +19.45），表明恢复位置正确的像素排列对读出有额外作用。反向两个编辑都显著损害原图，无法由其差值验证空间排列的双向作用。两种双视图 OCR 排序均未赢同配额字高。低于四像素的 23 张信息图观察到更强补采效应，但与原 ST-VQA 缺少共同几何支持。自动路由保持为对照。 [两代 Qwen 的复验](RESEARCH_CURRENT.md#最新实验终态) · 残差和配对区间（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_infovqa_residual_20261202/analysis/report.md`）

Qwen3 的 `Dogs` 个案中，补清目标数字仍答同页另一个字段的 `13`，维持目标低清并补清 `Dogs` 才答 `9`。用同页、近剂量的 `Cats` 换入同一区域又答 `13`。这与 ST-VQA 若干无其他官方词框的外围见证形成可检验的两类情形。论文可用独立自然原题分别计量字符供给与字段选择，并在发现真实救回后验证同格表示的充分性。投稿所需的新增证据是这种行为在独立父图和第二个视觉底座可重复，以及匹配非目标对照后仍保留。 标签像素干预（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/source_lowfail_infovqa_qwen3_field_20261202/analysis/report.json`）

新验证集的元数据筛查已列出 30 张图、54 条原问题的可分离数字与标签，按父图配对的几何候选只有 11 图。先排除历史曝光并盲核每对字段是否可由原题唯一指到。再在相同上下文和同一视觉网格上交叉低清或原图数字，与低清或原图标签，保留错误是否落在另一可见数字字段的计数。两道原题互换时应共享视觉输入，目标和竞争数字均在作答前标定。不同标签的天然对照与等剂量置换各有物理核验。样本应按父图计量，44 个候选问题对不构成 44 个独立证据。 新验证集几何筛查（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_boundary_val_geometry_20261202/report.json`）

## 成对原题后的取舍

VAL 全量已进入早期项目问答账本，故其新臂属于已曝光先导。独立盲核的 14 张成对图和 2 张单题图上，30 道自身裁框题的标签补采使 Qwen3 和 Qwen2.5 的正确数分别变化 0 和 −1，预定位竞争字段的正向修复均为零。数字补采的正确数各多 1 与 5 道。在由另一原题合法字段生成的竞争裁框上，Qwen3 的一个错字段被只补标签救回，Qwen2.5 在同题低清已答对。备选解释必须区分数字可辨、标签可辨和模型是否被局部区域提供的已有数字吸引。 独立两模型与 OCR（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_factorial_train_comparison_20261202/report.json`）

同图 `Dogs` 的标签作用在最终 merger 和三个 DeepStack merger 的输入、输出均可通过同位置供体复现。仅替换标签组让答案从 `13 million` 转成 `9`，仅替换数字组不能复现。剔除标签组的局部供体失去作用，剔除数字组仍有效。各配对边界向语言侧交付的视觉张量和生成逐位一致。结果说明这个有效信息已经位于 native merger 入口的标签槽位，也保留在其出口，对每条视觉流的独立必要性和较早层的形成时点尚无独立干预。 输入和输出的实际移植（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_qwen3_field_slots_20261202/analysis/report.json`）

接下来的双字段控制在同一组父图上将两个裁框分成各 8 个视觉 token，保持全局低清上下文和总预算。定义两个数字始终给定相同物理入口，在同样位置使用原标签或两条同页标签对换。按两道原问题的组合报告是否都改答为对方预标数字。等剂量扰动要和真实标签身份更改区分，并用独立转写证明两个数没有变化且换后标签可读。此设计先在已作答图检验，之后用独立父图和另一视觉底座估计可复现率。低预算条件下的双向字段改答可能为标签读出提供进展。现有新图和已曝光验证图的标签补采结果仍限于个案。图例互换、最近邻标签和固定 token 视觉补采已有近作，因此投稿主张还需建立可复现的低预算双向改答。 [双字段物理输入](rres_roi_infovqa_field_train_supply_20261202.md#两个字段同时输入的等视觉预算对照) · [近邻字段比较](https://arxiv.org/html/2611.38849v1#S4) · [语义图例及层间图表比较](https://arxiv.org/html/2609.13745v2#S6) · [同预算已有像素与新增像素](https://arxiv.org/html/2611.26904v1#S3)

双字段同时输入实测 13 图，Redlands City 原题低清答同图另一个已标定的 `2.70`，数字输入保持低清时补清标签改为 `77`。反事实双向标签交换实测 2 张已曝光图，其中温哥华与多伦多的两题随标签互换同时改为对方的数字，逐 patch 等剂量置换只出现一个方向的改答。另一张时间线未出现双向改答。数字内容的恢复维持为主量化结果。字段部分的验证对象为低预算下的可读竞争数字和明确标签身份，扩大前先确认双向因果效应能在未作答父图、低标签剂量和不同视觉底座上共存。 同时输入结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_factorial_train_two_roi_qwen3_20261203_v2/analysis/report.json`） · 互换结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_two_roi_label_swap_score_20261203/report.json`）

## 12 月 3 日的选题与继续投入标准

优先检验**固定视觉预算下，两种不同的答错原因能否预测不同的修复方式**。在同一份低清输入上，用同一模型按位置转写两个印刷数值，再做原题问答。保持位置、视觉 token、整图上下文和文字以外的像素固定，分别补数字、补标签。只补数字恢复转写和问答，支持字形读出受限。两个数字已经可转写，原题误答预标的竞争字段，且只补标签恢复而只补数字无效，才计入严格的字段选择修复。换标签后两道原题同时转向对方数值而等剂量打乱不产生双向改答，单独作为标签身份的反事实证据。两类计数的分母和被干预的模型分别登记。 [独立自然图协议](rres_roi_infovqa_field_independent_20261203.md)

《Reading Right, Answering Wrong》已在固定视觉表示下用定位转写区分字词可读性和问答证据使用，并用字段提示及自身转写恢复答案。《What Does a Zoom Actually Add?》已分离旧像素重编码与新增源像素。《TerraArt》已用转写对照验证图表及地图的近邻绑定错误。《Inside VLM Chart Reading》已在柱图互换图例并定位相关层。可检验的差异是让自然原题的两个独立局部因素按同一预算和等剂量分别变化，以双向改答排除一般性扰动，再在留出图上前瞻预测该补哪一部分。用字高、统一补数字和定位转写引导作为预测或修复对照。 [定位转写与引导](https://arxiv.org/html/2609.25770v1#S3.SS2) · [同框缩放](https://arxiv.org/html/2611.26904v1#S3) · [近邻绑定](https://arxiv.org/html/2611.38849v1#S4.SS2) · [图例与层间定位](https://arxiv.org/html/2609.13745v2#S6)

当前小批次用于决定是否扩大。至少两张项目未作答的独立父图出现超过扰动对照的定向改答，其中至少一张具备只补标签有效、只补数字无效的自然修复见证，才把字段选择扩大为论文主实验。随后在第二种视觉架构和独立来源复验，按父图对齐真编辑与等剂量对照，报告净差与区间。在能满足全部条件的图上，把严格事件率 20% 作为评估常见失效的规划值。若累计至少 14 张合格父图仍为零，单侧精确上界低于 20%，收回常见失效主张。合格图不足时，仍报告入组漏斗与区间。样本小批次的继续标准只决定后续投入。

Merger 诊断以具有低清自然错例和选择性恢复证据的父图为前提。只有同一评估在边界前可读、边界后变得难读，且匹配剂量的干预能改变问答并排除位置重排，才支持该边界造成证据损失。R-res 和按题面整图升清继续作为同预算和端到端对照。温哥华／多伦多先导在真实低清标签互换时只剩一个方向改答，和等剂量打乱相同。它划定了这一先导的标签清晰度边界。 低清标签结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_two_roi_label_dose_qwen3_20261203_v2/analysis/report.json`）

## 独立五臂完成后的选择

优先检验**补清竞争数字是否会强化错字段，补清对应标签能否消除这个副作用**。16 张独立图的实际低清、数字、标签、两者和原图臂分别答对 25、23、21、27、29 道。数字先补清后，6 道指向竞争字段。再补标签挽回其中 4 道，涉及 3 张图，其中 2 道原本低清正确。数字低清的 2 道竞争字段错答均未被标签单独救回。标签与数字的交互在本批为探索性 +25.00 pp（+6.25 至 +46.88），前批为 +3.85 pp，区间跨零。另在 4 张独立三臂条件中观察到 1 张清晰标签的双向改答。自然低清结果尚未达到把标签单独失效写为常见现象的投入门槛。 交互复算（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_factorial_interaction_20261203/report.json`） · 三臂实验（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_natural_holdout_label_swap_qwen3_20261203/analysis/report.json`）

在新的成对原题上，指定同一处数字为补采对象。对于一个原问题它是目标数字，对于另一个原问题是竞争数字，两题共享完全相同的图像和布局。分别交叉真实数字补采、等剂量数字打乱和标签保留或补清。先通过同一模型按位置转写确认被补清的数字实际获得读出，保持另一处数字和非试验区域逐位相同。主终点是竞争数字被补清后原题向该数值偏移的净变化，以及真实标签补采对该偏移的调节，报告未编辑目标问题及互换对象的对称比较。提前固定父图和方向判据，按父图报告区间，要求新父图和不同视觉架构同向。若这个交互在独立条件下消失，收回它作为论文主张。清晰标签双向响应、merger 单例和整图基线仍各自按实测范围使用。 [原生双字段设计](rres_roi_infovqa_field_independent_20261203.md)

同图定位转写显示，只补数字后第二、第三张图分别转写对 6／13 个数字（各 16），把第二张错答成第三张数字有 10 次，反向有 2 次。下一项先在同批图反转两张局部图顺序，以同题对照检查错字段是否随展示位置改变。新图确认同时平衡局部图顺序。若联合作用随第三张图身份改变而消失，优先解释为多图槽位偏好。开放模型偏向末尾图这一现象已有正式论文报告。清晰标签互换仍只证明被干预实例中变化的标签影响回答。 位置转写（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_number_transcribe_natural_qwen3_20261203/analysis/report.json`） · [多图位置偏差](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Identifying_and_Mitigating_Position_Bias_of_Multi-Image_Vision-Language_Models_CVPR_2025_paper.html)

换序对照在已作答的 16 图上执行，所有裁图内容、整图、题面和实际预算不变。先看 13 张局部网格等形图的成对变化，两局部在固定绝对 mRoPE 地址上交换内容。再报告全部 16 图，额外三图的有序 mRoPE 随网格不同而改变。分别统计错误是否随竞争字段移到最后一张而增多，以及标签补采的交互是否随展示顺序改变。此检查用于排除已见面板的布局解释。新父图的主终点对两种展示顺序等权，辅报两顺序各自的方向。 换序前冻结（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_natural_holdout_reversed_two_roi_qwen3_20261203/freeze.json`）

新图检验逐一补采两个数值槽。每个槽在两种局部图顺序中均交叉四个条件，真实数字补采或逐 patch 精确等剂量打乱，标签保持低清或恢复真实源图。一张图的两道原题共享每个条件，其中一道把该槽当目标，另一道把它当竞争字段。主要对比是数字真补采相对打乱增加竞争字段错答的差，以及补清标签减小该差的程度。只补目标数字的问答和转写用于验证操作有效性。保持两处数字中的另一处、非标签区域、整图和实际预算逐位或逐项相同。转写另报同图视觉位置、交换顺序和孤立裁框三种证据。样本资格只基于盲审、原生几何和逐 patch 控制。ChartQA 的一个独立筛查未得到合格图。DUDE 作者的同页答案框给出 TRAIN 117 页的元数据上限，接下来先核验独立页可用性和印刷标签。 [ChartQA 筛查](rres_roi_chartqa_field_ocr_reserve_20261203.md) · DUDE 配对计数（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_dude_numeric_pair_supply_20261203/report.json`） · [DUDE 作者发布](https://zenodo.org/records/7662385)

换序在同批 16 图上完成，两顺序的只补数字均有 6 道答竞争字段，再补标签均救回 4 道，3 道重合。13 张保持完整绝对 mRoPE 的图上交互方向也一致。原题误选竞争字段未表现出位置转写中的末尾偏好。独立四图的 GLM 与 Qwen3 均在同一张健康／教育图出现清晰标签的严格双向改答。两张未作答备用图的两种顺序和四个逐数字对照均通过物理及 OCR 门槛，用于核验逐槽定向假设。 换序复算（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_factorial_order_comparison_20261203/report.json`） · GLM 独立复核（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_natural_holdout_label_swap_glm_20261203/analysis/report.json`） · 两图逐数字控制（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_infovqa_field_natural_holdout_reserve_digit_sham_20261203/report.json`）

两张未作答图已完成。`1923` 所在的数字槽真实补清相对打乱在两种图序下都救回问 `1923` 的题，同时使原本已错的 `1650` 题转而回答 `1923`。补清标签没有阻断这种误选。`1650` 自身的数字只在标签同步补清时恢复正确答案。第二张图各臂都正确。下一轮应把标题级主张收窄到**同一数字细节的选择性补采会随问题改变作用方向**，分别记录真实数字的错误吸引、从原本正确变错的损害，以及自身目标的恢复。把标签清晰度保留为可能调节条件，用新图跨来源和另一种视觉架构检验。当前单图结果不足以建立频率、稳定的标签修复策略或训练方案。 两图完整结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/infovqa_field_natural_holdout_reserve_digit_sham_qwen3_20261203/analysis/report.json`）
