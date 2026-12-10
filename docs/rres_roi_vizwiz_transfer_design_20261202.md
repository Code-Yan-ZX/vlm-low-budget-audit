# VizWiz 原题的固定总预算源像素复验

在 160 张独立 TextVQA 原题上，保持同一裁框、语言接收格及原生总视觉预算，原图来源比低清来源提高 7.75 pp。VizWiz 测试相同干预能否迁移到另一种真实拍摄问答。该数据集的证据多边形覆盖人标答案区域，可能包含一组词或周边语义线索。单独报告多边形覆盖尺度及实际整图预算。 [TextVQA 确认](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · [VizWiz 答案定位](https://vizwiz.org/tasks-and-datasets/answer-grounding-for-vqa/) · [人标视觉技能](https://vizwiz.org/tasks-and-datasets/vision-skills/)

候选以 VizWiz TRAIN 原图、原题、十票答案、至少 4/5 人标文本技能票和至少 6/10 单字段答案一致性筛选。标注多边形有效，带固定边距的支持框面积小于原图 6%，长宽比不超过 8。已冻结 89 个候选的排序和每张图在公开 ZIP 中的条目，目标是按固定顺序取首 64 张通过图像复核、历史排重和结果盲核的候选。早期表格上的原生视觉 token 分别为 234、266、494，各有 14、10、65 张。高低预算分别报告。单个父图只参加一次。若不足 64，先记录真实排除原因后在正式问答前决定是否另取范围。不能根据模型答复替换候选。 候选清单（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_vizwiz_transfer_candidates_20261202/candidates.json`） · 准备审计（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_vizwiz_transfer_candidates_20261202/preparation_audit.json`）

四臂为原生整图、统一整图请求面积 +18%、降一点分辨率的完整上下文加 16-token 同框低清裁图、相同上下文加 16-token 原图裁图。低清裁图使用这次实际送入的上下文 RGB。两条裁图臂共用文本、框、视觉接收格和同一完整上下文，逐题总 token 与原生相差不超过 3 且不超过原生。四臂都只进行一次视觉编码。沿用冻结模型和原问题，不提供候选字符串或文字提示。验证原图／低清额外来源差是唯一的正式主比较，方向正、至少 +5 pp、父图配对 95% 区间下界大于零为通过，原图裁图对原生及整图 +18% 为次要比较。沿用十票共识口径并核验 VizWiz 官方评分规则。独立报告照片输入成本和固定 16-token 生成成本，坐标由标注提供。

固定顺序前 4 张的 HTTP 范围、压缩条目 CRC、原始 JPEG 尺寸、方向和历史图像排重均已核查。其中三张实际原生／统一升清／双图预算为 494／588／491，一张为 266／336／263。低清与原图裁框的 RGB 已核对有差别。预检只验证原图供应与栅格。 四图预检（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_vizwiz_transfer_pregate_20261202/manifest.json`）

正式运行在一张 A40 上完成 256 条问答、8 条真实身份门禁和 96 条定长计时。计时按原生视觉 token 是否低于 400 分两组，每组按冻结哈希顺序选 6 图，每臂两次固定生成 16 token。若某组不足 6 张，用另一组尚未选中的下一张按哈希顺序补足。门禁按两组各取 1 张的规则执行，缺组时从同组顺位补一张。加载后限时 1,200 秒，模型参数冻结。GPU 启动前逐题核验从原 JPEG 重建的四臂实际像素输入。主对比全部 64 个父图配对，分预算档的比较用于描述来源效应的适用范围。实图盲核只看原问题、在原图上标出的人标多边形及局部放大，允许查原始照片，评审不接触各臂图片、模型输出或比较结果。
