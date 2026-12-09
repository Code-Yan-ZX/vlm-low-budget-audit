# TextVQA 已知位置窗口的 CRAFT 检测诊断

沿用 15 道历史同框原图提分题及其已冻结的 40 个固定半幅窗口。各窗长边 320 和 384 时两臂收到逐位相同的 RGB 预览。以 384 为主，320 作分辨率对照。同窗配对比较现用 PP-OCR 检测与 EasyOCR v1.7.2 的 CRAFT 检测。权重使用 EasyOCR 发布的 `craft_mlt_25k.pth`。不训练，不运行识别器或新增 VLM 问答。 原窗复核（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_operational_confirm_local_window_diagnostic_20261203/target_window_ceiling.json`） · [CRAFT 论文](https://openaccess.thecvf.com/content_CVPR_2019/html/Baek_Character_Region_Awareness_for_Text_Detection_CVPR_2019_paper.html) · [EasyOCR v1.7.2](https://github.com/JaidedAI/EasyOCR/tree/v1.7.2)

- 保留共同整图 384 的原 PP-OCR 组件。两臂只替换该窗的检测器，组件映射回同一整图坐标后调用既有 `_candidate_scores`、`_decide` 和相同门槛。CRAFT 用上游字符与连线的原生后处理，`text_threshold=0.7`、`link_threshold=0.4`、`low_text=0.4`，采用旋转框的轴对齐包络，字符响应峰值截到 0–1 作为排序的检测置信度输入。PP-OCR 使用原组件规则。检测分数的语义有差别，主要指标是候选池可用性，最终选中另列。
- 维持同一 112×112 接收几何，主标准为覆盖 ≥99% 且投影字高 ≥8 px，另报覆盖 ≥95% 与字高 ≥12 px 的敏感性。统计一张父图是否至少有一个可用窗口，以及逐窗命中。两种检测器用同一图同一窗交错跑两次，3 个 CPU 推理线程，计入预览、检测、原生后处理、映射、排序与拒选。开图和共同整图检测单列。权重载入独列，计时从预热后开始。
- 以 384 档为准，至少净增两个有可用候选的父图，才值得以该检测器做独立复验。直接替换 CPU 前端同时需要本地开销不高于 PP-OCR。遇到覆盖提高与 CPU 变慢并存的情况，下一步可以用同驻 GPU 的完整请求比较性能。该实验使用已知位置，上限不视为自动定位收益。
