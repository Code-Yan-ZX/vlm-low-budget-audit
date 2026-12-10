# ST-VQA 小字问答的同预算跨语料确认

TextVQA 的独立真题和同图源采样干预显示出固定词框下的源像素收益。VizWiz 的证据框大多高于 24 像素，64 道原题未达到来源效应的迁移门槛。本轮在另一套原始人类问答上用独立人工逐词框配平原生字高和视觉预算，检验小字条件下能否观察到同一效应。 [TextVQA 确认](https://github.com/Code-Yan-ZX/label-connected-zoom/blob/main/results/canonical_tables/roi_readout_160_and_auto_locator.csv)（原始账本仅本地:`Qwen_vl/outputs/rres_roi_readout/operational_confirm_20261202/analysis/report.md`） · VizWiz 确认（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/vizwiz_transfer_20261202_v2/analysis/report.md`）

从固定版本的 ST-VQA Task 1 训练问答镜像取原题和人类参考答案。以原始 COCO 图像 ID 连接 COCO-Text v2 人工词标注，原图使用对应 COCO train2014 JPEG。参考答案归一化后须能唯一匹配原照片中的可辨英文词框。按预设哈希每图只保留一道有有效匹配的问题。CPU 复核包括文件和解码像素、历史父图及感知近重复。按原生网格词框高度 `0,6)`、`[6,9)`、`[9,12)`、`[12,24)` 和 `[24,64)` 取 12、12、12、12、16 个图。实际原生预算限定在 220–300 个视觉 token。候选顺序先冻结，入组以原图、原题和标出的参考词框盲核，评审不接触本轮参考答案表、其他四臂图片和任何模型输出。若实图合格样本不足，先公开缺口再固定最终方案。 [候选可行性实测（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_cocotext_probe_20261202/report.json`） · [ST-VQA 原论文](https://arxiv.org/html/1905.13648) · [COCO-Text v2 发布](https://bgshih.github.io/cocotext/)

比较原生整图、统一请求面积增加 18% 的整图、同框低清裁图和同框原图裁图。双图用同一略低分辨率的完整上下文，再分别发送取自这一上下文或原图的 112×112 局部 RGB 图片。两者的实际视觉布局、原题、位置、掩码及 16 个局部视觉 token 完全一致。双图总 token 不超过原生，差值至多 3。模型权重固定，每次只编码视觉输入一次。ANLS 主评估遵循 ST-VQA 竞赛 FAQ，将相似度恰为 0.5 计入，并报告竞赛公式图将该端点记为零的敏感性。另报字面正确数。主对比为同框原图减低清，点估计至少 +5 pp 且 95% 父图配对区间下界大于零为通过。按字高分层、对原生和统一升清的比较为次要结果，本实验只覆盖已知词框。 [官方竞赛说明](http://rrc.cvc.uab.es/?ch=11&com=tasks)

在单张 A40 上登记 256 次正式问答、8 次真实门禁和 96 次固定生成 16 token 的计时。按原生字高小于 12 或至少 12 像素分两组，每组按固定哈希选 1 门禁图和 6 计时图，各臂每个计时图重复两次。加载后限时 1,200 秒，无训练。GPU 启动前逐一重建输入并校验实际像素，保存逐请求记录和盲核收据。
