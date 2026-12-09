# 独立复验同像素放大改变了什么

2026-12-02。已接触的 305 张 TextVQA 图上，同像素放大提高 4.26 pp。交叉后，在相同 B 语言布局下，B 视觉供体相对 A 供体提高 4.59 pp（95% 配对区间 +0.66 至 +8.52）。把 A 向量铺到更大的 B 语言布局净减 1 题。最近邻与面积加权的原生网格搬运、首个全局块的特定跨窗定位均未通过各自门槛。下一项鉴别先检验原生放大和固定 B 布局的供体差能否在独立数据上复现。 [交叉报告](../Qwen_vl/outputs/rres_merger_crossover/run_20261202/analysis/report.md) · [面积聚合报告](../Qwen_vl/outputs/rres_merger_coverage/run_20261202/analysis/report.md) · [首个全局块结果](../Qwen_vl/outputs/rres_first_global/run_20261202/analysis/report.md)

## 独立数据来源

候选为固定版本 ZoomGainBench 的英语题面开放 OCR 原图。已核对 1,000 条官方标注、941 张图像路径和 434 条开放 OCR，图像路径全部在固定发布的 ZIP 索引上。图片档案支持区间读取，已核验 64,934 字节中心目录，尚未物化图像。题面由数据作者的模型生成并经人工筛选，证据框通常是上下文区域。用英语原题和官方答案评测，检测到重复图时按父图排重。与本仓库已接触图片及同来源各发布的图像重叠仍须用图片字节、RGB 和适用的近重复索引核对。 [作者基准与构建协议](https://arxiv.org/html/2611.14076v1) · [固定版本数据](https://huggingface.co/datasets/inclusionAI/ZoomGainBench/tree/cf77d2f028920a3cac51a7931e88688b1df52bf6) · [已校验的 CPU 档案索引](../Qwen_vl/outputs/rres_same_pixel_external/cpu_inventory_20261202/zip_index.json)

## 复验条件

先以固定哈希选取至多 128 个去重后的图像父图，每图一道公开开放题。问题字段须能直接按单一参考词或数字串评分。沿用 Qwen2.5-VL-7B 的 R-res20 原生 A 网格和 +18% 请求面积得到的 B 网格，并核对 B 实际网格的两轴都增长。B 只读取 A 栅格的双三次插值。三臂分别自然生成原生 A、同像素放大 B，以及在完整 B 语言布局下读取 A 原有向量的确定性复制。沿用三臂一致的短答提示与原英语题面。`BB−AB` 是主要对比，两条件逐图核对 B 位置与预算、实际 A/B 供体和原有权重。原生 `BB−AA` 验证基线收益，报告 `AB−AA`。分母包含全部纳入图像，不看初跑答复来选题。

严格字面匹配是主要指标，保持与 305 图实验的对比口径。提示要求只在 `<answer>` 标签内提供转写，保留大小写、空格和符号。字面评分取最后一个完整标签里的内容，若整条无标签则使用完整原答复。前进门槛要求 `BB−AA`、`BB−AB` 的父图配对 95% 区间下界均高于零，且 `BB−AB` 点差至少 2 pp。次指标沿用作者的连续阈值 ANLS，即相似度达到 0.7 时保留相似度，否则记零，评分依赖作者的答案标签提取。次指标两项点估计均须为正。记录标签遵循率。本轮固定短答提示，与作者报告的先推理提示有别，分数只在本轮三臂相互比较。 [作者评分实现](https://github.com/inclusionAI/ZoomGain/blob/925ad1295c3ac0e25463339dcf89e20ff5125f64/eval_ZoomGainBench/benchmark_core.py) · [作者评估协议](https://arxiv.org/html/2611.14076v1#S5)

两张固定图上各运行 5 条真实门禁，分别核验无 hook AA/BB、接入映射 AA/BB 和 AB。正式阶段执行 128×3 次自然问答，少于 128 张时使用所有合格图并报告实际规模。单请求实际执行一次供体视觉编码，最多生成 2,048 token。Qwen2.5-VL-7B 使用与历史一致的 BF16 SDPA，加载后最多运行 1,800 秒，使用独立冻结目录 `Qwen_vl/outputs/rres_same_pixel_external/run_20261202/`。此次不训练。此前 240 张 TextVQA 留出分开保留。
