# ZoomGainBench 提示词地板效应诊断

128 张外部图的三臂正式复验完成，字面精确 AA／AB／BB 为 9／9／8。每个原题已经包含 `IMPORTANT` 开头的转写格式提示，并以 `TEXT` 作输出示例。首轮又追加了一条含标签的格式提示。三臂分别有 29／30／26 次生成 `IMPORTANT` 或 `TEXT`。这次检查测试删去原题末尾模板并使用单一转写指令后，例词复述率与答对数如何变化。 外部复验（本地归档,未入库:`Qwen_vl/outputs/rres_same_pixel_external/run_20261202/analysis/report.md`）

在已接触的 128 张图中，对 `rres-prompt-check-20261202/` 加原条目 ID 做 SHA256 排序，取前 24 个父图。两臂都用原生 AA 栅格和冻结 Qwen2.5-VL-7B 原生加载，逐题各运行一次完整自然生成。原提示臂须逐题复现已归档 AA 答复和生成轨迹。简化提示臂只删去发布题面末尾的格式段，保留问句原字节，并追加 `\nTranscribe the requested content. Give only the answer, preserving the original capitalization, spacing, and punctuation.`。模型、视觉输入、网格、greedy 生成和最长解码均相同。记录 48 次请求，检查真实输入和每题只调用一次视觉塔。此次不训练。

逐题评估项目字面正确性、答案 `IMPORTANT`／`TEXT` 复述和原提示精确再现。简化条件不要求标签。主要解释依据是两臂复述负担与逐题修复／损伤。该批为提示诊断，128 图原比较的结论保持为原协议未达门槛。
