# 固定视觉输入下的字符输出顺序鉴别

同一个低清词框里，先输出最后两个字符能否改善它们的识别，并提高完整词的精确率？在已作答的 16-token 低清 HierText 自然裁框上，按首尾字符统计纯字母数字输出，首字正确尾字错误与尾字正确首字错误在 Qwen2.5 为 10 对 4，在 Qwen3 为 5 对 2。限定目标至少 5 字符且生成长度相等后，分别只有 1 对 1 和 1 对 0。较长词的探索信号很弱，字形清晰度与模型生成历史仍需独立鉴别。新实验在同一像素和视觉位置上改变输出顺序。 Qwen2.5 账本（本地归档,未入库:`Qwen_vl/outputs/rres_natural_roi/natural_roi_20261202/analysis/report.json`） · Qwen3 账本（本地归档,未入库:`Qwen_vl/outputs/rres_natural_roi/natural_roi_qwen3_20261202/analysis/report.json`）

PARSeq 和 NDOrder 用专用训练使文字识别器学习多种输出顺序，FaithC4 测量视觉模型把看到的变形文本改写为更常见的形式。近期的长图表提取研究已在同图反转输出顺序，并发现错误位置随顺序改变。这一轮把相同的干预思路落到固定低视觉预算、单词内的短输出，同时要求完整转写有净收益。 [PARSeq](https://arxiv.org/abs/2207.06966) · [NDOrder](https://www.sciencedirect.com/science/article/pii/S0957417424006377) · [FaithC4](https://arxiv.org/abs/2607.21617) · [长图表提取](https://arxiv.org/abs/2611.35166)

## 输入与干预

使用 32 张未进入项目前序模型回答的 HierText 验证原照片，每父图一个干净的 5–12 字符词框，字母和数字按作者字面匹配。先用与旧实验相同的低清源像素和 16-token 接收格，选样先核父图身份、框方向、实际数字与像素几何。真实词长、答案、已有 OCR 文本均不进入模型。四张开发或身份门禁图另行登记并沿用匹配的输入。所有正常臂使用同一张裁图、同一视觉网格和同一视觉位置，各回答一次。身份核验记录归一化图像张量和实际视觉编码输出的摘要。

| 条件 | 提示文本 |
| --- | --- |
| 整词 | `Transcribe the text exactly as shown in the image. Copy the visible characters. Reply with the text only.` |
| 前段先输出 | `Transcribe the text exactly as shown in the image. PREFIX is all characters before the final two. SUFFIX is the final two characters in the order shown. Reply with one line using exactly this order: PREFIX\|SUFFIX. Do not print the labels.` |
| 末段先输出 | `Transcribe the text exactly as shown in the image. PREFIX is all characters before the final two. SUFFIX is the final two characters in the order shown. Reply with one line using exactly this order: SUFFIX\|PREFIX. Do not print the labels.` |

两段条件定义相同的字符分块，并保持说明的顺序。唯一提示变化在输出模板的两个字段顺序。收到分隔后的两块即可确定性重组成原来的视觉顺序。用固定贪心解码与共同生成上限，每臂记录原始 token、自然结束、首 token 和完整生成墙钟。独立同框 PP-OCR 保留为识别能力参照。后续若发展成解释或方法主张，再与近预算原生 R-res 和按题升清比较真实问答与完整请求成本。

## 判别与停止

- 主终点是同一词框的最后两个字符按原位置精确一致的配对净变化，末段先输出减前段先输出。所有正式样本保留在分母中。另报前段精确率、整词精确率和按父图等权的字符错误率。主要口径仅忽略大小写和外部空白。两段答复须有唯一分隔符、非空字母数字前段和恰好两个后段字符。整词答复须为非空字母数字串。总长度不同保留在分母，也单列按格式有效与总长度一致分层的配对结果。
- 继续投入的先导门槛设为末段先输出净多识别至少 4 个末段，并相对两种基线各净多识别至少 3 个整词。格式合规则数每个两段臂至少 29/32。该门槛只决定是否扩大。若仅末尾改善或改善依赖格式，保留为读出诊断，停止当前提示作为方法。
- 若通过，先在另一视觉架构与独立来源复验。再固定同一个提示和视觉状态，将正确或等长错误的前段置于已生成文本位置，核验后段目标的条件分数，以区别已输出内容的影响与提示改变注意位置的影响。分词边界造成长度或目标 token 不匹配的比较独立列出。这个后续干预依赖主要试验通过。
