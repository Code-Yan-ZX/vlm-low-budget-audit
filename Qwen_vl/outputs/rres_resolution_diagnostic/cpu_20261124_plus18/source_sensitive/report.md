# 对原图来源敏感的三道题

在主 12 题独立完成盲读后，按已揭晓的官方分数另选 A、B、N 零分而 C 满分的题。排除主面板父图，按事前设定的哈希选前三个不同父图。抽样时已知这三题符合该得分事件，盲读时隐藏 B/C 左右、模型回答和十票答案。两个视图在同一 +18% 原生网格上。保存并哈希盲读后，再揭晓左右；六条 B/N 自然请求的 RGB 和 A 祖先已用 SQLite 核对。这组三例为事后条件性诊断。

|问题|A|B|C|N|同一目标框的观察|
|---|---|---|---|---|---|
|[36194 · 谁遇刺](S1/crop.png)|James Fish, Jr.|James Pink Jr|James Fisk Jr|James Pink Jr|标题的 FISK 在左图 C 上笔画分隔更清，右图 B 也可转写全名。模型只有 C 满分。|
|[34954 · 手机上显示的地址](S2/crop.png)|11 labovitch ave|lawrence|W Lawrence Ave|www.lawrence.edu|左图 B 对整个地址的判读较犹豫，右图 C 的字边界更清楚，两侧均能读出 Lawrence。|
|[34626 · 黄色贴纸顶部写了什么](S3/crop.png)|Handling Care|Fridge Care|WARNING|COLD FOOD CARE|右图 C 和左图 B 的上方小黄贴都有 WARNING。旁边还有部分被磁铁遮住的较大黄贴，两者都符合题目中“黄色”这一线索。|

同一网格上替换像素来源可改变答案，36194 与 34954 同时有肉眼可检查的清晰度变化。三例中没有一题能由本次盲读确认“B 上完全看不见、C 上才能辨认”。另一种机制是字段选择，贴纸题提供了一个具体例子。

[分层和盲读判据](plan.json) · [冻结的盲读原文](readings.json) · [逐题输出与图像哈希](results.json)
