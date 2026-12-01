# R-res 固定画布局部放大诊断

**目标框方案通过此面板的继续资格。** 30 道已接触的真实 TextVQA 题各占一个父图，含 19 道历史读字错误及 11 道历史正确题。原生重放仍错 19 道，保住 11 道历史正确题。

|条件|历史错误组准确转写|历史正确组准确转写|全组十票共识分|实际视觉 token|固定 16 均值 ms|首 token 均值 ms|
|---|---:|---:|---:|---:|---:|---:|
|原生 R-res|0/19|11/11|36.67%|234–260|826.43|262.44|
|原图放大目标框|18/19|11/11|100.00%|234–260|819.29|255.94|
|原图放大位移框|6/19|8/11|50.00%|234–260|825.82|265.34|
|低清放大目标框|13/19|11/11|85.33%|234–260|827.43|265.86|
|整图 +18%|12/19|6/11|67.67%|286–324|857.75|292.36|

全组配对按同一父图计量。字面端点沿用历史转写规范化口径，十票共识分另行报告。

|全组配对|字面得／失|字面差及配对 95% 区间|二项精确 p|共识分差及配对 95% 区间|
|---|---:|---:|---:|---:|
|原图放大目标框−原生 R-res|18／0|+60.00pp [+43.33, +76.67]|0.000|+63.33pp [+46.67, +80.00]|
|原图放大目标框−原图放大位移框|15／0|+50.00pp [+33.33, +66.67]|0.000|+50.00pp [+33.33, +66.67]|
|原图放大目标框−低清放大目标框|5／0|+16.67pp [+3.33, +30.00]|0.062|+14.67pp [+3.33, +28.00]|
|低清放大目标框−原生 R-res|13／0|+43.33pp [+26.67, +60.00]|0.000|+48.67pp [+32.00, +66.67]|
|原图放大位移框−原生 R-res|6／3|+10.00pp [-10.00, +30.00]|0.508|+13.33pp [-6.67, +33.33]|
|整图 +18%−原生 R-res|12／5|+23.33pp [-3.33, +46.67]|0.143|+31.00pp [+4.33, +56.67]|
|原图放大目标框−整图 +18%|11／0|+36.67pp [+20.00, +53.33]|0.001|+32.33pp [+16.67, +49.00]|

目标框严格修复 18 题，含 12 道位移框仍错的题。原生正确题损失 0 道。相对原生平均端到端开销 -0.86% [-1.77, +0.11]。相对原生净多对至少两题通过，相对同形位移框净多对至少两题通过，严格修复至少三道历史错题通过，破坏原生正确题至多一题通过，固定 16 平均端到端开销至多 3%通过。
整图 +18% 严格修复 12 题，相对目标框的平均时延差 +4.69%。

两种目标框共享空间变形，实际 RGB 在 30/30 图上有差别。原图臂直接重采样，低清臂从已缩放的原生像素再重采样。其质量差同时包括源采样及重采样次数。目标位置来自事先目检，固定 16 计时计入已给出坐标后的整请求开销。结果限于位置已知、按历史得失选入的面板。

复核 150 条自然 QA 及 80 条固定长度计时。原生答案／生成 token 历史不一致各 0／0 条。QA 空答／截断／观察到其他计算进程各 0／0／0 条。

## 逐题原答

|题目 ID|参考转写|原生|原图目标框|原图位移框|低清目标框|整图 +18%|
|---|---|---|---|---|---|---|
|TextVQA_TRAIN_15068|49.5|70.5|49.5|26|69.5|99.5|
|TextVQA_TRAIN_4679|John Chapman|MEN CHAPMAN|John Chapman|ron chenoweth|John Chisholm|John Chapman|
|TextVQA_TRAIN_33599|GOAST|GOAS|GOAST|Opus Dei|GOAST|goast|
|TextVQA_TRAIN_21187|SATIN|SATKIN|Satin|Satin|Satin|Satin|
|TextVQA_TRAIN_2192|Tokyo Bullet|BMG|TOKYO BULLET|20th century fox|tokyo bullet|beat takeshi|
|TextVQA_TRAIN_3988|Maldon Grammar School|malton chambers|MALDON GRAMMAR SCHOOL|maldon|MALDON CHURCH SCHOOL|MALDON GRAMMAR SCHOOL|
|TextVQA_TRAIN_25357|Joe's|Joel|joe's|joe's|joe's|joe's|
|TextVQA_TRAIN_11054|169 g|16.9g|169g|169g|169g|169g|
|TextVQA_TRAIN_9064|2012|2015|2012|2012|2012|2012|
|TextVQA_TRAIN_20132|27|17|27|11|27|17|
|TextVQA_TRAIN_12895|abc|def|abc|def|abc|abc|
|TextVQA_TRAIN_29064|VI|VII|VI|VI|VI|6|
|TextVQA_TRAIN_16330|ace of hearts|ace of spades|ace of hearts|ace of hearts|ace of hearts|ace of hearts|
|TextVQA_TRAIN_33171|M|W|M|A|M|M|
|TextVQA_TRAIN_8187|LOTTERY FUNDED|united kingdom|LOTTERY FUNDED|LOTTERY FUNDING|LOTTERY FUNDED|Lottery Funds|
|TextVQA_TRAIN_28595|S|a|s|p|s|E|
|TextVQA_TRAIN_15296|EZLN|ezln|ezln|ezln|ezln|ezln|
|TextVQA_TRAIN_23154|15|15|15|10|15|5|
|TextVQA_TRAIN_7129|1|1|1|1|1|1|
|TextVQA_TRAIN_13272|Samsung|Samsung|Samsung|Samsung|Samsung|Samsung|
|TextVQA_TRAIN_10535|Star Wars|Star Wars|Star Wars|futurama|Star Wars|Futurama|
|TextVQA_TRAIN_26065|ANA Happy Holidays|ANA Happy Holidays|ANA Happy Holidays|ANA Happy Holidays|ANA Happy Holidays|ana happy holidays|
|TextVQA_TRAIN_10837|Pharmacy|Pharmacy|Pharmacy|Pharmacy|Pharmacy|Pharmacy|
|TextVQA_TRAIN_11385|RIPPER|ripper|Ripper|Khaos|ripper|Ripper|
|TextVQA_VAL_36664|Martha Foley and David Burnett|martha foley and david burnett|martha foley and david burnett|martha foley and david burnett|martha foley and david burnett|martha foely and david burnett|
|TextVQA_VAL_38505|Jaime Albarran|jaime albarran|jaime albarran|Jaime Albarran|jaime albarran|jaime al barran|
|TextVQA_VAL_35700|S|l|s|s|l|s|
|TextVQA_VAL_36897|11:05 PM|11:09 PM|11:05 PM|11:55|11:05|11:05 PM|
|TextVQA_VAL_35781|160|160|160|160|160|169|
|TextVQA_VAL_34766|ROSEBUD|rosedale|rosebud|rosiebud|rosebud|rosebud|
