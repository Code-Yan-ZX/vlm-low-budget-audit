# R-res 同像素单头替换

**停止在诊断阶段。** 验证集含 640 个预先抽取的 TextVQA TRAIN 独立父图。其中 176 题的两条贪心生成有 token 分歧。其余 464 题按预定无干预规则保留原生答案，计入全部验证分母。

选头使用了与验证集父图隔离的 TextVQA VAL 发现集。验证时每次只替换一个头，两组分别在同一父图上平均三个单头结果。层号和头号从 0 开始。

发现集扫描了 24 图上的 18,816 个单头干预。672 个同批未改动对照中，相对原生改变最高 logit 的 token 者有 12 个，两分支 logit 差的最大漂移为 0.2500。

发现比较和验证实际生成 2,624 次，另有 8 次接口门禁生成。QA 保留截断 0 条、空答 0 条，采样观察到竞争的实际生成有 0 次。

|配对|选中（层，头）|随机（层，头）|
|---|---:|---:|
|1|23, 11|23, 13|
|2|26, 25|26, 6|
|3|26, 26|26, 22|

|验证集分层|父图|端点|选中|随机|选中−随机及配对 95% CI|
|---|---:|---|---:|---:|---:|
|原生零分且放大满分|24|补到满分|16.67%|9.72%|+6.94pp [-2.78, +18.06]|
|原生零分|106|补到满分|3.77%|2.20%|+1.57pp [-0.63, +4.40]|
|原生满分|464|掉出满分|0.00%|0.07%|-0.07pp [-0.22, +0.00]|
|原生满分且放大零分|15|掉出满分|0.00%|2.22%|-2.22pp [-6.67, +0.00]|
|两路均满分|444|掉出满分|0.00%|0.00%|+0.00pp [+0.00, +0.00]|

- 通过：至少 12 道严格可修复题
- 通过：至少 100 道原生满分题
- 通过：修复率至少高于随机头 5pp
- 未通过：修复率差值区间下界高于零
- 通过：额外掉出满分的比例至多 2pp

|验证集条件|共识分|较原生提分／掉分|零→满／满→零|严格净得失|
|---|---:|---:|---:|---:|
|原生 R-res|79.91%|0／0|0／0|+0|
|同像素放大|81.22%|37／30|24／15|+9|
|选中 1|80.89%|9／4|7／0|+7|
|选中 2|80.28%|4／1|2／0|+2|
|选中 3|80.41%|5／1|3／0|+3|
|随机 1|80.91%|8／1|5／0|+5|
|随机 2|79.97%|1／1|1／0|+1|
|随机 3|80.05%|2／2|1／0|+1|

选中头和随机头的平均共识分分别为 80.53% 和 80.31%。配对差为 +0.22pp [-0.18, +0.71]，选中头相对原生为 +0.62pp [+0.11, +1.20]。

共识分来自每题十票的 TextVQA 原生评分。逐题表保留原始回答，便于区分读字变化、别名和格式差异。教师与原生的 token 分歧位置仅用于离线干预。本轮实测调用开销见 JSON，对应有教师的离线诊断流程。

## 严格可修复题

|题目 ID|原生|放大|选中头 1／2／3|随机头 1／2／3|
|---|---|---|---|---|
|TextVQA_TRAIN_29891|l|B|B／l／l|l／l／l|
|TextVQA_TRAIN_29252|23|00|23／23／23|23／23／23|
|TextVQA_TRAIN_22731|bigbugs.com|us|us／us／us|bigbugs.com／bigbugs.com／bigbugs.com|
|TextVQA_TRAIN_19641|FAIR LA DIFF|FAIS LA DIFF|FAIR LA DIFF／FAIR LA DIFF／FAIR LA DIFF|FAIS LA DIFF／FAIR LA DIFF／FAIR LA DIFF|
|TextVQA_TRAIN_17991|smart waters|smart water|smart waters／smart waters／smart waters|smart waters／smart waters／smart waters|
|TextVQA_TRAIN_4364|REDIWELD|redweld|Redweld／Redweld／REDIWELD|Redweld／Redweld／Redweld|
|TextVQA_TRAIN_22219|B.A.T.S|RPM|B.A.T.S／B.A.T.S／B.A.T.S|B.A.T.S／B.A.T.S／B.A.T.S|
|TextVQA_TRAIN_24950|Love|Less|Love／Love／Love|Love／Love／Love|
|TextVQA_TRAIN_33381|Pigtail|purple heart|Purple Heart／Pigtail／Purple Heart|Purple Heart／Pigtail／Rigby's Heart|
|TextVQA_TRAIN_4194|Jenny and Jenny Jeffamy|jemmy and jenny jeffamy|Jenny and Jenny Jeffamy／Jenny and Jenny Jeffamy／Jenny and Jenny Jeffamy|Jenny and Jenny Jeffamy／Jenny and Jenny Jeffamy／Jenny and Jenny Jeffamy|
|TextVQA_TRAIN_22737|maxo|micr|mack／maxo／mack|maxo／maxo／maxo|
|TextVQA_TRAIN_19357|146|140|146／146／146|146／146／146|
|TextVQA_TRAIN_24709|railroad|railroad crossing|railroad／railroad／railroad|railroad／railroad／railroad|
|TextVQA_TRAIN_33417|fail of the 100 years|fail|fail of the 100 years／fail of the 100 years／fail of the 100 years|fail of the 100 years／fail of the 100 years／fail of the 100 years|
|TextVQA_TRAIN_4033|1993|1994|1993／1993／1993|1993／1993／1993|
|TextVQA_TRAIN_23070|6 years|60 years|6 years／6 years／6 years|6 years／6 years／6 years|
|TextVQA_TRAIN_20288|75 and 26|75 and 28|75 and 28／75 and 26／75 and 26|75 and 28／75 and 26／75 and 26|
|TextVQA_TRAIN_20026|unknown|0-1|unknown／unknown／unknown|unknown／unknown／unknown|
|TextVQA_TRAIN_32887|NRL|NRI|NRL／NRL／NRL|NRL／NRL／NRL|
|TextVQA_TRAIN_3014|calculus|calcutta|calculus／calculus／calculus|calculus／calculus／calculus|
|TextVQA_TRAIN_7250|WILKIN WARMER|Wilky Warmer|WILKIN WARMER／WILKIN WARMER／WILKIN WARMER|WILKIN WARMER／WILKIN WARMER／WILKIN WARMER|
|TextVQA_TRAIN_9145|1|6|1／1／1|1／1／1|
|TextVQA_TRAIN_30328|Limited Edition|LIMITED|Limited／Limited Edition／LIMITED|Limited Edition／Limited Edition／Limited Edition|
|TextVQA_TRAIN_14075|meren orkester|meren orkesteri|meren orkesteri／meren orkester／meren orkester|meren orkesteri／meren orkester／meren orkester|
