# 第一层原生更新与密网格补充的配对结果

每题在三种新条件下各生成一次。R-res、A 和 TextVQA 的 +18% 整图缩放使用此前同题回答，按相同官方指标重新核分。ChartQA 抽样集与人写颜色集分别汇总，共有题目只生成一次。

|抽样范围|题数|父图|R-res|A|弱替换|补充|原生增幅对照|+18%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|TextVQA 抽样|256|256|72.93%|67.15%|62.62%|74.41%|73.24%|79.38%|
|ChartQA 抽样|128|128|90.62%|76.56%|79.69%|89.06%|87.50%|—|
|RealWorldQA 抽样|96|96|64.58%|59.38%|66.67%|62.50%|63.54%|—|
|ChartQA 人写颜色|232|194|72.41%|56.90%|59.05%|72.41%|71.55%|—|

|抽样范围|配对比较|差值 pp|95% 区间|提分 / 掉分|
|---|---|---:|---:|---:|
|TextVQA 抽样|supplement - rres20|+1.48|[-1.37, +4.30]|12 / 7|
|TextVQA 抽样|supplement - shallow_dense|+7.27|[+3.52, +11.21]|27 / 9|
|TextVQA 抽样|weak_replace - rres20|-10.31|[-14.80, -5.94]|10 / 38|
|TextVQA 抽样|weak_replace - shallow_dense|-4.53|[-8.48, -0.62]|13 / 25|
|TextVQA 抽样|native_gain - rres20|+0.31|[-1.91, +2.62]|8 / 5|
|TextVQA 抽样|native_gain - shallow_dense|+6.09|[+2.19, +10.23]|29 / 12|
|TextVQA 抽样|supplement - weak_replace|+11.80|[+7.42, +16.09]|39 / 9|
|TextVQA 抽样|supplement - native_gain|+1.17|[-1.64, +3.98]|10 / 8|
|TextVQA 抽样|supplement - uniform118|-4.96|[-8.91, -1.05]|10 / 26|
|TextVQA 抽样|weak_replace - uniform118|-16.76|[-22.03, -11.56]|11 / 57|
|TextVQA 抽样|native_gain - uniform118|-6.13|[-10.31, -1.95]|11 / 30|
|ChartQA 抽样|supplement - rres20|-1.56|[-3.91, +0.00]|0 / 2|
|ChartQA 抽样|supplement - shallow_dense|+12.50|[+6.25, +18.77]|18 / 2|
|ChartQA 抽样|weak_replace - rres20|-10.94|[-17.19, -5.47]|1 / 15|
|ChartQA 抽样|weak_replace - shallow_dense|+3.12|[-3.91, +10.18]|13 / 9|
|ChartQA 抽样|native_gain - rres20|-3.12|[-6.25, -0.78]|0 / 4|
|ChartQA 抽样|native_gain - shallow_dense|+10.94|[+4.69, +17.19]|16 / 2|
|ChartQA 抽样|supplement - weak_replace|+9.38|[+3.91, +15.62]|14 / 2|
|ChartQA 抽样|supplement - native_gain|+1.56|[+0.00, +3.91]|2 / 0|
|RealWorldQA 抽样|supplement - rres20|-2.08|[-6.25, +2.08]|1 / 3|
|RealWorldQA 抽样|supplement - shallow_dense|+3.12|[-2.08, +8.33]|5 / 2|
|RealWorldQA 抽样|weak_replace - rres20|+2.08|[-5.21, +9.38]|7 / 5|
|RealWorldQA 抽样|weak_replace - shallow_dense|+7.29|[+2.08, +13.54]|8 / 1|
|RealWorldQA 抽样|native_gain - rres20|-1.04|[-5.21, +2.08]|1 / 2|
|RealWorldQA 抽样|native_gain - shallow_dense|+4.17|[-2.08, +10.42]|7 / 3|
|RealWorldQA 抽样|supplement - weak_replace|-4.17|[-10.42, +2.08]|3 / 7|
|RealWorldQA 抽样|supplement - native_gain|-1.04|[-4.17, +2.08]|1 / 2|
|ChartQA 人写颜色|supplement - rres20|+0.00|[-2.61, +2.62]|6 / 6|
|ChartQA 人写颜色|supplement - shallow_dense|+15.52|[+10.59, +20.61]|40 / 4|
|ChartQA 人写颜色|weak_replace - rres20|-13.36|[-18.97, -7.82]|7 / 38|
|ChartQA 人写颜色|weak_replace - shallow_dense|+2.16|[-2.64, +7.02]|18 / 13|
|ChartQA 人写颜色|native_gain - rres20|-0.86|[-2.99, +1.28]|2 / 4|
|ChartQA 人写颜色|native_gain - shallow_dense|+14.66|[+9.36, +20.00]|39 / 5|
|ChartQA 人写颜色|supplement - weak_replace|+13.36|[+8.15, +18.70]|37 / 6|
|ChartQA 人写颜色|supplement - native_gain|+0.86|[-1.27, +3.03]|5 / 3|

## 按此前 R-res 与 A 对错筛选的诊断题

原生满分组中，新条件获满分记作完全修复 A 的损失。A 满分组中，新条件转为零分或部分分表示损坏。这些计数只描述已暴露的条件样本，两组分别保留分母。

|组别|题数|新条件|满分|部分分|零分|
|---|---:|---|---:|---:|---:|
|TextVQA 原生满分、A 零分|24|supplement|19|0|5|
|TextVQA 原生满分、A 零分|24|weak_replace|4|1|19|
|TextVQA 原生满分、A 零分|24|native_gain|18|1|5|
|TextVQA A 满分、原生零分|24|supplement|8|0|16|
|TextVQA A 满分、原生零分|24|weak_replace|14|0|10|
|TextVQA A 满分、原生零分|24|native_gain|7|0|17|
|ChartQA 原生满分、A 零分|24|supplement|24|0|0|
|ChartQA 原生满分、A 零分|24|weak_replace|10|0|14|
|ChartQA 原生满分、A 零分|24|native_gain|23|0|1|
|ChartQA A 满分、原生零分|24|supplement|4|0|20|
|ChartQA A 满分、原生零分|24|weak_replace|16|0|8|
|ChartQA A 满分、原生零分|24|native_gain|1|0|23|

## 单独固定生成 16 token 的实测时延

|范围|条件|均值 ms|P95 ms|首 token 均值 ms|视觉编码均值 ms|总时延相对 R-res|总时延相对 A|
|---|---|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|rres20|824.19|839.04|261.77|159.22|+0.00%|-4.04%|
|TextVQA_VAL|shallow_dense|858.89|871.96|296.32|182.69|+4.21%|+0.00%|
|TextVQA_VAL|supplement|865.45|877.85|302.63|188.30|+5.01%|+0.76%|
|TextVQA_VAL|uniform118|859.36|886.03|295.24|183.38|+4.27%|+0.05%|
|ChartQA_TEST|rres20|827.30|841.14|263.06|164.08|+0.00%|-3.16%|
|ChartQA_TEST|shallow_dense|854.25|875.08|291.10|180.51|+3.26%|+0.00%|
|ChartQA_TEST|supplement|861.67|880.57|297.05|187.35|+4.16%|+0.87%|
|ChartQA_TEST|uniform118|841.11|858.89|277.22|170.82|+1.67%|-1.54%|
|RealWorldQA|rres20|906.95|994.22|340.23|198.37|+0.00%|-4.63%|
|RealWorldQA|shallow_dense|950.98|1045.80|385.45|228.86|+4.85%|+0.00%|
|RealWorldQA|supplement|958.65|1059.20|393.01|236.27|+5.70%|+0.81%|
|RealWorldQA|uniform118|954.03|1048.54|385.55|233.12|+5.19%|+0.32%|

TextVQA_VAL 补充条件相对本轮 +18% 整图缩放的端到端均值时延差为 +0.71%。
ChartQA_TEST 补充条件相对本轮 +18% 整图缩放的端到端均值时延差为 +2.45%。
RealWorldQA 补充条件相对本轮 +18% 整图缩放的端到端均值时延差为 +0.48%。

## 补充条件的第一层真实激活

固定 1 token 的独立诊断在每张图内计算原生更新和密网格更新的 RMS、方向余弦。下表列这些逐图值的中位数，额外采集耗时单列于原始请求。

|范围|图数|原生 RMS|密网格 RMS|实际补充 RMS|方向余弦|原生增幅系数|
|---|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|12|0.41861|0.32102|0.08025|0.81579|0.77967|
|ChartQA_TEST|12|0.37940|0.28257|0.07064|0.76721|0.74713|
|RealWorldQA|12|0.35688|0.30812|0.07703|0.89480|0.86467|

所有区间均为按父图配对重采样的描述性 95% 区间。三个公开基准已有项目曝光。
