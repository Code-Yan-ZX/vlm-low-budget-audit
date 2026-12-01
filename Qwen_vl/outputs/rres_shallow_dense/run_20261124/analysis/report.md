# 浅层密网格的三域全量结果

A 在全部 8,265 道公开题上重新生成。R-res、两档固定升清及 HAWK 使用冻结的逐题回答，按同一版本的原始指标重新核分。时延来自本次独立固定 16 token 的请求。

|范围|题数|A|R-res|+6%|+12%|HAWK|
|---|---:|---:|---:|---:|---:|---:|
|TextVQA_VAL|5000|67.76%|77.26%|78.52%|78.63%|83.20%|
|test_human|1250|59.84%|74.48%|74.32%|74.80%|63.44%|
|test_human_other|1018|60.51%|74.95%|75.05%|75.44%|66.60%|
|ChartQA_TEST|2500|69.12%|83.16%|83.44%|83.84%|77.16%|
|test_human_color|232|56.90%|72.41%|71.12%|71.98%|49.57%|
|test_augmented|1250|78.40%|91.84%|92.56%|92.88%|90.88%|
|RealWorldQA|765|63.40%|64.84%|65.10%|65.49%|65.23%|

区间按父图配对重采样，保持逐题权重。提分与掉分分别按逐题共识分或正确率计算。

|范围|A 的比较基线|净差 pp|95% 区间|提分 / 掉分|
|---|---|---:|---:|---:|
|TextVQA_VAL|hawk20|-15.44|[-16.70, -14.16]|273 / 1134|
|TextVQA_VAL|rres20|-9.50|[-10.51, -8.49]|176 / 715|
|TextVQA_VAL|uniform106|-10.76|[-11.85, -9.69]|208 / 800|
|TextVQA_VAL|uniform112|-10.87|[-11.94, -9.81]|217 / 817|
|TextVQA_VAL|uniform_matched|-11.33|[-12.47, -10.23]|226 / 851|
|test_human|hawk20|-3.60|[-6.40, -0.72]|133 / 178|
|test_human|rres20|-14.64|[-17.04, -12.24]|32 / 215|
|test_human|uniform106|-14.48|[-16.96, -12.08]|38 / 219|
|test_human|uniform112|-14.96|[-17.60, -12.40]|42 / 229|
|test_human_other|hawk20|-6.09|[-9.07, -3.05]|88 / 150|
|test_human_other|rres20|-14.44|[-17.04, -11.79]|29 / 176|
|test_human_other|uniform106|-14.54|[-17.16, -11.84]|32 / 180|
|test_human_other|uniform112|-14.93|[-17.60, -12.07]|36 / 188|
|ChartQA_TEST|hawk20|-8.04|[-9.87, -6.18]|163 / 364|
|ChartQA_TEST|rres20|-14.04|[-15.70, -12.34]|46 / 397|
|ChartQA_TEST|uniform106|-14.32|[-15.99, -12.63]|51 / 409|
|ChartQA_TEST|uniform112|-14.72|[-16.41, -13.00]|55 / 423|
|test_human_color|hawk20|+7.33|[+0.00, +14.53]|45 / 28|
|test_human_color|rres20|-15.52|[-20.92, -10.43]|3 / 39|
|test_human_color|uniform106|-14.22|[-19.83, -8.73]|6 / 39|
|test_human_color|uniform112|-15.09|[-20.96, -9.40]|6 / 41|
|test_augmented|hawk20|-12.48|[-14.88, -10.19]|30 / 186|
|test_augmented|rres20|-13.44|[-15.65, -11.28]|14 / 182|
|test_augmented|uniform106|-14.16|[-16.47, -12.00]|13 / 190|
|test_augmented|uniform112|-14.48|[-16.79, -12.28]|13 / 194|
|RealWorldQA|hawk20|-1.83|[-4.97, +1.31]|70 / 84|
|RealWorldQA|rres20|-1.44|[-3.54, +0.78]|31 / 42|
|RealWorldQA|uniform106|-1.70|[-4.16, +0.66]|40 / 53|
|RealWorldQA|uniform112|-2.09|[-4.56, +0.39]|38 / 54|

|范围|固定 16 档位|总均值 ms|总 P95 ms|首 token 均值 ms|总时延相对 R-res|首 token 相对 R-res|
|---|---|---:|---:|---:|---:|---:|
|TextVQA_VAL|shallow_dense|859.80|878.58|294.82|+3.55%|+10.99%|
|TextVQA_VAL|rres20|830.34|846.95|265.63|+0.00%|+0.00%|
|TextVQA_VAL|uniform106|843.21|860.59|279.52|+1.55%|+5.23%|
|TextVQA_VAL|uniform112|855.20|884.78|289.13|+2.99%|+8.85%|
|TextVQA_VAL|uniform_matched|864.45|892.02|299.11|+4.11%|+12.60%|
|ChartQA_TEST|shallow_dense|853.17|881.02|290.08|+3.45%|+11.01%|
|ChartQA_TEST|rres20|824.72|839.27|261.31|+0.00%|+0.00%|
|ChartQA_TEST|uniform106|827.52|854.89|264.39|+0.34%|+1.18%|
|ChartQA_TEST|uniform112|837.73|852.50|273.94|+1.58%|+4.83%|
|ChartQA_TEST|uniform_matched|841.38|880.95|276.69|+2.02%|+5.89%|
|RealWorldQA|shallow_dense|944.57|1053.95|377.49|+5.13%|+13.77%|
|RealWorldQA|rres20|898.52|1007.57|331.80|+0.00%|+0.00%|
|RealWorldQA|uniform106|912.52|1058.96|346.05|+1.56%|+4.29%|
|RealWorldQA|uniform112|923.64|1065.92|355.81|+2.80%|+7.24%|
|RealWorldQA|uniform_matched|940.79|1047.36|371.22|+4.70%|+11.88%|

各阶段的均值和 P95 单独报告。三个密网格 GPU 事件嵌套在视觉编码事件内。

|范围|条件|阶段|平均 ms|P95 ms|
|---|---|---|---:|---:|
|TextVQA_VAL|shallow_dense|vision_encoder|180.27|194.45|
|TextVQA_VAL|shallow_dense|shallow_dense_ingress|5.18|6.34|
|TextVQA_VAL|shallow_dense|shallow_dense_block0|19.93|24.22|
|TextVQA_VAL|shallow_dense|shallow_dense_fold|0.87|1.14|
|TextVQA_VAL|shallow_dense|dense_resize_wall|11.05|11.37|
|TextVQA_VAL|rres20|vision_encoder|162.02|170.27|
|TextVQA_VAL|uniform106|vision_encoder|170.42|182.18|
|TextVQA_VAL|uniform112|vision_encoder|177.59|201.37|
|TextVQA_VAL|uniform_matched|vision_encoder|186.68|205.33|
|ChartQA_TEST|shallow_dense|vision_encoder|181.16|199.87|
|ChartQA_TEST|shallow_dense|shallow_dense_ingress|5.05|6.40|
|ChartQA_TEST|shallow_dense|shallow_dense_block0|20.24|24.69|
|ChartQA_TEST|shallow_dense|shallow_dense_fold|0.96|1.26|
|ChartQA_TEST|shallow_dense|dense_resize_wall|11.21|12.15|
|ChartQA_TEST|rres20|vision_encoder|163.57|173.25|
|ChartQA_TEST|uniform106|vision_encoder|165.94|181.22|
|ChartQA_TEST|uniform112|vision_encoder|170.45|184.19|
|ChartQA_TEST|uniform_matched|vision_encoder|172.88|203.81|
|RealWorldQA|shallow_dense|vision_encoder|224.66|282.11|
|RealWorldQA|shallow_dense|shallow_dense_ingress|6.15|7.79|
|RealWorldQA|shallow_dense|shallow_dense_block0|27.73|35.87|
|RealWorldQA|shallow_dense|shallow_dense_fold|1.06|1.54|
|RealWorldQA|shallow_dense|dense_resize_wall|14.28|19.22|
|RealWorldQA|rres20|vision_encoder|195.31|267.73|
|RealWorldQA|uniform106|vision_encoder|206.36|307.54|
|RealWorldQA|uniform112|vision_encoder|212.11|311.86|
|RealWorldQA|uniform_matched|vision_encoder|223.83|297.38|

TextVQA 校准选择面积倍率 1.18。该整图基线相对 A 的正式平均时延差为 +0.54%，校准和正式计时的 ±5% 匹配条件通过。A 相对该基线的全量分差为 -11.33pp。

三个数据集分别报告。公开基准有既往研究曝光，计时覆盖抽取的父图。各区间为描述性 95% 区间，未调整多重比较。逐题分数、原始回答及输出 token 见 scores.jsonl。
