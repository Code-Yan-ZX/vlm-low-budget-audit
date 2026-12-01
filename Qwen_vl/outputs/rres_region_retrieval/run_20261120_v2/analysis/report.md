# R-res 局部证据检索实验

完成 576 次 fit 生成、2880 次独立评估生成、360 次固定 16 token 计时、13 次门禁和 10 次暖机。

TextVQA 使用独立划分的同一公开 TRAIN 数据家族，ChartQA 和 RealWorldQA 为项目此前已评估的官方迁移面板。各数据集保留原生分数。本实验使用固定九框、两图接口和单次小规模拟合。

| 数据集 | 条件 | 原生分数 % | 视觉 tokens 均值 | 裁剪题数 | 固定 16 ms | 首 token ms | 检索及准备 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| ChartQA_TEST | rres | 85.938 | 250.0 | 0/64 | 829.7 | 263.3 | 0.3 |
| ChartQA_TEST | uniform | 85.938 | 250.0 | 0/64 | 832.8 | 267.5 | 0.3 |
| ChartQA_TEST | uniform_plus | 84.375 | 318.0 | 0/64 | 873.1 | 308.2 | 0.3 |
| ChartQA_TEST | random_hr | 79.688 | 250.1 | 64/64 | 839.3 | 272.8 | 0.3 |
| ChartQA_TEST | semantic_hr | 82.812 | 250.1 | 64/64 | 867.1 | 296.9 | 30.8 |
| ChartQA_TEST | semantic_lr | 78.125 | 250.1 | 64/64 | 862.4 | 295.5 | 30.5 |
| ChartQA_TEST | gain_hr | 79.688 | 250.1 | 64/64 | 875.4 | 309.2 | 42.7 |
| ChartQA_TEST | pixel_hr | 82.812 | 250.1 | 64/64 | 877.2 | 309.9 | 43.1 |
| ChartQA_TEST | pixel_lr | 81.250 | 250.1 | 64/64 | 875.3 | 312.2 | 42.7 |
| ChartQA_TEST | pixel_gate | 85.938 | 250.0 | 2/64 | 880.8 | 309.8 | 43.4 |
| RealWorldQA | rres | 67.188 | 340.6 | 0/64 | 929.8 | 358.1 | 0.3 |
| RealWorldQA | uniform | 67.188 | 340.6 | 0/64 | 929.2 | 359.8 | 0.3 |
| RealWorldQA | uniform_plus | 79.688 | 433.4 | 0/64 | 1044.1 | 470.1 | 0.3 |
| RealWorldQA | random_hr | 76.562 | 340.1 | 64/64 | 941.4 | 372.6 | 0.3 |
| RealWorldQA | semantic_hr | 67.188 | 340.1 | 64/64 | 966.2 | 395.1 | 45.6 |
| RealWorldQA | semantic_lr | 65.625 | 340.1 | 64/64 | 961.8 | 391.9 | 45.5 |
| RealWorldQA | gain_hr | 67.188 | 340.1 | 64/64 | 981.3 | 411.5 | 58.1 |
| RealWorldQA | pixel_hr | 70.312 | 340.1 | 64/64 | 978.1 | 409.8 | 60.7 |
| RealWorldQA | pixel_lr | 70.312 | 340.1 | 64/64 | 980.9 | 411.4 | 58.2 |
| RealWorldQA | pixel_gate | 67.188 | 340.6 | 3/64 | 986.7 | 417.6 | 58.1 |
| TextVQA_TRAIN | rres | 81.687 | 243.4 | 0/160 | 829.5 | 261.7 | 0.3 |
| TextVQA_TRAIN | uniform | 81.687 | 243.4 | 0/160 | 829.5 | 264.5 | 0.3 |
| TextVQA_TRAIN | uniform_plus | 82.438 | 307.7 | 0/160 | 875.9 | 306.5 | 0.3 |
| TextVQA_TRAIN | random_hr | 83.375 | 243.5 | 160/160 | 844.6 | 278.5 | 0.3 |
| TextVQA_TRAIN | semantic_hr | 79.562 | 243.5 | 160/160 | 868.8 | 300.8 | 37.0 |
| TextVQA_TRAIN | semantic_lr | 80.750 | 243.5 | 160/160 | 861.6 | 295.9 | 36.5 |
| TextVQA_TRAIN | gain_hr | 79.125 | 243.5 | 160/160 | 873.7 | 308.0 | 49.5 |
| TextVQA_TRAIN | pixel_hr | 79.812 | 243.5 | 160/160 | 876.0 | 311.8 | 49.8 |
| TextVQA_TRAIN | pixel_lr | 77.812 | 243.5 | 160/160 | 883.1 | 313.0 | 49.7 |
| TextVQA_TRAIN | pixel_gate | 81.938 | 243.3 | 17/160 | 879.1 | 312.8 | 50.7 |

## 配对差异

| 数据集 | 条件差 | 分数 pp | 父图 95% 区间 | 得益 | 损害 | 固定 16 时间比 |
|---|---|---:|---:|---:|---:|---:|
| ChartQA_TEST | semantic_hr - semantic_lr | +4.688 | [+0.000, +10.938] | 3 | 0 | 1.006 |
| ChartQA_TEST | pixel_hr - pixel_lr | +1.562 | [+0.000, +4.688] | 1 | 0 | 1.002 |
| ChartQA_TEST | semantic_hr - random_hr | +3.125 | [+0.000, +7.812] | 2 | 0 | 1.033 |
| ChartQA_TEST | gain_hr - semantic_hr | -3.125 | [-7.812, +0.000] | 0 | 2 | 1.010 |
| ChartQA_TEST | pixel_hr - semantic_hr | +0.000 | [-7.812, +7.812] | 3 | 3 | 1.012 |
| ChartQA_TEST | pixel_hr - gain_hr | +3.125 | [-3.125, +10.938] | 4 | 2 | 1.002 |
| ChartQA_TEST | pixel_gate - pixel_hr | +3.125 | [-3.125, +10.938] | 4 | 2 | 1.004 |
| ChartQA_TEST | pixel_hr - rres | -3.125 | [-10.938, +4.688] | 2 | 4 | 1.057 |
| ChartQA_TEST | pixel_gate - rres | +0.000 | [+0.000, +0.000] | 0 | 0 | 1.062 |
| ChartQA_TEST | pixel_gate - uniform | +0.000 | [+0.000, +0.000] | 0 | 0 | 1.058 |
| ChartQA_TEST | pixel_gate - uniform_plus | +1.562 | [-3.125, +7.812] | 2 | 1 | 1.009 |
| RealWorldQA | semantic_hr - semantic_lr | +1.562 | [-3.125, +7.812] | 2 | 1 | 1.004 |
| RealWorldQA | pixel_hr - pixel_lr | +0.000 | [+0.000, +0.000] | 0 | 0 | 0.997 |
| RealWorldQA | semantic_hr - random_hr | -9.375 | [-18.750, +0.000] | 2 | 8 | 1.026 |
| RealWorldQA | gain_hr - semantic_hr | +0.000 | [-7.812, +7.812] | 4 | 4 | 1.016 |
| RealWorldQA | pixel_hr - semantic_hr | +3.125 | [-7.812, +14.062] | 8 | 6 | 1.012 |
| RealWorldQA | pixel_hr - gain_hr | +3.125 | [-4.727, +12.500] | 5 | 3 | 0.997 |
| RealWorldQA | pixel_gate - pixel_hr | -3.125 | [-14.062, +7.812] | 6 | 8 | 1.009 |
| RealWorldQA | pixel_hr - rres | +3.125 | [-9.375, +15.625] | 9 | 7 | 1.052 |
| RealWorldQA | pixel_gate - rres | +0.000 | [-4.688, +4.688] | 1 | 1 | 1.061 |
| RealWorldQA | pixel_gate - uniform | +0.000 | [-4.688, +4.688] | 1 | 1 | 1.062 |
| RealWorldQA | pixel_gate - uniform_plus | -12.500 | [-23.438, -1.562] | 3 | 11 | 0.945 |
| TextVQA_TRAIN | semantic_hr - semantic_lr | -1.188 | [-3.000, +0.000] | 0 | 2 | 1.008 |
| TextVQA_TRAIN | pixel_hr - pixel_lr | +2.000 | [+0.000, +4.438] | 4 | 1 | 0.992 |
| TextVQA_TRAIN | semantic_hr - random_hr | -3.813 | [-8.250, +0.500] | 4 | 12 | 1.029 |
| TextVQA_TRAIN | gain_hr - semantic_hr | -0.437 | [-3.750, +2.750] | 4 | 4 | 1.006 |
| TextVQA_TRAIN | pixel_hr - semantic_hr | +0.250 | [-3.938, +4.625] | 8 | 7 | 1.008 |
| TextVQA_TRAIN | pixel_hr - gain_hr | +0.688 | [-3.000, +4.688] | 7 | 6 | 1.003 |
| TextVQA_TRAIN | pixel_gate - pixel_hr | +2.125 | [-2.750, +6.750] | 13 | 9 | 1.003 |
| TextVQA_TRAIN | pixel_hr - rres | -1.875 | [-6.687, +3.000] | 10 | 13 | 1.056 |
| TextVQA_TRAIN | pixel_gate - rres | +0.250 | [+0.000, +0.750] | 1 | 0 | 1.060 |
| TextVQA_TRAIN | pixel_gate - uniform | +0.250 | [+0.000, +0.750] | 1 | 0 | 1.060 |
| TextVQA_TRAIN | pixel_gate - uniform_plus | -0.500 | [-5.750, +4.812] | 10 | 13 | 1.004 |

配对区间为描述性父图 bootstrap，未作多重比较校正。计时每域四父图、单请求三重复，按父图中位数汇总，包含检索、源图处理、视觉编码和生成。近似等 token 的两张图与单张图存在视觉接口差异，实测时间另列。原图与缩略图裁剪在同一候选、相同 token 和同一双图接口下比较。
