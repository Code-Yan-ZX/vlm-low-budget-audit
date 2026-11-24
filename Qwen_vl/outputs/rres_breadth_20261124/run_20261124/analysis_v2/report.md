# R-res 广度优先诊断

面板按父图哈希选取，各域分别计算。所有结果为探索性。定时是八个固定父图各两次。

## 质量与时延

| 条件 | QA 数 | Text % | Chart 颜色 % | Chart 其余 % | Real % | 字段三联 | 16 token 中位 ms | 首 token ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| connector_dense_long | 112 | 85.21 | 79.17 | 83.33 | 87.50 | 1/4 | 1542.3 | 956.2 |
| connector_dense_mean | 112 | 61.46 | 66.67 | 75.00 | 81.25 | 1/4 | 1260.3 | 692.7 |
| connector_dense_premerger | 112 | 68.75 | 54.17 | 66.67 | 81.25 | 1/4 | 1264.5 | 690.1 |
| connector_native_detail | 112 | 73.33 | 79.17 | 83.33 | 87.50 | 1/4 | 825.0 | 257.4 |
| connector_native_smooth | 112 | 71.04 | 79.17 | 83.33 | 87.50 | 1/4 | 823.6 | 260.3 |
| connector_sparse_long | 112 | 77.08 | 83.33 | 91.67 | 87.50 | 1/4 | 1201.5 | 605.4 |
| decoder_block_early | 112 | 68.75 | 75.00 | 91.67 | 87.50 | 1/4 | 829.3 | 259.9 |
| decoder_block_late | 112 | 10.21 | 20.83 | 25.00 | 87.50 | 0/4 | 825.6 | 257.9 |
| decoder_block_middle | 112 | 62.29 | 50.00 | 58.33 | 37.50 | 1/4 | 825.8 | 258.2 |
| decoder_head_ablate_random | 112 | 68.96 | 70.83 | 83.33 | 87.50 | 1/4 | 845.9 | 260.7 |
| decoder_head_ablate_target | 112 | 69.79 | 70.83 | 83.33 | 81.25 | 1/4 | 852.4 | 261.8 |
| decoder_visual_gain_random | 112 | 71.04 | 83.33 | 83.33 | 87.50 | 1/4 | 888.9 | 262.5 |
| decoder_visual_gain_target | 112 | 72.92 | 79.17 | 83.33 | 87.50 | 1/4 | 887.4 | 263.6 |
| hawk20 | 112 | 82.29 | 62.50 | 66.67 | 81.25 | 3/4 | 1849.4 | 1284.4 |
| rres20 | 112 | 72.50 | 83.33 | 83.33 | 87.50 | 1/4 | 824.3 | 260.3 |
| uniform118 | 112 | 71.88 | 79.17 | 83.33 | 81.25 | 2/4 | 869.0 | 304.5 |

## 预定配对比较

表内为百分点差及 95% 探索性重采样区间。逐题分数和完整对照见 JSON。

| 实验 | 对照 | Text | Chart 颜色 |
| --- | --- | ---: | ---: |
| connector_dense_long | rres20 | +12.71 [+3.54, +23.12] | -4.17 [-16.67, +8.33] |
| connector_dense_long | connector_sparse_long | +8.12 [-0.62, +18.33] | -4.17 [-16.67, +8.33] |
| connector_dense_mean | rres20 | -11.04 [-24.17, +1.46] | -16.67 [-37.50, +0.00] |
| connector_dense_premerger | rres20 | -3.75 [-14.58, +6.67] | -29.17 [-45.83, -12.50] |
| connector_dense_premerger | connector_dense_mean | +7.29 [-5.21, +20.42] | -12.50 [-29.17, +4.17] |
| connector_native_detail | rres20 | +0.83 [+0.00, +2.50] | -4.17 [-16.67, +8.33] |
| connector_native_detail | connector_native_smooth | +2.29 [-4.17, +8.96] | +0.00 [-12.50, +12.50] |
| connector_native_smooth | rres20 | -1.46 [-7.92, +4.79] | -4.17 [-12.50, +0.00] |
| connector_sparse_long | rres20 | +4.58 [-2.29, +12.50] | +0.00 [+0.00, +0.00] |
| decoder_block_early | rres20 | -3.75 [-9.38, +0.00] | -8.33 [-20.83, +0.00] |
| decoder_block_late | rres20 | -62.29 [-75.62, -48.96] | -62.50 [-79.17, -41.67] |
| decoder_block_middle | rres20 | -10.21 [-21.67, +0.63] | -33.33 [-54.17, -12.50] |
| decoder_head_ablate_random | rres20 | -3.54 [-9.79, +1.25] | -12.50 [-29.17, +4.17] |
| decoder_head_ablate_target | rres20 | -2.71 [-9.58, +4.17] | -12.50 [-29.17, +4.17] |
| decoder_head_ablate_target | decoder_head_ablate_random | +0.83 [-5.83, +8.33] | +0.00 [-16.67, +16.67] |
| decoder_visual_gain_random | rres20 | -1.46 [-4.37, +0.00] | +0.00 [+0.00, +0.00] |
| decoder_visual_gain_target | rres20 | +0.42 [-4.37, +5.62] | -4.17 [-12.50, +0.00] |
| decoder_visual_gain_target | decoder_visual_gain_random | +1.88 [+0.00, +5.62] | -4.17 [-12.50, +0.00] |
| hawk20 | rres20 | +9.79 [+0.42, +20.42] | -20.83 [-41.67, +0.00] |
| uniform118 | rres20 | -0.62 [-10.21, +8.96] | -4.17 [-16.67, +8.33] |
