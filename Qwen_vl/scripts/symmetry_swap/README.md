# 第一组四版交换诊断

[实验方案](../../../docs/symmetry_swap_protocol_20261215.md) 在模型运行前锁定了样本、推理条件、统计量和下一步判据。观察单位是 32 张父图。相同模板下的合成变换不能当作自然文档上的独立验证。

从仓库根目录运行。下列示例需要本地模型缓存、DejaVu Sans Mono 与一张可用 GPU。复现时先指定新的输出目录，保留历史运行。

```bash
PY=/home/dell/miniconda3/envs/qwen3vl_clean/bin/python
SRC=Qwen_vl/scripts/symmetry_swap
OUT=Qwen_vl/outputs/symmetry_swap/replay
"$PY" "$SRC/panel.py" "$OUT"
"$PY" "$SRC/audit.py" "$OUT"
OMP_NUM_THREADS=4 "$PY" -u "$SRC/infer.py" "$OUT"
"$PY" "$SRC/score.py" "$OUT"
"$PY" "$SRC/review.py" "$OUT"
"$PY" "$SRC/followup.py" "$OUT"
```

- `freeze.json` 绑定运行时快照与 `panel.json`，后者记录文件散列、格子、内容和问题。生成脚本拒绝复用图片目录。推理读取固定面板，已有预测文件时拒绝覆盖。
- `predictions.jsonl` 逐题保存原答、预算、解码位置，以及 VisionZip 选择的 token。评分脚本重新核验交换、逐题索引和预算，调用原字段试验的数字匹配器。对已有完整推理只需执行最后三个 CPU 步骤。
- `followup.py` 是查看原答后追加的分析。它单独保存 `posthoc.json` 和 `discordant.csv`，不参与主判据。
- `pages.csv` 中 bits 按 X、V、R、RV 顺序，每版为字段 A、B 两位。页号从 0 开始。`summary.json` 中三元数组依次为点估计、95% 区间下端和上端。`review.html` 配合本地 images 目录查看原始预测。
