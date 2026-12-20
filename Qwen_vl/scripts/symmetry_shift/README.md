# 方向一 · 整图微移与已知区域干预

[预先约定的样本和判据](../../../docs/symmetry_shift_protocol_20261216.md)。以下命令从仓库根目录执行，使用本机已缓存的 Qwen3-VL-8B-Instruct、DejaVu Sans Mono 和首轮清单。推理需 GPU，生成、评分、逐题查看均在 CPU 运行。

```bash
PY=/home/dell/miniconda3/envs/qwen3vl_clean/bin/python
SRC=Qwen_vl/scripts/symmetry_shift
OUT=Qwen_vl/outputs/symmetry_shift/replay
"$PY" "$SRC/design.py" "$OUT"
OMP_NUM_THREADS=4 "$PY" -u "$SRC/experiment.py" "$OUT"
"$PY" "$SRC/score.py" "$OUT"
"$PY" "$SRC/review.py" "$OUT"
"$PY" "$SRC/sensitivity.py" "$OUT"
```

输出目录每次新建。生成器读取首轮冻结清单，核验共用代码并排除首轮全部图像哈希。运行时导航按副本绑定。只复算已有结果时使用原目录运行最后三步。

- `panel.json` 记录两条目标记录、问题、原始坐标、每个位移的图像哈希和笔画覆盖格。横纵坐标从零开始，dy 为原图向下平移的像素数。
- `gpu.log` 记录接口检查。`predictions.jsonl` 每条对应独立解码，目标 0 和 1 分别指向 slots 的两行。主格与锚点只在未干预的 visionzip 条目显式区分。三个干预条目记录相同移出格、各自提升格、命中目标笔画的提升数和实际保留索引。
- `answers.csv` 是每题各条件的评分与覆盖率。覆盖率分母是相应文字框内灰度低于 128 的像素数。整图条件没有主格选择，覆盖率留空。
- `summary.json` 中区间三元组依次为点估计和百分位区间两端。H 汇总相邻 16 像素，G 汇总 32 像素。`review.html` 依赖同目录 images 文件夹。
- `sensitivity.json` 是推理期间发现截断和实际补入数量差异后新增的辅助分析。把触顶回答视为未知，逐题枚举所有可能的二元正确性，计算各配对差能达到的上下界和整页重抽后的外侧分位数。另列两目标区实际补入格子数相等的子集。两项均不改变主分析。
