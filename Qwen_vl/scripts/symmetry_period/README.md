# 第三组 · 九位置扫描与选区平移

[事前设计](../../../docs/symmetry_period_protocol_20261216.md)。从仓库根目录运行，依赖本地 Qwen3-VL-8B 模型、前两轮合成面板清单和共享的原生推理代码。每次生成请使用新路径。

```bash
PY=/home/dell/miniconda3/envs/qwen3vl_clean/bin/python
SRC=Qwen_vl/scripts/symmetry_period
OUT=Qwen_vl/outputs/symmetry_period/replay
"$PY" "$SRC/panel_period.py" "$OUT"
OMP_NUM_THREADS=4 "$PY" -u "$SRC/inference.py" "$OUT"
"$PY" "$SRC/analyze_period.py" "$OUT"
"$PY" "$SRC/robustness.py" "$OUT"
"$PY" "$SRC/review.py" "$OUT"
```

- `panel_period.py` 用独立种子和前两轮模板生成位移图，验证逆平移、留白、旧图去重、运行文件及导航副本。每页两题按原始上、下两条记录编号为 0、1。
- `inference.py` 仅在同一题和相同推理条件内按九个位置成批解码，视觉特征按图和尺度单独编码，所有条件均使用原生视觉位置和三路 DeepStack。原位单条核对打印到标准输出，不参与评分。固定与平移只复用主格和锚点的索引，重新在当前图的 key 上分配其余成员。
- `predictions.jsonl` 记录页号、题号、输入尺度、位移、条件、输出 token 与原答。使用选区的记录另存参照位移 origin、移动行数 shift、直接保留格与上下文锚点。`fresh` 每次重新打分，`fixed` 固定原位。`down` 和 `up` 为最近整格搬运，恰好半格分别向小位移和大位移取整。`phase` 为同余位置首次选区的整格搬运。
- `analyze_period.py` 从原答复算，逐项核验选区坐标、锚点顺序、相同选区的输出一致性、实际预算与题目。汇总于 `summary.json`，统计三元组为点估计与百分位 95% 区间两端。`answers.csv` 保留逐题读数。
- `robustness.py` 在观察到长度触顶后追加。先枚举每题各位置触顶回答的所有可能对错，再计算各指标的界限。跨条件采用独立极值，允许相同原答在两组取相反值，因此给出保守外界。另核对重新打分相隔 32 像素的主格、锚点与搬运坐标重合比例。
- `review.py` 以同目录模板生成本地交互查看器，需保留输出路径下的 images 目录。已有完整推理只需运行最后三步 CPU 脚本。
