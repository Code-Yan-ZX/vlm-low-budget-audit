# Qwen3-VL-8B 三域全量锚点补测 — 预注册(2026-12-09)

## 目的与主张边界

把 `results/canonical_tables/three_domain_full_reference.csv` 中的整图策略锚点
(原生 R-res、题面触发 +18%、统一 +18%)搬到**第二个底座 Qwen3-VL-8B-Instruct**,
检验"题面触发整图升清是强对照、原生缩图是强基线"是否只是 Qwen2.5-VL-7B 的底座
特性。本实验不主张任何新方法;结论仅适用于单卡 A40、BF16/SDPA、batch 1、
自然生成计质量、定长 16 token 计成本的工作点。

## 冻结输入

- 题目与图像:`Qwen_vl/outputs/rres_shallow_dense/run_20261124/data/manifest.json`
  (legacy 工作区只读引用),8,265 题 = TextVQA VAL 5,000 + ChartQA TEST 2,500 +
  RealWorldQA 765;`targets_private.json` 与 `image_sha256` 提供官方计分与身份。
- 底座:`/data/models/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/
  0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`;transformers 4.57.6,
  解释器 `/home/dell/miniconda3/envs/qwen3vl_clean/bin/python`;与历史 EADP 线
  (`docs/scoring_search_m2_system.md`、`scripts/paired_pruning`)同一加载与 E0
  注入路径(`model/native_qwen3.py`)。
- 触发规则:`Qwen_vl/baselines/question_triggered_rres.py`(与 Qwen2.5 运行逐字一致,
  仅题面文本,无图像访问、无答案访问)。
- 计分:`scripts/hawk_full/analyze_full.py` 的 pinned 官方函数(TextVQA 十票共识、
  ChartQA relaxed accuracy、RealWorldQA 本地 exact-matching)。

## 四臂

| 臂 | 请求网格 | 视觉编码 |
| --- | --- | --- |
| `rres20` | native N 由处理器默认预算(shortest 65536 px / longest 16777216 px,factor 32)决定;请求 min=max=ceil(0.2N)×1024 px | 一次低清编码 |
| `uniform118` | 所有题请求 min=max=ceil(1.18×k_rres)×1024 px | 一次升清编码 |
| `question_uniform118` | 仅当题面触发时走 uniform118 网格,否则 rres20 网格 | 每题一次 |
| `eadp20` | 按 native 全分辨率(min=max=16777216 px 预算内)编码,再用仓库官方 EADP facility 选择器(α=0.5,β=2.0)保留 ceil(0.2N) | 一次高清编码 + 选择 |

**剪枝臂替换说明(登记)**:Qwen2.5 锚点表用 HAWK20;本仓库中 Qwen3-VL 已对齐的
encode-then-prune 基线是官方 EADP facility 选择器(E0 统一注入,DeepStack/mRoPE 完整),
不存在已验证的 Qwen3 HAWK 移植。以 `eadp20` 替代 `hawk20` 承担"先高清编码、后剪枝
供语言模型"的成本审计角色;两臂不可跨表直接比较绝对值,比较只在本表内部进行。

## 协议

- **几何**:Qwen3 原生 factor=32、1 token=32×32=1024 px。规划网格写入 panel,
  实际网格以 `image_grid_thw` 为准;规划与实际不一致逐题记录并计入门禁。
- **身份门禁(GPU 前)**:每题臂输入只来自 manifest 的 image_path + prompt;
  门禁题集覆盖三域 × 触发/未触发 × EADP;重放一致性:同臂重放逐 token 一致,
  `question_uniform118` 路由与所选控制臂逐字段一致,实际 K 与预算一致。
- **质量**:自然生成(max_new_tokens 2048,EOS 自然终止),pinned 官方计分,
  全部题保留在分母(截断/空答单列)。
- **计时**:每域事前选 8 父图(稳定哈希,冻结名册),每臂每图 3 次重复
  cap1 与 cap16(强制 16 token),先取题内三次中位,再取父图中位与均值;
  端到端含开图、resize、processor、视觉编码、prefill、生成、解码;
  TTFT=首 token 前全部耗时。资源竞争采样,受污染组不赋予成本资格但保留质量。
- **区间**:配对差按父图 percentile bootstrap(10,000 次,seed 20261209),
  与 Qwen2.5 锚点同法;不做多重比较校正;不称确认性推断。
- **输出**:`Qwen_vl/outputs/qwen3_three_domain_anchor/run_20261209/`(JSONL 账本,
  断点续跑,不改动任何既有 outputs/ 文件);汇总写入
  `results/canonical_tables/qwen3_three_domain_anchor.{json,csv}`(记录含 N、点估计、
  95% CI、出处)。
- **停止条件**:任何身份门禁失败即停并如实记录;运行中不改协议,如需改动写修正案。
