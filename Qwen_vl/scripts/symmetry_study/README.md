# 整格移动、区别信息与问题切换

从仓库根目录运行。使用既有 qwen3vl_clean 环境、离线 Qwen3-VL-8B-Instruct、原三组合成图清单和第三组冻结依赖。每个实验独立命名，已有路径会拒绝覆盖。脚本串行推理与计分，另行启动只读 Python 观察器。当前 launch.sh 启用一次 Claude CLI 聚合复核，复核内容仅含数值及条件名。若没有外部聚合复核授权，用下方分步命令。

| 程序 | 设计 | 本机实验名 | 预期记录 |
|---|---|---|---:|
| factor | [第四组](../../../docs/symmetry_factor_protocol_20261217.md) | factor_v1 | 2112 |
| pair | [第五组](../../../docs/symmetry_pair_protocol_20261217.md) | pair_v1 | 1536 |
| query | [第六组](../../../docs/symmetry_query_protocol_20261217.md) | query_v1 | 1152 |
| lock | [第七组](../../../docs/symmetry_lock_protocol_20261217.md) | lock_v1 | 1024 |

例如只复核已完成的第四组，运行下列命令。已有原始预测无需重新推理。

```bash
SRC=Qwen_vl/scripts/symmetry_study
OUT=Qwen_vl/outputs/symmetry_study
python3 Qwen_vl/scripts/research_relay/relay.py "$OUT/factor_v1" --expected 2112
```

需要在新路径从头复现时，将程序名称与条数替换为同一行的值。将下列最后一条监控命令在推理开始后单独启动也可以。实际工作中的监控输出位于 Qwen_vl/outputs/research_relay/symmetry_study/对应实验名。先读 status.json 和 HANDOFF.md，再查 summary.json。原始账本为 predictions.jsonl，逐题复算为 answers.csv。各运行的 freeze.json 绑定运行时导航副本、脚本和面板，各图哈希保存在面板中。导航更新不改变旧快照。

```bash
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
SRC=Qwen_vl/scripts/symmetry_study
RUN=Qwen_vl/outputs/symmetry_study/factor_replay
"$PY" "$SRC/factor.py" freeze "$RUN" &&
  timeout 2400 "$PY" -u "$SRC/factor.py" infer "$RUN" > "$RUN/gpu.log" 2>&1 &&
  "$PY" "$SRC/factor.py" score "$RUN" &&
  "$PY" "$SRC/audit_factor.py" "$RUN"
python3 Qwen_vl/scripts/research_relay/relay.py "$RUN" --expected 2112
```

独立研究面板在冻结时检查已有图像的 SHA-256。精确复现旧面板时，要将同种子对应旧运行留在原仓库，从独立复现目录执行，保留前三轮旧输入和依赖。也可直接在新运行目录复制已冻结的 panel.json、images、snapshot、freeze.json，跳过 freeze 步骤。启动前检查活源码与对应 snapshot 内的 Python 文件一致。重放时禁止在旧目录上运行推理或覆盖旧计分。

- factor 用 F/T 分别表示重新选择与搬运，先主格后锚点。零位重复条件用于核对同一批输入。audit_factor 是事后检查，单独生成 posthoc.json。
- pair 的 page 由父图号乘 6 加版本号得到，parent 才是重抽单位。panel.json 的 variants 指向真实六版，values 与版本标签共同定义答案，numbers 保留初始生成器数据。
- query 只有选择器接收改写和无关问题。原始视觉分数、各层问题分数、实际补格与移除位置存入账本，CPU 对照从分数重排。
- lock 的 base 记录所有原簇和两套匹配。其余条件共用当前移后视觉表示和主格，free、lock、sham 另共用锚点。激活身份在 GPU 上逐次断言。

## 追加的迁移与比值验证

| 程序 | 设计 | 实验名 | 预期记录 |
|---|---|---|---:|
| transfer | [第八组](../../../docs/symmetry_transfer_protocol_20261217.md) | transfer_v1 | 2080 |
| ratio | [第九组](../../../docs/symmetry_ratio_protocol_20261217.md) | ratio_v1 | 832 |

transfer 读取已核对的 query_v1，按事前条件决定是否加做四个单位置对照。本机已达到触发条件。必须提供 binding_oracle/data/combined_manifest.json 及原始输入文件。只读源图与原题，另存新画布。未触发升清的题复用 512 档视觉输入，解码再跑并核对身份。原生计数按实际 256 或 289 格分列。

audit_query.py 只做第六组事后 CPU 预筛，运行时传入 query_v1 目录。第九组独立采样，不沿用其预测。随机补格与第六组共用按页编号生成的随机序列，候选池、输入页和目标均重新确定。两组均保存视觉注意力分数与五个打分问题，不需要从模型日志解析答案。

完整执行顺序为 factor、pair、query、lock、transfer、ratio。每次通过 bash Qwen_vl/scripts/symmetry_study/launch.sh 加上程序名、独立实验名、预期条数即可启动。某些运行的 snapshot 未包括这一通用 shell 包装器，科学配置以绑定的 Python 入口和协议为准。所有按问题补格的实验都把打分与生成分开，计时是实验墙钟，不是在线方法时延。

只读复核全部本机原始证据可运行 `python3 Qwen_vl/scripts/symmetry_study/verify_stage.py`，也可追加实验程序名子集。复核器从 panel.json 与原答重新联结，沿用项目数字归一化，核对冻结副本、实际问题、题数、图像、截断与主对比。它不代替重新运行 GPU。

## 后续的两个机制检查

| 程序 | 设计 | 实验名 | 预期记录 |
|---|---|---|---:|
| scan | [第十组](../../../docs/symmetry_scan_protocol_20261217.md) | scan_v1 | 1612 |
| payload | [第十一组](../../../docs/symmetry_payload_protocol_20261217.md) | payload_v1 | 1408 |

scan 只在 ratio 的预设信号成立时运行，依赖 query、transfer 和 ratio 的本地证据。前 22 页和后 40 页分列。后 40 页的起点画布与 transfer 有意重复，逐题复核选区并记录解码重放。payload 的 page 为父页号乘 2 加版本号，原图为 0，单独编辑当前目标的版本为 1。分析须联结 target，对不同问题的版本 1 使用各自的图。swap 与 sham 受干预时原接收值和供体值的命中分开记录。

全阶段只读核验需依次运行 verify_stage.py 和 verify_followup.py。前者覆盖第四至九组，后者覆盖第十、十一组。均不加载模型。复算新实验时推荐保留原命名与上游目录结构，另建干净的复现目录。各组起止状态与原始回答按独立运行目录核对，不以目录时间推断完成。

第十一组另可用 `python3 Qwen_vl/scripts/symmetry_study/audit_overlap.py` 复算事后交叉表。用以下命令从已核验账本重建[本地浏览页](../../outputs/symmetry_study/payload_v1/review.html)，不加载模型权重。请将 HTML 和原图相对路径一起保留。

```bash
"$HOME/miniconda3/envs/qwen3vl_clean/bin/python" Qwen_vl/scripts/symmetry_study/review_payload.py Qwen_vl/outputs/symmetry_study/payload_v1
```

## 第十二组 · 同距离选格与互换

[事前方案](../../../docs/symmetry_matched_protocol_20261217.md) · [结果与解释](../../../docs/symmetry_matched_results_20261217.md)。单卡冻结推理已完成，2,176 条。本组未启用外部复核。从仓库根目录在子 shell 内只读核对，无需模型生成。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/matched_v1
  "$PY" "$SRC/matched.py" check "$RUN"
  "$PY" "$SRC/audit_matched.py" "$RUN"
  "$PY" "$SRC/audit_flanks.py"
  "$PY" "$SRC/audit_scan_offset.py" --processor
)
```

前两项核对冻结、逐题评分和距离。第三项用第十一、十二组核对左右邻格及候选供给，最后一项用第九、十组核对扫描页偏移和处理器，可省略 `--processor` 跳过 RGB 重建。后两项为探索性复算。第十二组的 `parent`、`target` 均从零计数，`page` 为父页号乘二加版本号，编辑图需同时按目标索引。主比较仅含 `width` 为 10、20 的题，100 和空值分别表示仅配到距离和普通随机回退。

从头复现实验时使用独立新目录，在当次 GPU 范围内依次执行 `matched.py freeze 新目录`、`matched.py infer 新目录`、`score_matched.py 新目录`。已有目录的原答及评分保留只读。评分程序副本随汇总绑定，导航文件以冻结时的快照为准。

## 第十三组 · 字段定位与数值传递

[主要结果](../../../docs/symmetry_channels_results_20261217.md) · [逐题查看](../../outputs/symmetry_study/channels_v1/review.html) · [预先方案](../../../docs/symmetry_channels_protocol_20261217.md) · [事后四组合分析](../../../docs/symmetry_channels_followup_20261217.md)。`channels.py` 单独冻结新图和运行依赖。旧账本保持原样。原生条件的 `dy=0,1,2` 为 X、S、Y。定位的 0、1 是 D0、D1，数值的 0、1 是 X、Y，均无平移。`swap`、`thin_swap` 和 `roll` 的 `hit` 仍按接收页算，`reverse` 才表示跟随供体。严格改答还要求相应的两次原答都正确。

已完成时只读检查原答、变动像素、完整选格、干预评分和四组合。最后一项同时读取第十一和十二组的账本。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/channels_v1
  "$PY" "$SRC/channels.py" check "$RUN"
  "$PY" "$SRC/audit_channels.py" "$RUN"
  "$PY" "$SRC/audit_context.py" "$RUN"
)
```

如需重建本地逐例查看器，用上述环境运行 `"$PY" "$SRC/review_channels.py" "$RUN"`。文件和 images 目录放在一起。复现实验时先为复现建独立的输出位置，避免把原始面板放在新图去重扫描的同一目录树。依次运行 `channels.py freeze 新路径`、`channels.py infer 新路径`、`score_channels.py 新路径`。只有 infer 需要当次授权的 GPU。核验器的预期条数为 3200。不要向已冻结的原目录重新写入计分表。

## 第十四组 · 四档直接笔画保留

[实验方案](../../../docs/symmetry_strokes_protocol_20261217.md) · [主要结果](../../../docs/symmetry_strokes_results_20261217.md) · [查看全部题对](../../outputs/symmetry_study/strokes_v1/review.html)。页 0、1 是第十三组已接触的 SUGAR、MANGO。页 2 至 33 才是本轮新页。dy 为 0、1 表示 X、单字段 Y，仅 replay 和 replay_swap 沿用双字段 Y。summary.json 的 arms 与交接汇总合并了旧例，detail.groups 和主比较只含新页。原答与互换分开读，计分表中 hit 指接收者命中，follow 指供体命中。

从仓库根目录只读核对冻结数据、全部原答、各档的实际 RGB 变化和补充分组。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/strokes_v1
  "$PY" "$SRC/strokes.py" check "$RUN"
  "$PY" "$SRC/audit_strokes.py" "$RUN"
  "$PY" "$SRC/audit_corners.py" "$RUN"
)
```

逐例 HTML 可由 review_strokes.py 加运行目录重建，放在 images 同级。重做实验时，保留 channels_v1 作为上游，在与本轮已冻结新图分开的新父目录下，依次运行 `strokes.py freeze 新路径`、`strokes.py infer 新路径`、`score_strokes.py 新路径`。infer 需要当次 GPU 授权。核验器预期 3440 条。本轮没有训练或外部复核。

## 第十五组 · 四个白格的全部六种配对

[事前方案](../../../docs/symmetry_six_protocol_20261217.md) · [结果和限制](../../../docs/symmetry_six_results_20261217.md) · [交互查看](../../outputs/symmetry_study/six_v2/review.html)。256 张新父页，page 为 0 到 255。target 为原位 0 或整页左移 8 像素 1，f、l 分别改首、末位。干预 dy 为 X、Y，整图参照 dy 为 X、改首、改末。cases.json 的 one、two 表示只换组合名的第一或第二个位置时是否达到双向严格标准。

在仓库根目录使用 CPU 复核面板、选区、全部 73,728 条原答和配对统计。已有 regrade_v2 时复算只校验，不覆盖该目录。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/six_v2
  "$PY" "$SRC/neighbor_pairs.py" check "$RUN"
  "$PY" "$SRC/audit_six.py" "$RUN"
  "$PY" "$SRC/recheck_six.py" "$RUN"
  "$PY" "$SRC/six_diagnostics.py" "$RUN"
)
```

six_v1 在加载时因脚本重名失败，无预测。six_v2 保留相同面板及当时的导航副本。预测 SHA-256 为 `41a14e33223f4ea05c2acb26a66e665ea43f7e292381b288def5a7073a1dcd95`。主目录中的初版 summary.json 与 score_six.py 仅供溯源，三项选格频次以 regrade_v2/summary.json 为准。逐条文件均在主目录，修订范围见 regrade_v2/provenance.json。用上述环境运行 `"$PY" "$SRC/review_six.py" "$RUN"` 可重建查看器，保留 images 同级目录。six_diagnostics.py 为事后分组。

若要复现实验，保留 strokes_v1 冻结记录，在独立父目录下依次执行 neighbor_pairs.py 的 freeze、infer 和 score_six.py 计分，均传入新的运行目录。infer 需要当次 GPU 授权。当前计分脚本直接生成校正口径，recheck_six.py 用于归档版本比对。没有训练或外部复核。

## 第十六组 · 固定 254 格，移动目标数字和整页

[方案](../../../docs/symmetry_locked_protocol_20261217.md) · [结果](../../../docs/symmetry_locked_results_20261217.md) · [逐页查看](../../outputs/symmetry_study/locked_v1/review.html)。target 为 0 原位、1 只移数字、2 整页移动、3 只移数字且锁定其余 254 个向量、4 整页移动且锁定向量。后两者只测 AB、AC、BC。每页每个编辑共用 choices.jsonl 中的一个 core，首末位分别固定。cases.json 中 one_stay、two_stay 要求原答两版正确且单换后均维持原答。summary.json 的 detail.phase 按条件给出计数，detail.changes 和 detail.partners 的 all、common 分别表示全体、两边原答均双对。区间单位为比例。

在仓库根目录用 CPU 只读复核。最后一步是事后分组分析。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/locked_v1
  "$PY" "$SRC/locked_neighbors.py" check "$RUN"
  "$PY" "$SRC/audit_locked.py" "$RUN"
  "$PY" "$SRC/locked_followup.py" "$RUN"
)
```

预测共 141,312 条，SHA-256 为 `5d4544b81926788cbd98db3a2a25259a4bbb555b4aaedb5f6ec35009db839558`。如需重建 HTML，运行 `"$PY" "$SRC/review_locked.py" "$RUN"`，保留 images 同级目录。复现时保留 six_v2 上游快照，使用与本轮图像去重目录分开的新父目录。依次运行 locked_neighbors.py freeze、locked_neighbors.py infer 和 score_locked.py，均以新运行目录作为末尾参数。infer 需要当次 GPU 授权。原始冻结脚本与导航快照保留在运行目录的 snapshot 下。

## 第十七组 · 固定 AB，检验搭档 A 的数值证据

[方案](../../../docs/symmetry_evidence_protocol_20261217.md) · [结果](../../../docs/symmetry_evidence_results_20261218.md) · [本地查看器](../../outputs/symmetry_study/evidence_v1/review.html)。target 为 0 原位、1 只移数字、2 整页移动、3 和 4 分别在两类移动中锁定原位 254 格向量。dy 为接收 X 或接收 Y。aM_bD 指 A 取缺首位表示，B 取供体。R、D、M、L、U、V、H、S 依次是接收、供体、擦首位、擦末位、两个新首位和匹配擦首位与换供体的两种扰动。原始汇总 arms 合并五个位置且按接收值计分。机制结论读取 summary.json 的 detail.W、detail.N 等分组。states 中 t 是严格传值，follow 和 keep 仅要求自然原答双对再看 B 为供体时双向答什么。

从仓库根目录使用 CPU 只读复核，最后一步为事后分组及预设区间复算。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/evidence_v1
  "$PY" "$SRC/partner_evidence.py" check "$RUN"
  "$PY" "$SRC/audit_evidence.py" "$RUN"
  "$PY" "$SRC/evidence_followup.py" "$RUN"
)
```

预测共 92,672 条，SHA-256 为 `b8e3c93f2056d699bc4f64c5cbcda01e992a3dbf4943a07bb5ae2b7217110651`。如需重建查看器，运行 `"$PY" "$SRC/review_evidence.py" "$RUN"`，保留 images 同级目录。复现实验时保留 locked_v1 的上游快照，使用与原来去重目录分开的新父目录，依次执行 partner_evidence.py freeze、partner_evidence.py infer、score_evidence.py，最后一个参数均为新运行目录。infer 使用当次授权的单卡。运行时源码和导航副本绑定在 freeze.json。

## 第十八组 · 同预算真实删除

[方案](../../../docs/symmetry_removal_protocol_20261218.md) · [结果](../../../docs/symmetry_removal_results_20261218.md) · [逐页查看](../../outputs/symmetry_study/removal_v1/review.html)。target 0 至 2 依次是清晰原位、仅数字左移、整页左移，3 至 5 是对应的轻微模糊图。dy 是版本 X、Y。choices.jsonl 每个清晰位置和版本一条，模糊条件复用清晰坐标，参照 VisionZip 重新打分。gap、direct、free 对应排除首位变化格、补回直接格、其余位置自由排名。每组共用一个 AB，rank 和 alt 各测 AF、AG、BF、BG、FG。summary.json 中 detail.phase 的 A、B 为两个补位的平均正确次数，可含半次。loss、interaction 的 ci 为比例的点估计、下限、上限。cases.json 的 covered 为普通 Top 256 对实际变化格的覆盖，0、1、2 分别表示无、部分、全部。

从仓库根目录执行 CPU 只读复核，最后一步属于事后分析。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/removal_v1
  "$PY" "$SRC/remove_neighbors.py" check "$RUN"
  "$PY" "$SRC/audit_removal.py" "$RUN"
  "$PY" "$SRC/removal_followup.py" "$RUN"
)
```

预测共 116,736 条，SHA-256 为 `a595c955df955cd96edc856071a7e2b08031b63f987a72065cb942769b78a019`。运行 `"$PY" "$SRC/review_removal.py" "$RUN"` 重建查看器，保留 images 同级目录。复现时保留 evidence_v1 上游快照，在与原来去重目录分开的新父目录下依次执行 remove_neighbors.py freeze、remove_neighbors.py infer、score_removal.py，末尾均传入新运行目录。infer 使用当次授权的 GPU。运行源码和导航副本绑定在 freeze.json。

## 第十九组 · SROIE 真实小票

[冻结方案](../../../docs/symmetry_realrem_protocol_20261218.md) · [结果](../../../docs/symmetry_realrem_results_20261218.md)。原位与平移分别作为 target 0、1，dy 固定为 0，page 为 Parquet 行号。原始预测 29,148 条，SHA-256 为 `16397070d321489d71b86006de9e8c0fd04ae966dc329bd3e89e96b945b86dde`。

下方 CPU 命令从只读原始账本复核输入与选区，在临时目录重建事后文件，并比对哈希。保留 realrem_source_v1、removal_v1 及项目原环境。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/realrem_v1
  "$PY" "$SRC/realrem.py" check "$RUN"
  TMP=$(mktemp -d)
  for f in freeze.json runtime.json panel.json predictions.jsonl answers.csv choices.jsonl summary.json paired.json snapshot images; do
    ln -s "$PWD/$RUN/$f" "$TMP/$f"
  done
  for script in audit view diagnose sensitivity; do
    "$PY" "$SRC/${script}_realrem.py" "$TMP"
  done
  cmp "$TMP/postcheck.json" "$RUN/postcheck.json"
)
```

原图和 CPU 定位在 `Qwen_vl/outputs/symmetry_study/realrem_source_v1/`。从零重建可在独立仓库副本中准备方案所列 test.parquet，确保该目录没有旧 ocr 子目录。依次运行 receipt_position.py、realrem.py freeze 新目录、realrem.py infer 新目录、score_realrem.py 新目录。仅 infer 需要当次授权的单卡。冻结运行绑定导航、源码、输入及候选几何。推理前只读 image 列。评分后才读取 objects。事后脚本和结果另由 postcheck.json 绑定。review.html 与 images 同级，页码链接例为 `review.html#256-0`。全量结果已接触，后续复用按诊断处理。

## 第二十组 · 同页两问与金额交换

[方案](../../../docs/symmetry_receiptpair_protocol_20261218.md) · [结果](../../../docs/symmetry_receiptpair_results_20261218.md)。实验使用 realrem_v1 的已接触输入。receiptpair_source_v1 为 CPU 制图索引失败记录，未推理。receiptpair_source_v2 为冻结输入来源，receiptpair_v1 为正式诊断账本。page 0–346 为原票，347–693 为半合成，source 均为原行号。target 0/1 为总额/小计，dy 0/1 为原位/交换。预测 SHA-256 为 `7216977e746daf274d873e61876873a8c23c9537e273fe76ddd3c1f15e6d1736`。无真值的 4,554 条小计在 ungraded.jsonl。

从仓库根目录以 CPU 在新临时目录复核全部图像、原答、选区、分组、配对区间与查看器。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/receiptpair_v1
  TMP=$(mktemp -d)
  for f in images snapshot panel.json runtime.json freeze.json choices.jsonl predictions.jsonl ungraded.jsonl; do
    ln -s "$PWD/$RUN/$f" "$TMP/$f"
  done
  "$PY" "$SRC/receipt_pair.py" check "$TMP"
  for step in score audit follow view; do
    "$PY" "$SRC/${step}_receipt_pair.py" "$TMP"
  done
  cmp "$RUN/postcheck.json" "$TMP/postcheck.json"
)
```

从零重建请在独立副本保留第十九组的源数据与冻结目录，在空的 receiptpair_source_v2 中用 pair_pages.py 加目录路径制图，再按 receipt_pair.py freeze、receipt_pair.py infer、score_receipt_pair.py、audit_receipt_pair.py、follow_receipt_pair.py、view_receipt_pair.py 顺序传入同一个新运行目录。仅 infer 使用当次授权的 GPU。查看器和 images 同级，链接示例为 `review.html#50-0`。已接触来源后续按诊断处理。

## 第二十一组 · 字段数量 × 视觉预算

[事前方案](../../../docs/symmetry_pressure_protocol_20261218.md) · [事后顺序方案](../../../docs/symmetry_pressure_order_protocol_20261219.md) · [结果与反例](../../../docs/symmetry_pressure_results_20261219.md)。pressure_source_v1 为新半合成面板，使用 receiptpair_v1 的已接触背景和遮挡底图。pressure_v1 的 page = 4 × source + 字段档序号，pressure_order_v1 的 original 指向主表 page。target 为字段序号，配对者为 target XOR 1，dy 0/1 为原位/交换。每张图分别给所有字段提问。主表 707,880 条，预测 SHA-256 为 `16d89aa3948673196e4a021dd0ab0a65bcc181d7c273a51c74c5592483de49e9`。事后对照 83,280 条，SHA-256 为 `d77596f4bf0a5b961b6db3eb54b889bc842677872eb9e345bf0407fc3eb142d5`。

仅用 CPU，在临时目录重算主表、补充表和逐题页面。顺序对照脚本也会读取原主表中的 answers.csv 对比跨批一致性。

```bash
(
  set -e
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/pressure_v1
  ORDER=Qwen_vl/outputs/symmetry_study/pressure_order_v1
  TMP=$(mktemp -d)
  mkdir "$TMP/main" "$TMP/order"
  for f in images snapshot panel.json runtime.json freeze.json choices.jsonl predictions.jsonl; do
    ln -s "$PWD/$RUN/$f" "$TMP/main/$f"
  done
  for f in snapshot panel.json runtime.json freeze.json predictions.jsonl changes.json; do
    ln -s "$PWD/$ORDER/$f" "$TMP/order/$f"
  done
  "$PY" "$SRC/pressure.py" check "$TMP/main"
  "$PY" "$SRC/score_pressure.py" "$TMP/main"
  "$PY" "$SRC/pressure_order.py" score "$TMP/order"
  "$PY" "$SRC/audit_pressure.py" "$TMP/main"
  "$PY" "$SRC/audit_pressure_order.py" "$TMP/order"
  "$PY" "$SRC/view_pressure.py" "$TMP/main" "$TMP/order"
  cmp "$TMP/main/postcheck.json" "$RUN/postcheck.json"
)
```

从零重建须在独立副本保留第 20 组上游文件，按 pressure_pages.py 加 pressure_source_v1 路径、pressure.py freeze 和 infer 加 pressure_v1 路径、score_pressure.py 加 pressure_v1 路径顺序执行。随后 pressure_order.py 的 freeze、infer、score 分别传入 pressure_order_v1 路径。仅 infer 需要当次授权 GPU。查看器 review.html 与主表 images 同级。主表和事后对照共享背景，跨界选择属于事后重放。

## 第二十二组 · 纵向相位与跨界保护

[冻结方案](../../../docs/symmetry_riskphase_protocol_20261219.md)使用 347 个已接触背景和重新生成的金额表。每页 16 问、两版、32 个整数位移，每题比较 8 条策略。推理与评分使用独立的 riskphase_v1 目录，图像、预测、逐题评分和交接简报按仓库惯例保存在本地。单独克隆源码无法还原本地数据与运行快照。

已有完整原答时，可在仓库根目录用以下命令仅在临时目录重算。需要本机相同版本的环境和冻结源码。

```bash
(
  set -eu
  export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
  PY="$HOME/miniconda3/envs/qwen3vl_clean/bin/python"
  SRC=Qwen_vl/scripts/symmetry_study
  RUN=Qwen_vl/outputs/symmetry_study/riskphase_v1
  TMP=$(mktemp -d)
  for f in snapshot panel.json runtime.json freeze.json predictions.jsonl; do
    ln -s "$PWD/$RUN/$f" "$TMP/$f"
  done
  "$PY" "$SRC/score_riskphase.py" "$TMP"
  for f in answers.csv effects.json summary.json; do
    cmp "$TMP/$f" "$RUN/$f"
  done
)
```

从零复现需要第 20 组 receiptpair_v1 和第 21 组 pressure_order_v1 上游文件。在独立副本中先给 riskphase_pages.py 传入 riskphase_source_v1 路径，随后给 riskphase.py 依次传入 freeze、infer 和对应的 riskphase_v1 目录，最后将该目录传给 score_riskphase.py。只有 infer 使用 GPU。interim_riskphase.py 仅用于读取已完成的前若干页，结果与正式评分分开存放。

[第二十二组结果](../../../docs/symmetry_riskphase_results_20261220.md)及[可移植聚合材料](../../../docs/symmetry_riskphase_20261220/)已归档。独立复算、覆盖检查和交互图可在以上临时目录评分成功后接着运行。以下命令放在同一子 shell 内，位于最后的右括号之前。

```bash
ln -s "$PWD/$RUN/images" "$TMP/images"
"$PY" "$SRC/audit_riskphase.py" "$TMP"
"$PY" "$SRC/riskphase_coverage.py" "$TMP"
"$PY" "$SRC/view_riskphase.py" "$TMP"
for f in audit.json coverage.json phase.svg review.html; do
  cmp "$TMP/$f" "$RUN/$f"
done
```
