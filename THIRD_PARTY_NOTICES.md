# Third-party notices

本仓库根目录的 `LICENSE`（MIT）适用于**本仓库自研部分**：`docs/`、`Qwen_vl/scripts/rres_*`、
`Qwen_vl/model/`、`LLaVA_Video/`、以及 `LLaVA/` 与 `Qwen_vl/` 中由本项目新增或改写的文件。
下列第三方组件**各自沿用其上游许可，不受本仓库 MIT 覆盖**。

上游许可信息于 **2026-12-09** 通过 GitHub API 核对，核对方式在同一条目里注明。

## 完整捆绑的库

| 路径 | 上游 | 许可 | 说明 |
| --- | --- | --- | --- |
| `Qwen_vl/VLMEvalKit/` | [open-compass/VLMEvalKit](https://github.com/open-compass/VLMEvalKit) | **Apache-2.0** | 656 个文件，上游 `LICENSE` 已随目录保留。API 核对：`license.spdx_id = Apache-2.0`。 |

## 子模块（仅指针，未再分发内容）

| 路径 | 上游 | 说明 |
| --- | --- | --- |
| `Qwen_vl/third_party/CatchUp` | https://github.com/pej0918/CatchUp.git | `.gitmodules` 记录，仓库内只有一个 gitlink，不含上游源码副本。取用请从上游克隆并遵循其许可。 |
| `Qwen_vl/third_party/LayoutLite` | https://github.com/dpxudong/LayoutLite.git | 同上。 |

## 上游代码库的改造副本

| 路径 | 上游 | 许可 | 说明 |
| --- | --- | --- | --- |
| `LLaVA/` | [LLaVA-VL/LLaVA](https://github.com/LLaVA-VL/LLaVA) | **Apache-2.0** | 125 个文件，含上游 `llava/` 包（`constants.py`、`conversation.py`、`eval/`、`playground/` 等）与本项目新增的 `llava/model/llava_arch_CDPruner.py`、`llava_arch_HiPrune.py`、`efficiency/` 等。上游仓库已迁移（`liuhaotian/LLaVA` 现为 Not Found）。已按原文补入 `LLaVA/LICENSE`（抓取自上游 `main` 分支，未改动正文）。**注意**：该文件尾部为上游原样保留的 `[yyyy] [name of copyright owner]` 模板行。 |

## 仅作说明性快照的文件（无上游源码）

以下目录保存的是**上游项目的 README / 文档片段**，用于复现时导航与口径对齐，不含可执行的上游源码：

| 路径 | 对应论文 / 仓库 | 许可状态 |
| --- | --- | --- |
| `Qwen_vl/outputs/rres_evidence_full/assets/AttWarp/` | Constructive Distortion: Improving MLLMs with Attention-Guided Image Warping — [arXiv:2510.09741](https://arxiv.org/abs/2510.09741) · [项目页](https://dwipddalal.github.io/Attwarp/) | 3 个 Markdown，上游许可未随快照保存 |
| `Qwen_vl/outputs/rres_evidence_full/assets/Glance-ETD/` | Glance, then Select: Evidence-Tempered Visual Token Selection | 8 个 Markdown（多为目录占位说明） |
| `Qwen_vl/outputs/rres_breadth_20261124/reference_sources/LLaVA_official/` | LLaVA-VL/LLaVA | 13 个 Markdown，Apache-2.0（见上） |
| `.../reference_sources/AdaptVision/` | [AdaptVision/AdaptVision](https://github.com/AdaptVision/AdaptVision) — [arXiv:2512.03794](https://arxiv.org/abs/2512.03794) | 3 个 Markdown，API 核对上游为 **Apache-2.0** |
| `.../reference_sources/adaptvision_vllm0102_tf4576/` | huggingface_hub 模板文档 | 2 个 Markdown，许可以其上游仓库为准 |
| `.../reference_sources/DiVT/` | A More Word-like Image Tokenization for MLLMs（CVPR 2026） | 2 个 Markdown |
| `.../reference_sources/SFPruner/` | SFPruner（ECCV 2026） | 1 个 Markdown |

## 需要确认的一项

`Qwen_vl/outputs/rres_evidence_full/assets/Foveated-Compression/models/mixed_resolution.py`

该仓库内证据不足以判定它是**本项目的复现实现**还是**上游源码拷贝**：文件本身没有版权头，
提交信息（`9ef9d952`）也不含出处，而同目录的 `README.md` 是上游项目说明。
上游为 [Donghyun99/Foveated-Compression](https://github.com/Donghyun99/Foveated-Compression)，
API 核对许可为 **MIT**，因此**两种归属都与本仓库的 MIT 许可兼容**，不影响发布；
但若你要单独再分发该文件，建议先确认出处以便正确署名。

另：`assets/glance_textocr_train/training_report.json` 与 `reference_sources/qualification.json`
是本仓库自有产物，不是第三方内容。

## 数据集

本仓库**不再分发**任何基准图像或标注（TextVQA、ChartQA、TextOCR、ST-VQA、VizWiz、HierText、
DocVQA、ScreenSpot-Pro、TAT-DQA、ExtractBench 等）。`Qwen_vl/README.md` 与 `LLaVA*/` 的脚本
指向各基准的官方下载入口，使用时遵循各数据集自身条款。
`Qwen_vl/outputs/` 中保存的是本项目产生的结构化结果与冻结清单，不含原始图像。

## 请上游知悉

如果你在自己的工作中用到本仓库中继承自他人的代码，请以上游仓库为准取得许可与署名，
本仓库的 MIT 许可不构成对其的再授权。
