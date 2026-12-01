# R-res 实验证据索引

从 [当前研究入口](RESEARCH_CURRENT.md) 查强对照、机制证据和停止判断。下表给出正式报告和对应原始路径。

| 主题 | 本仓库材料 | 完整原运行 |
| --- | --- | --- |
| 强整图对照与三域证据选择 | [预注册](rres_evidence_full_prereg_20261126.md)、[三域报告](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/report.md)、[总结](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/final_summary.md)、[整轮审计](../Qwen_vl/outputs/rres_evidence_full/run_20261126/analysis/full_goal_audit.json) | [完整运行目录](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_evidence_full/run_20261126/) · [共用对照逐请求账本](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_evidence_full/run_20261126/baselines/requests.sqlite) |
| HAWK、原生 R-res、同像素对照 | [HAWK 全量](hawk_full_results_20261120.md)、[同像素主报告](../Qwen_vl/outputs/hawk_same_pixel/run_20261123/analysis_v2/report.md)、[原共享交接](rres_hawk_research_summary_20261124.md)、[+18% 同像素对照](../Qwen_vl/outputs/rres_uniform18_same_pixel/run_20261124/analysis/report.md) | [HAWK 全量](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/hawk_full/) · [HAWK 同像素](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/hawk_same_pixel/) |
| 自动局部保清、已知位置和选择器 | [自动圈框](../Qwen_vl/outputs/rres_auto_roi/run_20261126/analysis/report.md)、[一次编码选择器](../Qwen_vl/outputs/rres_keep_where/run_20261127/analysis/report.md)、[局部可达性](../Qwen_vl/outputs/rres_local_reachability/cpu_20261127/report.md) | [自动圈框](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_auto_roi/) · [选择器](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_keep_where/) · [CPU 对照](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_local_reachability/) |
| 固定预算的读出机制和监督 | [广度结果](rres_breadth_results_20261124.md)、[字符替换](../Qwen_vl/outputs/rres_edit_transplant/run_20261127/analysis/report.md)、[匹配效应蒸馏](../Qwen_vl/outputs/rres_effect_distill/run_20261127/analysis/report.md) | [广度账本](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_breadth_20261124/) · [字符替换](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_edit_transplant/) · [效应蒸馏](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_effect_distill/) |
| 横向采样独立确认 | [报告](../Qwen_vl/outputs/rres_axis_confirm/run_20261127/analysis/report.md)、[独立审计](../Qwen_vl/outputs/rres_axis_confirm/run_20261127/analysis/independent_audit.json) | [独立确认逐请求账本](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_axis_confirm/run_20261127/requests.sqlite) |
| 窗口重排接口失败 | [终态](../Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/status.json)、[门禁](../Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/gpu_gates.json)、[失败账本](../Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/requests.sqlite)、[后续单图诊断方案](rres_window_identity_diag_20261201.md) | [初次运行、快照及冻结](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_window_bridge/mechanism_20261127/) |

## 源码与旧结果定位

- R-res 实验脚本在 [`Qwen_vl/scripts`](../Qwen_vl/scripts/)，协议在 [`docs`](./)。本仓库 Git 保留了各家族的关键报告、状态、审计和部分逐题记录。
- [分拆前导航](research_snapshot_20261202.md) 和 [原交接](project_handoff.md) 保留原字节。`codex/archive-pre-split` 保留了当时的源码和文档，包括未纳入 Git 的文件；用 `git show codex/archive-pre-split:路径` 可按原路径读取。旧导航中过往的启动记录请结合具体运行的最新终态解读。
- 原始 SQLite、未选入 Git 的逐题输出、失败快照、图像、权重和缓存保存在 [原 EADP 工作区](/media/disk2/YZX/research/EADP/)。旧链接如果在本仓库缺少目标，按同一仓库相对路径在原目录查找。较早 19 族实验另有 [校验和归档](../Qwen_vl/outputs/research_archive/20261115/README.md)。
- 历史复算使用冻结记录中的原绝对路径和实际软件环境。部分历史脚本直接引用 [HAWK 固定源码](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/upstream/HAWK/)、原评测图片或本机模型缓存。新实验在本仓库使用自己的运行目录和冻结清单，核对实际模型路径后再启动。
- RTG、AnchorZip 和开放创新线的交接在 [EADP-Innovation](../../EADP-Innovation/docs/RESEARCH_CURRENT.md)。
