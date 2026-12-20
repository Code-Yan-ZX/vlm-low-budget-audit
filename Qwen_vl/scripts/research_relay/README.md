# 实验托管与交接

当前 GPT 对话负责提出问题、事前确定判据、编写和检查实验脚本，并在交接后判断下一步。等待由本机 Python 进程承担。Claude Code 使用本机已配置的模型，可选地复核一次数值摘要。无需新建 GPT 会话、API 密钥或定时 GPT 任务。

## 在对话中使用

可以直接说「把第四组按托管模式跑完。用新样本，允许这轮冻结推理和 CPU 评分。Claude 只看汇总。完成或异常时桌面提醒，我回来后再判断。」指定的范围只覆盖当轮。只想讨论时可以说「先定判据，不开 GPU」。

1. GPT 在当前对话里先写下研究问题、样本和预算、三项以内的关键对比、停止条件、预期记录数与输出路径。新实验需和监控分别在后台运行，实验任务本身要按顺序执行推理和 CPU 评分。托管脚本不会执行实验、修改源目录或重启失败任务。
2. 监控每 30 秒读取文件状态和日志尾部，期间不调用模型。看到完成标记和评分汇总后核对哈希、预期条数、逐题唯一性、原答和计数。若日志出现 Python 回溯、CUDA 内存不足、核验失败，或连续 30 分钟没有文件更新，写出需检查状态并退出。停滞只代表没有可见进展。监控退出不会终止实验。
3. 启用 `--claude` 时，脚本在核验成功后用已配置的 CLI 对聚合指标做一次复核。保留模型标识和意见，不回传原图、逐条答案、路径和日志。条件名和汇总数值会交给该 CLI 配置的提供方，本机装有客户端不保证推理在本机。敏感任务省略该选项。启用前可先只跑本地核验，查看 `metrics.json` 后再决定。
4. 使用 `--notify` 尝试本机桌面提醒，需要当前用户有可用通知服务。后台进程不向聊天发消息。回到原对话说「读取刚才的交接，判断是否值得继续」即可。默认不再开 GPT，请勿把模型文本当作命令。

## 本仓库的调用方式

从仓库根目录执行。以下是已完成的第三组实验的本地核验，既不启动 GPU，也不调用模型。

```bash
RELAY=Qwen_vl/scripts/research_relay/relay.py
RUN=Qwen_vl/outputs/symmetry_period/run_20261216
python3 "$RELAY" "$RUN" --expected 4608
```

新任务使用自己的独立 RUN 路径和预先算好的记录数 EXPECTED。推理脚本把标准输出写入运行目录的 gpu.log 并在成功后串联评分脚本。独立启动监控的命令如下。

```bash
python3 "$RELAY" "$RUN" --expected "$EXPECTED" --background --notify --claude
```

`--background` 启动单次 systemd 用户服务，终端返回服务名和交接路径。可用 `systemctl --user status 服务名` 检查，或用 `systemctl --user stop 服务名` 只停监控。任务完成自动回收。依赖本机用户服务和登录环境，不保证注销或重启后恢复。省略此参数则前台运行。按需设置 `--poll 30 --stall 1800`，单位秒。

源目录位于 `Qwen_vl/outputs/<实验>/<运行>`，交接写到 `Qwen_vl/outputs/research_relay/<实验>/<运行>/`。一轮使用一个目录。

| 文件 | 用途 |
|---|---|
| status.json | 等待、已核对、需检查或 CLI 复核状态 |
| HANDOFF.md | 给当前 GPT 的简报。列出各条件总数、准确率、截断和最多六项配对指标。模型意见单列 |
| metrics.json | 本地筛选的统计量，启用复核时作为输入数据 |
| review.started、review.json | 同目录一次启动的指纹与复核结果。超时上限 120 秒，启动后不自动重试 |

只读当前任务的状态，不依赖跨目录的「最新」推断。退出码 0 表示核对完成，1 表示需查原实验，2 表示 CLI 失败或参数、锁冲突。核对失败后此前的 metrics 和 review 可能仍在，以 status 为准。

## 新实验的文件约定

第二组和第三组已按此接口验证。第一组使用不同格式的 pages.csv，不能直接套用。新实验沿用相同字段或先写适配器。

- gpu.log 以单独一行 `completed <predictions.jsonl 的 SHA-256>` 表示推理成功。等待评分时保持输出路径不变，建议采用原子写入。
- predictions.jsonl 和 answers.csv 使用 page、target、dy、arm 联合唯一索引。每行原始 prediction 对应 CSV 的 answer，truncated 使用 0 或 1，hit 为二元正确性。核验会核对计数，独立重新判题和统计区间由实验评分脚本承担。
- summary.json 的 sha256 绑定 freeze.json、predictions.jsonl、answers.csv。arms 按条件提供 hits 和 truncated。可提供 exact、same_phase、differences 或 contrasts 的数值汇总。建议将主对比置于 contrasts 开头，用三元数组表示点估计与区间两端，紧凑摘要上限 7000 个 JSON 字符。
- 终端模型通过 `claude -p --safe-mode --tools "" --strict-mcp-config --no-session-persistence` 接收标准输入，不授予仓库读写和命令执行能力。不需要跳过权限检查。[Claude Code CLI 参考](https://code.claude.com/docs/en/cli-reference)

## 第四组的交接重点

主格与锚点来自不同方案时可能重叠，先验证共同候选池与预算。保留未修正参照。简报优先列主格效应、锚点效应、二者交互，分别附正确率、原正确保留和原错误修复的分母。若只是稳定地答错，不把它当作方法提升。具体样本量、原始对照数和实验执行仍按当轮确认的范围。
