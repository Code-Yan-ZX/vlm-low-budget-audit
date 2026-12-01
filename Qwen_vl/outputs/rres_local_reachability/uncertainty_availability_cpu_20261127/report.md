# 既有局部动作账本中不确定性信息的可用性

预定问题：能否直接用已完成的同题局部动作账本，关联 Qwen 真实答题置信度与局部动作的得失？本次只检查已完成账本的字段、父图身份，不读取分数或进行中确认集。

动作记录中的 fit／dev／oracle／heldout 各为 4,480／1,120／1,536／1,536 条。全部保留生成 token IDs；顶层 logits、first_logits、logprobs、confidence、entropy 和 margin 字段均为空或不存在，普通请求也没有首 logits 哈希。生成 token 本身不能还原其置信度。

独立 conditional_decode 的 128 个父图保存了前四个生成位置的 top-2 分数，但与上述四组动作父图的交集均为零。因此不能从这些记录配对检验 Qwen 不确定性和局部动作真实得失。conditional_decode 的额外语言分支成本诊断已高于既定 1.03 比例，且没有完整改写答案；不能替代这项缺失的配对证据。

输入图像必须在 Qwen 视觉编码之前选定。对已经生成的强基线答案读取置信度，再换成局部图进行 Qwen 编码，会多一次 Qwen 视觉前向；在已编码特征上处理则是另一个方案，需要单独测问答和时延。没有发现可据此直接晋级的既有低成本信号。本结论只涉及所查字段和四组动作面板，不否定未来新采集的信号。

[机器可读结果及源哈希](summary.json) · [复算入口](../../../scripts/rres_local_reachability/uncertainty_availability.py)
