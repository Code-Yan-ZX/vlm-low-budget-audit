# ST-VQA 双原题候选的预先冻结补充窗口

ST-VQA 首批 24 张实图有 9 张通过同载体、同行和两题指代的盲核，少于先导的 16 图下限。首批没有任何模型问答。在本地 TextVQA TRAIN 的独立元数据普查中，按相同几何、两题区别和至少 6/10 答案共识，只有 4 张历史外候选。下一步穷尽 ST-VQA 已冻结的余下 18 张，估计该语料在固定低视觉预算下能否形成同图双原题面板。 首批资格终态（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_two_question_field_confirm_20261202/cpu_stop_physical_carrier/audit.json`） · 元数据排名（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_two_question_field_confirm_20261202/queue.json`） · TextVQA 供给（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_textvqa_dual_union_census_20261202/report.json`）

全部 18 个余下父图沿用既有排名，另外物化并盲核。严格保留首次协议的实体载体、同行、两题各指向不同已知词框、裁图投影、原生总预算、文本和归档排重约束。将整图与候选框用盲码展示，不提供标准答案、既有第一批结果或模型输出。排查两窗口跨图的精确与近重复，保留两窗口全部判定。第一批使用独立冻结的实体载体审计结果。

两窗口均完成后，按最初冻结排名取前 24 个合格父图；有 16–23 个则用前 16 个。低于 16 仍停在 CPU。正式启用时沿用先导协议中的四臂、两图门禁、分析和冻结模型，报告首批与补充批的筛查数，禁止根据问答结果重选。这个扩展只评估共同联合框中两个像素来源和自然题面切换的行为。单独恢复一个字段采样的实验需前瞻性另立协议。 [原双原题协议](rres_roi_stvqa_dual_union_20261202.md)
