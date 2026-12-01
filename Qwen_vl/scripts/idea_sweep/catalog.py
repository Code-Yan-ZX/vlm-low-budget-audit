"""The numbered ideas retain the identities used in the user-facing proposal.

An implementation, a synthetic test, an offline diagnostic and a deployable
evaluation are distinct states. No prerequisite failure is reported as a
completed training experiment.
"""
from __future__ import annotations

IDEAS = [
    (1, "single_resize", "原图一次采样", 0, "resolution"),
    (2, "rectangular", "少补边矩形网格", 0, "resolution"),
    (3, "discriminative_resizer", "字符辨别下采样器", 3, "resolution_training"),
    (4, "monotone", "单调非均匀整图采样", 1, "resolution"),
    (5, "visible_kd", "可辨识性约束低清蒸馏", 3, "resolution_training"),
    (6, "equivariant", "坐标等变学生", 1, "student_training"),
    (7, "detail_risk", "细节损失风险预测", 2, "routing"),
    (8, "medium_resolution", "中分辨率学生", 0, "resolution"),
    (9, "alias_consensus", "答案别名共同证据", 1, "teacher_training"),
    (10, "contrastive_teacher", "可信易混答案差分teacher", 1, "teacher_training"),
    (11, "visual_words", "视觉必要答案词监督", 2, "teacher_training"),
    (12, "reliable_teacher", "teacher可靠度监督", 2, "teacher_training"),
    (13, "soft_boundary", "排名边界软监督", 1, "student_training"),
    (14, "irrelevant_edit", "无关字段编辑不变性", 3, "student_training"),
    (15, "contextual_question", "预训练问题上下文", 2, "student_training"),
    (16, "role_options", "题干选项角色及排列等变", 1, "student_training"),
    (17, "prompt_consistency", "等价提示一致性", 1, "student_training"),
    (18, "budget_conditioned", "非嵌套预算条件排序", 2, "student_training"),
    (19, "balanced_groups", "证据类型均衡训练", 1, "student_training"),
    (20, "active_teacher", "teacher主动选样", 2, "student_training"),
    (21, "atomic_units", "最小可读单元选择", 2, "structure"),
    (22, "field_support", "字段值及消歧上下文", 2, "structure"),
    (23, "connected_paths", "图表连接关系保护", 3, "structure"),
    (24, "negative_coverage", "否定问题排除证据", 2, "structure"),
    (25, "crop_context", "真实裁图充分上下文", 1, "systems"),
    (26, "batch_budget", "batch实际成本预算", 3, "systems"),
    (27, "early_semantic", "浅层ViT语义选集", 3, "systems"),
    (28, "sparse_ffn", "全位置attention稀疏FFN", 3, "systems"),
    (29, "visual_cache", "同页多问视觉缓存", 0, "systems"),
    (30, "repair_break", "修复破坏双风险路由", 2, "routing"),
]


def catalog():
    return [dict(id=i, key=k, title=t, priority=p, family=f,
                 state="planned", evidence=None) for i,k,t,p,f in IDEAS]


def by_id(number):
    return next(row for row in catalog() if row["id"] == int(number))
