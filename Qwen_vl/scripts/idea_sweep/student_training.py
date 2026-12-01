"""Small, explicit training adapter for idea-sweep student mechanisms.

Callers supply frozen input features and fit/validation labels. This module
never opens benchmark files, picks checkpoints, creates negative answers, or
loads contextual encoders. Keep every arm's updates/exposures fixed and record
additional teacher/context-encoder compute separately.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from typing import Mapping
import random

import torch
from torch import nn

from ..paired_pruning.models import PruningScorer
from .student import (BudgetConditionalScorer, ContextualQuestionScorer,
                      RoleQuestionScorer, alias_teacher, consistency_loss,
                      group_balanced_sampler, grouped_loss, membership_loss, soft_membership,
                      teacher_reliability)


@dataclass(frozen=True)
class StudentLossConfig:
    idea: int = 0
    budget: int = 256
    soft_temperature: float = 0.05
    consistency_weight: float = 0.2
    worst_group_weight: float = 0.0
    reliability_floor: float = 0.1

    def __post_init__(self):
        if self.idea not in (0, 6, *range(9, 25)) or self.budget < 1:
            raise ValueError("supported student ideas are 0 (control), 6, and 9--24")
        if self.consistency_weight < 0 or not 0 <= self.worst_group_weight <= 1:
            raise ValueError("invalid consistency/group weights")
        if not 0 <= self.reliability_floor < 1 or self.soft_temperature <= 0:
            raise ValueError("invalid reliability floor or temperature")


def make_student(model_config: Mapping, idea: int = 0,
                 contextual_dim: int | None = None) -> nn.Module:
    """Create a fresh arm; initialize its common base from the same seed/control."""
    if idea == 16:
        return RoleQuestionScorer(dict(model_config))
    base = PruningScorer(dict(model_config))
    if idea == 15:
        if contextual_dim is None:
            raise ValueError("idea 15 needs explicit frozen encoder output dimension")
        return ContextualQuestionScorer(base, contextual_dim)
    if idea == 18:
        return BudgetConditionalScorer(base)
    if idea not in (0, 6, *range(9, 25)):
        raise ValueError("unsupported student idea")
    return base


def forward_student(model, batch: Mapping, idea: int = 0, budget: int = 256,
                    prefix: str = "") -> dict[str, torch.Tensor]:
    """Only input-derived tensors are passed to inference, with explicit schemas.

    Common: features [B,S,N,D], question [B,L,D], question_mask bool [B,L].
    15: contextual_question [B,L,C], question_mask.
    16: stem [B,L,D], stem_mask, options [B,O,M,D], option_mask.
    18: optional budget [B] overrides the common integer budget.
    ``prefix='changed_'`` reads equivalent prompts/images for consistency.
    """
    def get(key):
        return batch[prefix + key]
    features = get("features")
    if idea == 15:
        return model(features, get("contextual_question"), get("question_mask"))
    if idea == 16:
        return model(features, get("stem"), get("stem_mask"), get("options"), get("option_mask"))
    if idea == 18:
        return model(features, get("question"), get("question_mask"), batch.get(prefix + "budget", budget))
    return model(features, get("question"), get("question_mask"))


def _hard_membership(teacher, budgets):
    if teacher.ndim != 2 or not bool(torch.isfinite(teacher).all()):
        raise ValueError("teacher must be finite [B,N]")
    b, n = teacher.shape
    budgets = torch.as_tensor(budgets, device=teacher.device).expand(b)
    if bool(((budgets < 1) | (budgets > n) | (budgets != budgets.round())).any()):
        raise ValueError("integer budgets [B], 1<=K<=N required")
    order = teacher.argsort(dim=-1, descending=True, stable=True)
    target = torch.zeros_like(teacher)
    target.scatter_(1, order, (torch.arange(n, device=teacher.device)[None] < budgets[:, None]).to(teacher))
    return target


def training_targets(batch: Mapping, config: StudentLossConfig):
    """Training-only supervision; specialized arms fail if their evidence is absent.

    9 teacher_aliases [B,A,N], optional alias_weights [B,A].
    10 contrastive_teacher [B,N], computed with a validated distractor objective.
    11 visual_teacher [B,N], computed with visual_answer_weights on answer NLL.
    12 reliability_variants [B,A,N], teacher_correctness [B].
    13 teacher [B,N] becomes soft boundary membership.
    18 teacher must already match each example's supplied budget; it must not be
       a test-selected mask. No nested target assumption is imposed by this API.
    """
    teacher = batch["teacher"]
    if config.idea == 9:
        teacher = alias_teacher(batch["teacher_aliases"], batch.get("alias_weights"))["utility"]
    elif config.idea == 10:
        teacher = batch["contrastive_teacher"]
    elif config.idea == 11:
        teacher = batch["visual_teacher"]
    budgets = batch.get("budget", config.budget) if config.idea == 18 else config.budget
    if config.idea == 13:
        target = soft_membership(teacher, config.budget, config.soft_temperature)
    else:
        target = _hard_membership(teacher, budgets)
    reliability = None
    if config.idea == 12:
        reliability = teacher_reliability(batch["reliability_variants"],
                         batch["teacher_correctness"], config.budget, config.reliability_floor)
    return target, reliability


def student_objective(model: nn.Module, batch: Mapping, config: StudentLossConfig):
    """Return differentiable total and detached diagnostics, using matched BCE control.

    For 14/17, changed_features/question/mask must be verified equivalent on fit
    data. 14 also requires unchanged_mask; 17 covers every original token unless
    explicit correspondence/unchanged_mask is supplied. Preserve a teacher
    anchor so consistency cannot train a constant selector.
    """
    output = forward_student(model, batch, config.idea, config.budget)
    if output["scores"].shape[1] != 1:
        raise ValueError("idea-sweep membership training uses one score head")
    target, reliability = training_targets(batch, config)
    losses = membership_loss(output["scores"], target, reliability)
    groups = batch.get("groups", ["all"] * len(losses))
    if config.idea == 19:
        total = grouped_loss(losses, groups, config.worst_group_weight)
    else:
        total = losses.mean()
    consistency = total * 0
    if config.idea in (6, 14, 17):
        changed = forward_student(model, batch, config.idea, config.budget, prefix="changed_")
        if config.idea == 6 and "correspondence" not in batch:
            raise ValueError("coordinate equivariance requires actual token correspondence")
        if config.idea == 14 and "unchanged_mask" not in batch:
            raise ValueError("irrelevant-edit training requires independently validated unchanged_mask")
        consistency = consistency_loss(output["scores"], changed["scores"],
                         batch.get("unchanged_mask"), batch.get("correspondence")).mean()
        total = total + config.consistency_weight * consistency
    return total, {"membership_loss": float(losses.detach().mean()),
                   "consistency_loss": float(consistency.detach()),
                   "examples": len(losses), "target_mass": target.detach().sum(-1).cpu().tolist()}


def train_step(model, optimizer, batch: Mapping, config: StudentLossConfig,
               max_grad_norm: float = 5.0):
    """One real optimizer update, restricted to a fit-labelled batch.

    ``role`` must be 'fit', or a sequence containing only 'fit'. Validation is
    done by student_objective under no_grad/eval; held-out test data must not be
    loaded into this trainer. Checkpoint selection remains caller-controlled.
    """
    role = batch.get("role")
    roles = [role] if isinstance(role, str) else role
    if not roles or any(value != "fit" for value in roles):
        raise ValueError("optimizer updates require explicit fit-only role")
    if max_grad_norm <= 0:
        raise ValueError("positive gradient clipping required")
    model.train(); optimizer.zero_grad(set_to_none=True)
    loss, diagnostics = student_objective(model, batch, config)
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return {**diagnostics, "loss": float(loss.detach()), "gradient_norm": float(norm)}


VARIANT_IDEAS = {
    "trainfullbag": 0, "equivariant": 6, "alias_consensus": 9, "contrastive_margin": 10,
    "visual_words": 11, "reliable_teacher": 12, "soft_boundary": 13,
    "irrelevant_consistency": 14, "frozen_context": 15, "role_options": 16,
    "prompt_consistency": 17, "budget_conditioned": 18, "balanced_groups": 19,
    "active_labels": 20, "multibudget_shared_control": 0,
}

VARIANT_ALIASES = {"contrastive_teacher": "contrastive_margin",
                   "irrelevant_edit": "irrelevant_consistency",
                   "contextual_question": "frozen_context", "active_teacher": "active_labels"}


class _CachedRows:
    """Load only supplied fit/val rows; bounded LRU avoids caching every image."""
    def __init__(self, rows, cache_size=8):
        self.rows, self.cache_size, self.loaded = list(rows), cache_size, OrderedDict()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        entry = self.rows[index]
        if isinstance(entry, Mapping) and "features" in entry:
            return entry
        if index not in self.loaded:
            path = entry["path"] if isinstance(entry, Mapping) else entry
            row = torch.load(Path(path), map_location="cpu", weights_only=True)
            if not isinstance(row, Mapping):
                raise ValueError("cached row must be a mapping")
            row = dict(row)
            if isinstance(entry, Mapping):
                for key in ("role", "page_id", "parent_id", "group", "item_id", "dataset"):
                    if key in entry and key in row and entry[key] != row[key]:
                        raise ValueError(f"cache index/payload {key} mismatch")
                    if key in entry:
                        row[key] = entry[key]
                if "variant_view" in entry:
                    view = row.get("variant_inputs", {}).get(entry["variant_view"])
                    if not isinstance(view, Mapping) or view.get("eligible") is not True:
                        raise ValueError("variant view requires independently eligible=True inputs")
                    row.update(view)
                if "field_overrides" in entry:
                    overrides = entry["field_overrides"]
                    if set(overrides) - {"reliability"}:
                        raise ValueError("only explicit reliability random-control overrides are supported")
                    row.update(overrides)
            row.setdefault("page_id", Path(path).stem)
            self.loaded[index] = row
            while len(self.loaded) > self.cache_size:
                self.loaded.popitem(last=False)
        self.loaded.move_to_end(index)
        return self.loaded[index]


def _required_row_fields(variant):
    common = {"features", "question", "teacher", "role", "group"}
    additions = {
        "equivariant": {"aug_features", "correspondence"},
        "alias_consensus": {"alias_maps"}, "contrastive_margin": {"contrastive"},
        "visual_words": {"visual_words"}, "reliable_teacher": {"reliability"},
        "irrelevant_consistency": {"aug_features", "aug_question", "unchanged_mask"},
        "frozen_context": {"contextual_question"},
        "role_options": {"question_content", "option_embeddings", "option_mask"},
        "prompt_consistency": {"aug_question"},
        "budget_conditioned": {"budget_teachers"}, "multibudget_shared_control": {"budget_teachers"},
        "active_labels": {"independent_labels"},
    }
    return common | additions.get(variant, set())


def _validate_cached_row(row, variant):
    missing = _required_row_fields(variant) - set(row)
    if missing:
        raise ValueError(f"{variant} missing cache fields: {sorted(missing)}")
    if row["role"] not in ("fit", "val"):
        raise ValueError("trainer accepts only fit/val, never screen/confirm/test")
    if "parent_id" not in row or not str(row["parent_id"]).strip():
        raise ValueError("cached training requires explicit source parent_id for split audit")
    x, q, teacher = row["features"], row["question"], row["teacher"]
    if not isinstance(x, torch.Tensor) or x.ndim != 3 or q.ndim != 2 or teacher.ndim != 1:
        raise ValueError("cached features [S,N,D], question [M,D], teacher [N] required")
    if x.shape[1] != len(teacher) or x.shape[-1] != q.shape[-1] or len(q) < 1:
        raise ValueError("cached feature/question/teacher dimensions disagree")
    if not all(bool(torch.isfinite(t).all()) for t in (x, q, teacher)) or bool((teacher < 0).any()):
        raise ValueError("nonfinite cache or negative teacher")
    if "question_mask" in row:
        m = row["question_mask"]
        if m.dtype != torch.bool or m.shape != q.shape[:1] or not bool(m.any()):
            raise ValueError("question_mask must be nonempty bool [M]")
    if variant in ("alias_consensus", "reliable_teacher") and "alias_maps" in row:
        maps = row["alias_maps"]
        if maps.ndim != 2 or maps.shape[-1] != x.shape[1]:
            raise ValueError("alias_maps must be [A,N]")
    if variant == "reliable_teacher":
        reliability = float(row["reliability"])
        if not 0 <= reliability <= 1:
            raise ValueError("reliability must be finite scalar in [0,1]")
    if variant in ("budget_conditioned", "multibudget_shared_control"):
        labels = row["budget_teachers"]
        if not isinstance(labels, Mapping) or len(labels) < 2:
            raise ValueError("budget-conditioned training needs >=2 explicit budget targets")
        for budget, target in labels.items():
            if not 0 < int(budget) <= x.shape[1] or target.shape != teacher.shape:
                raise ValueError("invalid budget teacher")
    if variant == "active_labels" and row["independent_labels"] is not True:
        raise ValueError("active_labels requires an independently prepared fit/val labelled roster")


def _pad_questions(questions, masks, device):
    dimension = questions[0].shape[-1]
    length = max(len(q) for q in questions)
    padded = torch.zeros(len(questions), length, dimension, dtype=torch.float32, device=device)
    valid = torch.zeros(len(questions), length, dtype=torch.bool, device=device)
    for i, (q, m) in enumerate(zip(questions, masks)):
        if q.ndim != 2 or q.shape[-1] != dimension or m.shape != q.shape[:1] or m.dtype != torch.bool:
            raise ValueError("invalid variable-length question schema")
        padded[i, :len(q)] = q.to(device=device, dtype=torch.float32)
        valid[i, :len(q)] = m.to(device)
    return padded, valid


def _row_mask(row, key="question"):
    mask_key = {"question": "question_mask", "aug_question": "aug_question_mask",
                "question_content": "stem_mask", "contextual_question": "contextual_mask"}[key]
    return row.get(mask_key, torch.ones(len(row[key]), dtype=torch.bool))


def _cached_batch(rows, variant, device, budget, rng, validation=False):
    batch = {
        "features": torch.stack([row["features"].float() for row in rows]).to(device),
        "teacher": torch.stack([row["teacher"].float() for row in rows]).to(device),
        "groups": [str(row["group"]) for row in rows],
        "role": [row["role"] for row in rows],
    }
    batch["question"], batch["question_mask"] = _pad_questions(
        [row["question"] for row in rows], [_row_mask(row) for row in rows], device)
    if variant == "alias_consensus":
        # Alias counts can vary. Pool before batching to avoid inventing aliases.
        batch["teacher"] = torch.stack([alias_teacher(row["alias_maps"], row.get("alias_weights"))["utility"]
                                         for row in rows]).to(device)
    elif variant == "contrastive_margin":
        batch["contrastive_teacher"] = torch.stack([r["contrastive"].float() for r in rows]).to(device)
    elif variant == "visual_words":
        batch["visual_teacher"] = torch.stack([r["visual_words"].float() for r in rows]).to(device)
    elif variant == "reliable_teacher":
        # Cached reliability has independent teacher validation provenance. This
        # path does not fabricate correctness from agreement of aliases.
        batch["cached_reliability"] = torch.tensor([float(r["reliability"]) for r in rows], device=device)
    elif variant == "frozen_context":
        batch["contextual_question"], batch["question_mask"] = _pad_questions(
            [r["contextual_question"] for r in rows], [_row_mask(r, "contextual_question") for r in rows], device)
    elif variant == "role_options":
        batch["stem"], batch["stem_mask"] = _pad_questions(
            [r["question_content"] for r in rows], [_row_mask(r, "question_content") for r in rows], device)
        option_count = max(r["option_embeddings"].shape[0] for r in rows)
        option_length = max(r["option_embeddings"].shape[1] for r in rows)
        dimension = rows[0]["features"].shape[-1]
        options = torch.zeros(len(rows), option_count, option_length, dimension, device=device)
        masks = torch.zeros(len(rows), option_count, option_length, dtype=torch.bool, device=device)
        for i, row in enumerate(rows):
            o, l, d = row["option_embeddings"].shape
            if d != dimension or row["option_mask"].shape != (o, l):
                raise ValueError("option embedding/mask schema mismatch")
            options[i, :o, :l] = row["option_embeddings"].to(device=device, dtype=torch.float32)
            masks[i, :o, :l] = row["option_mask"].to(device)
        batch["options"], batch["option_mask"] = options, masks
    elif variant in ("equivariant", "irrelevant_consistency", "prompt_consistency"):
        batch["changed_features"] = torch.stack([r.get("aug_features", r["features"]).float() for r in rows]).to(device)
        question_rows = [{**r, "aug_question": r.get("aug_question", r["question"])} for r in rows]
        batch["changed_question"], batch["changed_question_mask"] = _pad_questions(
            [r["aug_question"] for r in question_rows], [_row_mask(r, "aug_question") for r in question_rows], device)
        if variant == "irrelevant_consistency":
            batch["unchanged_mask"] = torch.stack([r["unchanged_mask"] for r in rows]).to(device)
        if all("correspondence" in r for r in rows):
            batch["correspondence"] = torch.stack([r["correspondence"] for r in rows]).to(device)
    elif variant in ("budget_conditioned", "multibudget_shared_control"):
        selected_budgets, teachers = [], []
        for row in rows:
            candidates = sorted(int(key) for key in row["budget_teachers"])
            # Validation averages each budget separately in the caller. A
            # deterministic forced_budget prevents checkpoint-selection noise.
            selected = budget if validation else candidates[rng.randrange(len(candidates))]
            if selected not in candidates:
                raise ValueError("validation budget missing from target map")
            source = row["budget_teachers"]
            teachers.append(source.get(str(selected), source.get(selected)).float())
            selected_budgets.append(selected)
        batch["budget"] = torch.tensor(selected_budgets, device=device)
        batch["teacher"] = torch.stack(teachers).to(device)
    return batch


def _cached_objective(model, batch, variant, config):
    if variant == "multibudget_shared_control":
        output = forward_student(model, batch)
        targets = _hard_membership(batch["teacher"], batch["budget"])
        losses = membership_loss(output["scores"], targets)
        return losses.mean(), {"membership_loss": float(losses.detach().mean())}
    if variant == "alias_consensus":
        # Already pooled per row, preserving variable alias counts.
        output = forward_student(model, batch)
        targets = _hard_membership(batch["teacher"], config.budget)
        losses = membership_loss(output["scores"], targets)
        return losses.mean(), {"membership_loss": float(losses.detach().mean())}
    if variant == "reliable_teacher":
        output = forward_student(model, batch)
        targets = _hard_membership(batch["teacher"], config.budget)
        weights = config.reliability_floor + (1 - config.reliability_floor) * batch["cached_reliability"]
        losses = membership_loss(output["scores"], targets, weights)
        return losses.mean(), {"membership_loss": float(losses.detach().mean())}
    return student_objective(model, batch, config)


@torch.inference_mode(False)
@torch.enable_grad()
def train_cached_variant(cache_rows, variant: str, base_model_factory=None,
                         *, seed: int = 11, steps: int = 900, batch_size: int = 4,
                         budget: int = 256, device: str = "cpu", lr: float = 3e-4,
                         weight_decay: float = 1e-4, validation_every: int = 100,
                         model_config: Mapping | None = None,
                         consistency_weight: float = 0.2, worst_group_weight: float = 0.0,
                         soft_temperature: float = 0.05, cache_size: int = 8):
    """Train one seed of a cached arm and select ONLY by complete validation loss.

    ``cache_rows`` is a sequence of row mappings, pt Paths, or {path,role,...}
    entries. All supplied rows must be fit/val. Each row has frozen
    features[S,N,D], question[M,D], nonnegative teacher[N], role, group, and
    explicit source parent_id for overlap checks. Variant-specific fields are
    documented in _required_row_fields; missing fields fail before optimization.

    Returns a CPU selected checkpoint plus history/provenance. The caller runs
    every preregistered seed and performs held-out QA; no best-seed selection is
    implemented. 900 updates do not imply downstream QA effectiveness.
    """
    requested_variant = variant
    variant = VARIANT_ALIASES.get(variant, variant)
    if variant not in VARIANT_IDEAS:
        raise ValueError(f"unknown cached variant: {variant}")
    if steps < 1 or batch_size < 1 or validation_every < 1 or lr <= 0 or cache_size < 1:
        raise ValueError("positive steps/batch_size/validation_every/lr/cache_size required")
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)
    cached = _CachedRows(cache_rows, cache_size)
    if not len(cached):
        raise ValueError("empty cached roster")
    roster, parents, identities = {"fit": [], "val": []}, {"fit": set(), "val": set()}, set()
    dimensions, contextual_dim = None, None
    for index in range(len(cached)):
        row = cached[index]
        _validate_cached_row(row, variant)
        shape = tuple(row["features"].shape)
        if dimensions is None:
            dimensions = shape
        if dimensions != shape:
            raise ValueError("visual cache dimensions vary; use one native input budget per trainer")
        identity = row.get("item_id", row.get("question_id", index))
        if identity in identities:
            raise ValueError("duplicate training/validation item identity")
        identities.add(identity)
        parent = str(row["parent_id"])
        parents[row["role"]].add(parent)
        roster[row["role"]].append(index)
        if variant == "frozen_context":
            dim = row["contextual_question"].shape[-1]
            if contextual_dim is not None and contextual_dim != dim:
                raise ValueError("contextual encoder dimensions disagree")
            contextual_dim = dim
    if not all(roster.values()) or parents["fit"] & parents["val"]:
        raise ValueError("fit and val must be nonempty and source-parent disjoint")
    streams, n, dimension = dimensions
    if not 0 < budget <= n:
        raise ValueError("training budget outside native token count")
    maximum_question = max(len(cached[i][field]) for i in range(len(cached))
                           for field in ("question", "aug_question", "contextual_question", "question_content")
                           if field in cached[i])
    cfg = dict(feature_dim=dimension, streams=streams, hidden_dim=64, num_heads=4,
               query_layers=1, mode_heads=1, ordered=False, dropout=0.0,
               max_question_tokens=max(256, maximum_question))
    if model_config:
        cfg.update(model_config)
    base = base_model_factory() if base_model_factory is not None else PruningScorer(cfg)
    if not isinstance(base, PruningScorer):
        raise ValueError("base_model_factory must return a PruningScorer")
    cfg = dict(base.config)
    idea = VARIANT_IDEAS[variant]
    if idea == 15:
        model = ContextualQuestionScorer(base, contextual_dim)
    elif idea == 18:
        model = BudgetConditionalScorer(base)
    elif idea == 16:
        model = RoleQuestionScorer(cfg)
        model.load_state_dict(base.state_dict(), strict=False)
    else:
        model = base
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_config = StudentLossConfig(idea=idea, budget=budget,
        consistency_weight=consistency_weight, worst_group_weight=worst_group_weight,
        soft_temperature=soft_temperature)
    fit_indices = roster["fit"]
    if variant == "balanced_groups":
        local_order = list(group_balanced_sampler([str(cached[i]["group"]) for i in fit_indices],
                                                  steps * batch_size, seed))
        exposure = [fit_indices[i] for i in local_order]
    else:
        exposure = [fit_indices[rng.randrange(len(fit_indices))] for _ in range(steps * batch_size)]
    train_history, validation_history = [], []
    selected, selected_step, best = None, None, float("inf")

    def validate():
        model.eval()
        losses = []
        with torch.no_grad():
            for index in roster["val"]:
                row = cached[index]
                budgets = sorted(int(key) for key in row["budget_teachers"]) if variant in (
                    "budget_conditioned", "multibudget_shared_control") else [budget]
                terms = []
                for val_budget in budgets:
                    batch = _cached_batch([row], variant, device, val_budget, rng, validation=True)
                    value, _ = _cached_objective(model, batch, variant, loss_config)
                    terms.append(float(value))
                losses.append(sum(terms) / len(terms))
        if variant == "balanced_groups":
            return float(grouped_loss(torch.tensor(losses),
                         [str(cached[i]["group"]) for i in roster["val"]], worst_group_weight))
        return sum(losses) / len(losses)

    initial = validate()
    validation_history.append({"step": 0, "loss": initial})
    for step in range(1, steps + 1):
        chosen = exposure[(step - 1) * batch_size:step * batch_size]
        batch = _cached_batch([cached[i] for i in chosen], variant, device, budget, rng)
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, diagnostics = _cached_objective(model, batch, variant, loss_config)
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"nonfinite loss at update {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        train_history.append({"step": step, "loss": float(loss.detach()),
                              "gradient_norm": float(norm), **diagnostics})
        if step % validation_every == 0 or step == steps:
            current = validate()
            validation_history.append({"step": step, "loss": current})
            if current < best:  # earliest exact tie, no test-based seed choice
                best, selected_step = current, step
                selected = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    return {"format_version": 1, "kind": "selected_idea_student", "variant": requested_variant,
            "canonical_variant": variant,
            "idea": idea, "seed": seed, "config": cfg,
            "wrapper_config": {"contextual_dim": contextual_dim} if idea == 15 else {},
            "state_dict": selected, "selected_step": selected_step, "validation_loss": best,
            "train_history": train_history, "validation_history": validation_history,
            "metadata": {"selection": "validation_loss_earliest_tie_all_seeds_required",
                "steps": steps, "batch_size": batch_size, "fit_exposures": steps * batch_size,
                "fit_rows": len(roster["fit"]), "val_rows": len(roster["val"]),
                "parent_overlap": 0, "target_budget": budget,
                "matched_control": "trainfullbag", "objective": "membership_bce",
                "teacher_cost_included_in_training_time": False,
                "method_effectiveness": "unmeasured_requires_heldout_QA_and_timing"}}


def load_trained_student(checkpoint, device="cpu"):
    """Rebuild selected arm without reading teachers, answers, or candidate banks."""
    if isinstance(checkpoint, (str, Path)):
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("kind") != "selected_idea_student":
        raise ValueError("expected selected_idea_student checkpoint")
    model = make_student(checkpoint["config"], checkpoint["idea"],
                         checkpoint.get("wrapper_config", {}).get("contextual_dim"))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), deepcopy(checkpoint["metadata"])
