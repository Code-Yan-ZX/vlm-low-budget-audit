"""CPU correctness tests for mechanisms, not QA effectiveness experiments."""
from __future__ import annotations

import unittest

import torch

from scripts.paired_pruning.models import PruningScorer, select_keep
from scripts.idea_sweep.student import (BudgetConditionalScorer, ContextualQuestionScorer,
    RoleQuestionScorer, active_selection, alias_teacher, consistency_loss,
    contrastive_objective, gradient_teacher, group_balanced_sampler,
    grouped_loss, membership_loss, select_atomic_groups, select_connected_paths,
    select_negative_coverage, select_supported_fields, soft_membership,
    teacher_reliability, visual_answer_weights)
from scripts.idea_sweep.student_training import (StudentLossConfig, VARIANT_IDEAS, make_student,
    student_objective, train_step, train_cached_variant, load_trained_student)


torch.set_num_threads(1)


def fixture():
    torch.manual_seed(71)
    cfg = dict(feature_dim=8, streams=2, hidden_dim=8, num_heads=2,
               query_layers=1, mode_heads=1, ordered=False, dropout=0.0)
    return cfg, torch.randn(2, 2, 12, 8), torch.randn(2, 4, 8), torch.ones(2, 4, dtype=torch.bool)


class TeacherTests(unittest.TestCase):
    def test_alias_keeps_two_disjoint_legal_evidence_regions(self):
        maps = torch.tensor([[[10., 0, 0, 0], [0, 10., 0, 0]]])
        targets = alias_teacher(maps)
        self.assertGreater(float(targets["utility"][0, 0]), 0.4)
        self.assertGreater(float(targets["utility"][0, 1]), 0.4)
        self.assertEqual(float(targets["utility"][0, 2:].sum()), 0)
        torch.testing.assert_close(targets["utility"], alias_teacher(maps.flip(-2))["utility"])
        # Alias sequence likelihood scale must not set its evidence weight.
        torch.testing.assert_close(targets["utility"], alias_teacher(maps * torch.tensor([1., 100.])[None, :, None])["utility"])

    def test_masked_alias_contributes_no_alternative(self):
        out = alias_teacher(torch.tensor([[[1., 0], [0, 1.]]]), torch.tensor([[1., 0.]]))
        torch.testing.assert_close(out["utility"], torch.tensor([[1., 0.]]))

    def test_contrastive_gradient_highlights_disambiguating_evidence(self):
        # Token 0 supports both candidate answers equally; token 1 separates them.
        x = torch.ones(1, 1, 3, 1, requires_grad=True)
        correct = 2 * x[:, 0, 0, 0] + 3 * x[:, 0, 1, 0]
        wrong = (2 * x[:, 0, 0, 0] - x[:, 0, 1, 0])[:, None]
        objective = contrastive_objective(correct, wrong)
        teacher = gradient_teacher(objective, x)
        self.assertEqual(int(teacher.argmax(-1)), 1)
        self.assertEqual(float(teacher[0, 0]), 0)
        self.assertGreater(float(teacher[0, 1]), 0)

    def test_visual_answer_weights_find_reading_tokens_and_ignore_padding(self):
        full = torch.tensor([[0.1, 0.1, 0.1, 0.0]])
        masked = torch.tensor([[0.1, 3.1, 0.2, 900.]])
        weights = visual_answer_weights(full, masked, torch.tensor([[True, True, True, False]]))
        self.assertGreater(float(weights[0, 1]), float(weights[0, 0]) * 5)
        self.assertEqual(float(weights[0, 3]), 0)
        self.assertAlmostEqual(float(weights.sum()), 3, places=5)

    def test_reliability_keeps_hard_examples_but_downweights_wrong_teacher(self):
        maps = torch.tensor([[[5., 0, 0], [4., 0, 0]], [[5., 0, 0], [4., 0, 0]], [[5., 0, 0], [0., 4, 0]]])
        weights = teacher_reliability(maps, torch.tensor([1., 0., 1.]), 1)
        self.assertGreater(float(weights[0]), float(weights[1]))
        self.assertGreater(float(weights.min()), 0)
        torch.testing.assert_close(weights[1], weights[2])

    def test_soft_boundary_is_ambiguous_and_expected_budget_exact(self):
        target = soft_membership(torch.tensor([[10., 5., 5., 0.], [0., 0., 0., 0.]]), 2)
        self.assertGreater(float(target[0, 0]), 0.99)
        self.assertLess(float(target[0, 3]), 0.01)
        self.assertAlmostEqual(float(target[0, 1]), 0.5, places=4)
        torch.testing.assert_close(target.sum(-1), torch.tensor([2., 2.]), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(target[1], torch.full((4,), 0.5))

    def test_membership_gradient_promotes_evidence_and_demotes_distractors(self):
        logits = torch.zeros(1, 3, requires_grad=True)
        membership_loss(logits, torch.tensor([[1., 0., .5]])).sum().backward()
        self.assertLess(float(logits.grad[0, 0]), 0)
        self.assertGreater(float(logits.grad[0, 1]), 0)
        self.assertEqual(float(logits.grad[0, 2]), 0)


class InvarianceTests(unittest.TestCase):
    def test_irrelevant_edit_mask_prevents_spurious_penalty(self):
        original = torch.tensor([[2., -1., 5.]], requires_grad=True)
        changed = torch.tensor([[2., -1., -8.]], requires_grad=True)
        value = consistency_loss(original, changed, torch.tensor([[True, True, False]])).sum()
        self.assertEqual(float(value.detach()), 0)
        value.backward()
        self.assertEqual(float(changed.grad[0, 2]), 0)
        self.assertGreater(float(consistency_loss(original, changed).sum().detach()), 0)

    def test_translation_correspondence_preserves_evidence(self):
        original = torch.tensor([[3., -2., 1.]])
        changed = torch.tensor([[1., 3., -2.]])
        aligned = consistency_loss(original, changed, correspondence=torch.tensor([[1, 2, 0]]))
        self.assertEqual(float(aligned), 0)

    def test_frozen_context_encoder_has_no_gradient_and_projection_does(self):
        cfg, features, _, mask = fixture()
        model = ContextualQuestionScorer(PruningScorer(cfg), contextual_dim=10)
        context = torch.randn(2, 4, 10, requires_grad=True)
        model(features, context, mask)["scores"].sum().backward()
        self.assertIsNone(context.grad)
        self.assertGreater(float(model.projection.weight.grad.abs().sum()), 0)

    def test_option_reordering_and_empty_slots_do_not_change_evidence(self):
        cfg, features, stem, mask = fixture()
        model = RoleQuestionScorer(cfg).eval()
        options = torch.randn(2, 4, 3, 8)
        option_mask = torch.ones(2, 4, 3, dtype=torch.bool)
        option_mask[:, 3] = False
        first = model(features, stem, mask, options, option_mask)
        permutation = torch.tensor([2, 3, 0, 1])
        second = model(features, stem, mask, options[:, permutation], option_mask[:, permutation])
        torch.testing.assert_close(first["scores"], second["scores"], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(first["gate_logits"], second["gate_logits"], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(select_keep(first, 4), select_keep(second, 4))
        options[:, 3] = float("nan")
        third = model(features, stem, mask, options, option_mask)
        torch.testing.assert_close(first["scores"], third["scores"], atol=1e-6, rtol=1e-5)

    def test_native_vqa_uses_stem_without_inventing_options(self):
        cfg, features, stem, mask = fixture()
        model = RoleQuestionScorer(cfg).eval()
        output = model(features, stem, mask, torch.zeros(2, 0, 1, 8),
                       torch.zeros(2, 0, 1, dtype=torch.bool))
        self.assertEqual(output["scores"].shape, (2, 1, 12))
        self.assertTrue(bool(torch.isfinite(output["scores"]).all()))

    def test_budget_adapter_starts_identity_then_can_change_rank(self):
        cfg, features, question, mask = fixture()
        base = PruningScorer(cfg).eval()
        model = BudgetConditionalScorer(base, hidden_dim=4).eval()
        expected = base(features, question, mask)
        torch.testing.assert_close(model(features, question, mask, 3)["scores"], expected["scores"])
        # Construct a nonlinear token-budget interaction: opposite feature signs
        # respond on opposite sides of a budget threshold. A global bias cannot
        # reproduce this rank reversal.
        with torch.no_grad():
            for p in base.token_head.parameters():
                p.zero_()
            first, last = model.budget_rank[0], model.budget_rank[-1]
            first.weight.zero_(); first.bias.zero_(); last.weight.zero_(); last.bias.zero_()
            first.weight[0, 0] = 1; first.weight[0, -2] = 4; first.bias[0] = -2
            first.weight[1, 0] = -1; first.weight[1, -2] = -4; first.bias[1] = 2
            # GELU(x) and GELU(-x) with squared-like sum makes |feature+budget|
            # larger than values near zero, reversing the token preference.
            last.weight[0, 0] = 1; last.weight[0, 1] = 1
        features[:, :, 0] = 1
        features[:, :, 1] = -1
        small = model(features, question, mask, 1)["scores"]
        large = model(features, question, mask, 12)["scores"]
        self.assertLess(float(small[0, 0, 0].detach()), float(small[0, 0, 1].detach()))
        self.assertGreater(float(large[0, 0, 0].detach()), float(large[0, 0, 1].detach()))


class DataAndStructureTests(unittest.TestCase):
    def test_group_loss_does_not_let_large_easy_group_hide_small_hard_group(self):
        losses = torch.tensor([0., 0., 0., 0., 10.], requires_grad=True)
        groups = ["text"] * 4 + ["diagram"]
        value = grouped_loss(losses, groups)
        self.assertEqual(float(value.detach()), 5)
        value.backward()
        self.assertGreater(float(losses.grad[-1]), float(losses.grad[0]))
        sampled = list(group_balanced_sampler(groups, 10000, seed=11))
        rate = sum(index == 4 for index in sampled) / len(sampled)
        self.assertTrue(.46 < rate < .54)

    def test_active_selection_prefers_new_disagreement_and_preserves_diversity(self):
        scores = torch.tensor([[[9., 0, 0], [9., 0, 0]], [[9., 0, 0], [0, 9., 0]],
                               [[9., 0, 0], [0, 9., 0]], [[9., 0, 0], [9., 0, 0]]])
        embeddings = torch.tensor([[1., 0], [1., 0], [-1., 0], [0., 1]])
        chosen = active_selection(scores, embeddings, 2, 1, diversity_weight=.5, random_fraction=0)
        self.assertEqual(chosen.tolist(), [1, 2])

    def test_atomic_word_is_never_partially_kept(self):
        # Token 0 alone is tempting; token 1 completes the word. Independent
        # Top-K chooses 0+2. Atomic selection can only choose 0+1 or 2+3.
        scores = torch.tensor([10., 0., 9., 0.])
        selected = select_atomic_groups(scores, [[0, 1]], 2).tolist()
        self.assertEqual(selected, [0, 1])
        with self.assertRaisesRegex(ValueError, "infeasible"):
            select_atomic_groups(scores, [[0, 1], [2, 3]], 3)

    def test_field_value_is_kept_with_its_label(self):
        scores = torch.tensor([10., 0., 7., 0.])
        selected = select_supported_fields(scores, [{"value": [0], "support": [1]}], 2)
        self.assertEqual(selected.tolist(), [0, 1])

    def test_arrow_endpoints_require_connection_tokens(self):
        scores = torch.tensor([10., 0., 10., 2., 1.])
        selected = select_connected_paths(scores, [[0, 1, 2]], 3)
        self.assertEqual(selected.tolist(), [0, 1, 2])

    def test_negation_coverage_reserves_other_region_without_changing_k(self):
        scores = torch.tensor([10., 9., 8., 1.])
        regions = torch.tensor([0, 0, 0, 1])
        regular = select_negative_coverage(scores, regions, 2, False)
        broad = select_negative_coverage(scores, regions, 2, True)
        self.assertEqual(regular.tolist(), [0, 1])
        self.assertEqual(broad.tolist(), [0, 3])
        with self.assertRaises(ValueError):
            select_negative_coverage(scores, regions, 1, True)


class TrainingTests(unittest.TestCase):
    def _cache_rows(self):
        _, features, question, mask = fixture()
        rows = []
        for index in range(3):
            row = dict(features=features[0].clone(), question=question[0].clone(),
                teacher=torch.rand(12), role="fit" if index < 2 else "val",
                group="text" if index != 1 else "diagram", parent_id=f"parent{index}",
                alias_maps=torch.rand(2, 12), contrastive=torch.rand(12),
                visual_words=torch.rand(12), reliability=.5,
                contextual_question=torch.rand(4, 10), question_content=question[0, :2].clone(),
                option_embeddings=torch.rand(3, 2, 8), option_mask=torch.ones(3, 2, dtype=torch.bool),
                aug_question=question[0].clone() + .1, aug_features=features[0].clone() + .2,
                unchanged_mask=torch.ones(12, dtype=torch.bool),
                correspondence=torch.arange(12),
                budget_teachers={"2": torch.rand(12), "4": torch.rand(12)}, independent_labels=True)
            rows.append(row)
        return rows

    def test_all_cached_variants_update_and_rebuild_without_labels(self):
        cfg, features, question, mask = fixture()
        rows = self._cache_rows()
        for variant in VARIANT_IDEAS:
            with self.subTest(variant=variant):
                checkpoint = train_cached_variant(rows, variant, seed=23, steps=2,
                    batch_size=2, budget=4, validation_every=1, model_config=cfg)
                self.assertEqual(checkpoint["metadata"]["fit_exposures"], 4)
                self.assertEqual(len(checkpoint["validation_history"]), 3)
                self.assertIn(checkpoint["selected_step"], (1, 2))
                self.assertEqual(checkpoint["metadata"]["parent_overlap"], 0)
                rebuilt, metadata = load_trained_student(checkpoint)
                if variant == "role_options":
                    out = rebuilt(features, question[:, :2], mask[:, :2],
                        torch.randn(2, 3, 2, 8), torch.ones(2, 3, 2, dtype=torch.bool))
                elif variant == "frozen_context":
                    out = rebuilt(features, torch.randn(2, 4, 10), mask)
                elif variant == "budget_conditioned":
                    out = rebuilt(features, question, mask, 4)
                else:
                    out = rebuilt(features, question, mask)
                self.assertEqual(select_keep(out, 4).shape, (2, 4))

    def test_cache_training_rejects_eval_roles_overlap_and_missing_mechanism(self):
        cfg, _, _, _ = fixture()
        rows = self._cache_rows()
        rows[-1]["role"] = "confirm"
        with self.assertRaisesRegex(ValueError, "only fit/val"):
            train_cached_variant(rows, "trainfullbag", steps=1, budget=4, model_config=cfg)
        rows[-1]["role"] = "val"
        rows[-1]["parent_id"] = rows[0]["parent_id"]
        with self.assertRaisesRegex(ValueError, "parent disjoint"):
            train_cached_variant(rows, "trainfullbag", steps=1, budget=4, model_config=cfg)
        rows[-1]["parent_id"] = "independent"
        del rows[0]["aug_question"]
        with self.assertRaisesRegex(ValueError, "missing cache fields"):
            train_cached_variant(rows, "prompt_consistency", steps=1, budget=4, model_config=cfg)

    def test_cached_training_is_deterministic_and_selection_uses_validation(self):
        cfg, _, _, _ = fixture()
        rows = self._cache_rows()
        a = train_cached_variant(rows, "soft_boundary", seed=11, steps=3,
            batch_size=2, budget=4, validation_every=1, model_config=cfg)
        b = train_cached_variant(rows, "soft_boundary", seed=11, steps=3,
            batch_size=2, budget=4, validation_every=1, model_config=cfg)
        self.assertEqual(a["train_history"], b["train_history"])
        self.assertEqual(a["selected_step"], min(a["validation_history"][1:], key=lambda r: r["loss"])["step"])
        for key in a["state_dict"]:
            torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key], rtol=0, atol=0)

    def test_real_fit_update_changes_parameters_and_rejects_test_training(self):
        cfg, features, question, mask = fixture()
        model = make_student(cfg)
        batch = dict(features=features, question=question, question_mask=mask,
                     teacher=torch.rand(2, 12), role="fit")
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        before = model.token_head[-1].weight.detach().clone()
        diagnostics = train_step(model, optimizer, batch, StudentLossConfig(budget=4))
        self.assertGreater(diagnostics["gradient_norm"], 0)
        self.assertFalse(torch.equal(before, model.token_head[-1].weight))
        batch["role"] = "test"
        with self.assertRaisesRegex(ValueError, "fit-only"):
            train_step(model, optimizer, batch, StudentLossConfig(budget=4))

    def test_specialized_supervision_cannot_fall_back_to_baseline_silently(self):
        cfg, features, question, mask = fixture()
        batch = dict(features=features, question=question, question_mask=mask,
                     teacher=torch.rand(2, 12), role="fit")
        model = make_student(cfg)
        for idea in (9, 10, 11, 12, 14, 17):
            with self.subTest(idea=idea), self.assertRaises(KeyError):
                student_objective(model, batch, StudentLossConfig(idea=idea, budget=4))

    def test_anchored_edit_training_has_both_membership_and_consistency_gradients(self):
        cfg, features, question, mask = fixture()
        model = make_student(cfg)
        batch = dict(features=features, question=question, question_mask=mask,
            teacher=torch.rand(2, 12), role="fit", changed_features=features + .4,
            changed_question=question, changed_question_mask=mask,
            unchanged_mask=torch.ones(2, 12, dtype=torch.bool))
        loss, info = student_objective(model, batch, StudentLossConfig(idea=14, budget=4))
        self.assertGreater(info["membership_loss"], 0)
        self.assertGreater(info["consistency_loss"], 0)
        loss.backward()
        self.assertGreater(float(model.visual.weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
