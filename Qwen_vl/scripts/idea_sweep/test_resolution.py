"""CPU checks of budgets, sampling geometry, evidence gates and trainability."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

from .resolution import (
    DetailRiskHead, IdentityAdapter, TinyEvidenceResizer, choose_grid,
    coordinate_consistency_loss, detail_loss_features, discernibility_gated_kd,
    evidence_pixel_loss, monotone_coordinates, transform_image, transform_points,
)


class ResolutionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (240, 80), "white")
        ImageDraw.Draw(self.image).rectangle((40, 20, 80, 60), fill="black")

    def test_exact_rectangles_are_real_factorizations(self):
        for width, height, budget in [(240, 80, 256), (80, 240, 256), (9, 6, 252), (2, 1, 257)]:
            rows, cols = choose_grid(width, height, budget)
            self.assertEqual(rows * cols, budget)
            if width > height:
                self.assertGreaterEqual(cols, rows)

    def test_inexact_budget_never_silently_rounds_up(self):
        for budget in [64, 127, 252, 256]:
            rows, cols = choose_grid(2100, 1200, budget, exact=False)
            self.assertLessEqual(rows * cols, budget)
        image, meta = transform_image(self.image, "rectangular", budget=252, grid=(9, 28))
        self.assertEqual(meta["actual_input_tokens"], 252)
        self.assertEqual(image.size, (896, 288))
        with self.assertRaises(ValueError):
            transform_image(self.image, "rectangular", budget=256, grid=(12, 21))

    def test_single_resize_preserves_landmark_geometry(self):
        image, meta = transform_image(self.image, "once", budget=64)
        self.assertEqual(image.size, (256, 256))
        self.assertEqual(meta["resampling_count"], 1)
        black = np.asarray(image).mean(-1) < 40
        ys, xs = np.where(black)
        # Square landmark stays square after fitting the wide original.
        self.assertLess(abs((xs.max() - xs.min()) - (ys.max() - ys.min())), 2)
        self.assertGreater(meta["padding_fraction"], .6)
        centre = transform_points(np.array([[60, 40]]), meta["source_to_output"])[0]
        self.assertLess(abs(centre[0] - xs.mean()), 2)
        self.assertLess(abs(centre[1] - ys.mean()), 2)

    def test_rectangle_recovers_padding_at_same_budget(self):
        _, square = transform_image(self.image, "once")
        _, rectangular = transform_image(self.image, "rectangular")
        self.assertEqual(square["actual_input_tokens"], rectangular["actual_input_tokens"])
        self.assertLess(rectangular["padding_fraction"], square["padding_fraction"])

    def test_single_resize_kernel_is_explicit_for_fair_attribution(self):
        checker = Image.fromarray(np.tile((np.arange(1024) % 3 * 120).astype(np.uint8), (64, 1))).convert("RGB")
        bicubic, bic_meta = transform_image(checker, "once_bicubic", budget=4)
        lanczos, lan_meta = transform_image(checker, "once", budget=4, interpolation="lanczos")
        _, rect_meta = transform_image(checker, "rectangular", budget=4, interpolation="bicubic")
        self.assertEqual(bic_meta["interpolation"], "PIL_BICUBIC")
        self.assertEqual(rect_meta["interpolation"], "PIL_BICUBIC")
        self.assertEqual(lan_meta["interpolation"], "PIL_LANCZOS")
        self.assertFalse(np.array_equal(np.asarray(bicubic), np.asarray(lanczos)))
        with self.assertRaises(ValueError):
            transform_image(checker, "once", interpolation="auto")

    def test_shift_updates_coordinates_and_reports_clipping(self):
        original, meta0 = transform_image(self.image, "once", budget=64)
        shifted, meta1 = transform_image(self.image, "shift", budget=64, shift=(5, 7))
        point = np.array([[60., 40.]])
        before = transform_points(point, meta0["source_to_output"])
        after = transform_points(point, meta1["source_to_output"])
        np.testing.assert_allclose(after - before, [[5, 7]])
        np.testing.assert_array_equal(np.asarray(original)[90:150, 40:85], np.asarray(shifted)[97:157, 45:90])
        self.assertTrue(meta1["source_clipped"])

    def test_intermediate_budget_is_not_reported_as_final_selection(self):
        image, meta = transform_image(self.image, "intermediate", budget=576)
        self.assertEqual(image.size, (768, 768))
        self.assertEqual(meta["actual_input_tokens"], 576)
        self.assertNotIn("actual_retained_tokens", meta)
        with self.assertRaises(ValueError):
            transform_image(self.image, "once", budget=252)

    def test_invalid_inputs_fail_early(self):
        for dimensions in [(0, 2, 256), (1, 1, -2), (2, 2, True)]:
            with self.assertRaises(ValueError):
                choose_grid(*dimensions)
        with self.assertRaises(ValueError):
            transform_image(self.image, "unknown")
        with self.assertRaises(ValueError):
            transform_image(self.image, "learned")


class MonotoneSamplingTests(unittest.TestCase):
    def test_uniform_density_has_correct_pixel_centres(self):
        actual = monotone_coordinates(np.ones(13), 19)
        np.testing.assert_allclose(actual, (np.arange(19) + .5) / 19, atol=1e-12)
        np.testing.assert_allclose(monotone_coordinates(np.zeros(13), 19), actual)

    def test_density_increases_samples_without_reversing_order(self):
        density = np.zeros(100)
        density[30:40] = 1
        x = monotone_coordinates(density, 1000, strength=100, max_density_ratio=3)
        self.assertTrue(np.all(np.diff(x) > 0))
        self.assertTrue(np.all((x > 0) & (x < 1)))
        self.assertGreater(((x >= .3) & (x < .4)).sum(), 200)
        # Density floor prevents arbitrary collapse outside the feature.
        self.assertLess(np.diff(x).max() / np.diff(x).min(), 3.01)

    def test_constant_image_remains_constant_under_nonuniform_map(self):
        image = Image.new("RGB", (103, 47), (91, 117, 203))
        density = (np.arange(47) % 9, np.arange(103) % 13)
        output, metadata = transform_image(image, "monotone", budget=64, density=density)
        np.testing.assert_array_equal(np.asarray(output), np.broadcast_to([91, 117, 203], (output.height, output.width, 3)))
        self.assertTrue(np.all(np.diff(metadata["sampling_x"]) > 0))
        self.assertTrue(np.all(np.diff(metadata["sampling_y"]) > 0))

    def test_uniform_same_resolution_is_identity(self):
        rng = np.random.default_rng(12)
        source = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        output, _ = transform_image(Image.fromarray(source), "monotone", budget=4,
                                    density=(np.zeros(64), np.zeros(64)))
        np.testing.assert_array_equal(np.asarray(output), source)

    def test_nonfinite_or_wrong_size_density_rejected(self):
        with self.assertRaises(ValueError):
            monotone_coordinates(np.array([1, np.nan]), 10)
        with self.assertRaises(ValueError):
            monotone_coordinates(np.array([-1, 1]), 10)
        with self.assertRaises(ValueError):
            transform_image(Image.new("RGB", (32, 32)), "monotone", density=(np.ones(12), np.ones(32)))


class CoordinateAndDetailTests(unittest.TestCase):
    def test_identity_map_and_known_translation_align(self):
        source = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        identity = coordinate_consistency_loss(source, source, torch.eye(3), (128, 128))
        self.assertEqual(identity["loss"].item(), 0)
        target = torch.zeros_like(source)
        target[:, :, 1:] = source[:, :, :-1]
        matrix = torch.tensor([[1., 0, 32], [0, 1, 0], [0, 0, 1]])
        aligned = coordinate_consistency_loss(source, target, matrix, (128, 128))
        self.assertEqual(aligned["loss"].item(), 0)
        self.assertEqual(aligned["valid_mask"].sum().item(), 12)
        self.assertFalse(aligned["valid_mask"][:, :, -1].any())

    def test_coordinate_loss_uses_independent_mask_and_gradients(self):
        reference = torch.zeros(1, 4, 4)
        transformed = torch.ones(1, 4, 4, requires_grad=True)
        mask = torch.zeros(1, 4, 4, dtype=torch.bool)
        mask[:, 1, 2] = True
        loss = coordinate_consistency_loss(reference, transformed, torch.eye(3), (128, 128), evidence_mask=mask)["loss"]
        loss.backward()
        self.assertEqual(transformed.grad.count_nonzero().item(), 1)
        self.assertGreater(transformed.grad[0, 1, 2].item(), 0)

    def test_detail_map_distinguishes_blank_and_lost_high_frequency(self):
        blank = detail_loss_features(Image.new("RGB", (128, 128), "white"), budget=1)
        pattern = np.tile((np.arange(128) % 2 * 255).astype(np.uint8), (128, 1))
        detail = detail_loss_features(Image.fromarray(pattern).convert("RGB"), budget=1)
        self.assertEqual(blank["features"]["residual_mean"], 0)
        self.assertGreater(detail["features"]["residual_mean"], .4)
        self.assertEqual(detail["residual_grid"].shape, (16, 16))
        self.assertEqual(detail["label_source"], "none_proxy_only")
        self.assertNotIn("discernible", detail["features"])

    def test_external_evidence_mask_is_validated(self):
        image = Image.new("RGB", (32, 32))
        with self.assertRaises(ValueError):
            detail_loss_features(image, evidence_mask=np.ones((32, 32)))
        value = detail_loss_features(image, evidence_mask=np.ones((32, 32), dtype=bool))
        self.assertEqual(value["features"]["evidence_residual_mean"], 0)


class TrainingComponentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_resizer_starts_at_known_baseline_and_receives_image_gradient(self):
        model = TinyEvidenceResizer(hidden=4)
        pixels = torch.rand(2, 3, 17, 19, requires_grad=True)
        out = model(pixels, (8, 8))
        baseline = F.interpolate(pixels, (8, 8), mode="bilinear", align_corners=False, antialias=True)
        self.assertTrue(torch.equal(out, baseline))
        out.square().mean().backward()
        self.assertGreater(pixels.grad.abs().sum().item(), 0)
        self.assertGreater(model.prefilter[-1].weight.grad.abs().sum().item(), 0)

    def test_resizer_can_fit_independently_given_evidence_target(self):
        model = TinyEvidenceResizer(hidden=4, correction_scale=.3)
        optimizer = torch.optim.Adam(model.parameters(), lr=.03)
        pixels = torch.full((1, 3, 16, 16), .5)
        mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
        mask[:, :, 2:6, 2:6] = True
        target = torch.full((1, 3, 8, 8), .65)
        baseline = torch.full_like(target, .5)
        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            loss = evidence_pixel_loss(model(pixels, (8, 8)), target, mask, baseline=baseline)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0] * .5)
        self.assertTrue(all(np.isfinite(losses)))

    def test_learned_image_transform_has_actual_native_budget(self):
        image = Image.new("RGB", (71, 53), (100, 120, 180))
        result, meta = transform_image(image, "learned", budget=4, resizer=TinyEvidenceResizer(4))
        self.assertEqual(result.size, (64, 64))
        self.assertEqual(meta["actual_input_tokens"], 4)
        self.assertTrue(meta["trained_weights_required"])

    def test_adapter_is_exact_identity_and_can_learn(self):
        adapter = IdentityAdapter(8, 3)
        features = torch.randn(2, 4, 8)
        self.assertTrue(torch.equal(adapter(features), features))
        (adapter(features) - features - 1).square().mean().backward()
        self.assertGreater(adapter.up.weight.grad.abs().sum().item(), 0)

    def test_independent_gate_blocks_unreadable_and_teacher_gradients(self):
        student = torch.randn(2, 3, 5, requires_grad=True)
        teacher = torch.randn(2, 3, 5, requires_grad=True)
        result = discernibility_gated_kd(student, teacher, torch.tensor([True, False]),
                                          labels=torch.tensor([[1, 2, 3], [2, 3, 4]]))
        result["loss"].backward()
        self.assertGreater(student.grad[0].abs().sum().item(), 0)
        self.assertEqual(student.grad[1].abs().sum().item(), 0)
        self.assertIsNone(teacher.grad)
        self.assertEqual(result["discernible_tokens"].item(), 3)

    def test_all_unreadable_is_zero_confident_loss_and_accepts_soft_ambiguity(self):
        student = torch.tensor([[4., 0.]], requires_grad=True)
        teacher = torch.tensor([[20., -20.]])
        mask = torch.tensor([False])
        no_confident = discernibility_gated_kd(student, teacher, mask, labels=torch.tensor([0]))
        self.assertEqual(no_confident["loss"].item(), 0)
        no_confident["loss"].backward()
        self.assertEqual(student.grad.abs().sum().item(), 0)
        student.grad.zero_()
        ambiguity = discernibility_gated_kd(student, teacher, mask, ambiguous_targets=torch.tensor([[.5, .5]]))
        ambiguity["loss"].backward()
        self.assertGreater(student.grad[0, 0].item(), 0)
        self.assertLess(student.grad[0, 1].item(), 0)

    def test_padding_tokens_and_ignored_labels_cannot_create_gradients(self):
        student = torch.randn(1, 3, 4, requires_grad=True)
        result = discernibility_gated_kd(student, torch.zeros_like(student), torch.tensor([True]),
                                          labels=torch.tensor([[1, -100, 2]]),
                                          token_mask=torch.tensor([[True, True, False]]))
        result["loss"].backward()
        self.assertEqual(student.grad[0, 1:].abs().sum().item(), 0)
        self.assertEqual(result["discernible_tokens"].item(), 1)

    def test_proxy_numeric_labels_cannot_replace_independent_boolean_gate(self):
        with self.assertRaises(ValueError):
            discernibility_gated_kd(torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor([.9, .1]))
        with self.assertRaises(ValueError):
            discernibility_gated_kd(torch.zeros(2, 3), torch.zeros(2, 3), torch.tensor([False, False]),
                                     ambiguous_targets=torch.ones(2, 3))

    def test_risk_head_requires_independent_labels_and_uses_question(self):
        head = DetailRiskHead(5, 7, hidden=4)
        features = torch.rand(3, 5)
        question = torch.rand(3, 7, requires_grad=True)
        logits = head(features, question)
        loss = head.loss(logits, torch.tensor([True, False, True]))
        loss.backward()
        self.assertGreater(question.grad.abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            head.loss(logits, torch.ones(3))


if __name__ == "__main__":
    unittest.main()
