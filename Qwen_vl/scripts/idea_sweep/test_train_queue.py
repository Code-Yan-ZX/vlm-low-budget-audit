"""CPU toy pipeline checks: durable execution and audit boundaries, not QA evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import torch

from scripts.idea_sweep.train_queue import train_all, evaluate_trained
from scripts.idea_sweep.storage import Store


torch.set_num_threads(1)
CONFIG = dict(feature_dim=8, streams=4, hidden_dim=8, num_heads=2,
              query_layers=1, mode_heads=1, ordered=False, dropout=0.)


def cache_fixture(run):
    torch.manual_seed(29)
    (run / "cache").mkdir()
    entries = []
    for index in range(5):
        x = torch.randn(4, 12, 8)
        q = torch.randn(3 + index % 2, 8)
        row = dict(features=x, question=q, teacher=torch.rand(12),
            role="fit" if index < 4 else "val", item_id=f"item{index}", parent_id=f"parent{index}",
            dataset="toy", group="text" if index % 2 else "diagram",
            alias_maps=torch.rand(2, 12), reliability=.8, independent_labels=True,
            budget_teachers={"2": torch.rand(12), "4": torch.rand(12)},
            variant_inputs={"equivariant": {"aug_features": x + .1,
                "correspondence": torch.arange(12), "eligible": index != 3}})
        destination = run / "cache" / f"item{index}.pt"
        torch.save(row, destination)
        entries.append(dict(path=str(destination.relative_to(run)),
            sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
            role=row["role"], item_id=row["item_id"], parent_id=row["parent_id"], dataset="toy"))
    (run / "cache/index.json").write_text(json.dumps({"rows": entries, "complete": True}))
    return entries


class QueueTests(unittest.TestCase):
    def test_missing_cache_and_missing_teacher_are_pending_not_trained(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            pending = train_all(run, "cpu", 1, (11, 23), variants=("contrastive_teacher",), budget=4,
                                model_config=CONFIG)
            self.assertEqual(pending["counts"], {"pending_input": 2})
            cache_fixture(run)
            pending = train_all(run, "cpu", 1, (11, 23), variants=("contrastive_teacher",), budget=4,
                                model_config=CONFIG)
            self.assertEqual(pending["counts"], {"pending_input": 2})
            self.assertIn("contrastive", next(iter(pending["jobs"].values()))["reason"])
            self.assertFalse((run / "checkpoints").exists())

    def test_all_seeds_saved_and_resume_does_not_retrain_completed_jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            kwargs = dict(variants=("trainfullbag", "soft_boundary"), budget=4,
                          batch_size=2, validation_every=1, model_config=CONFIG)
            result = train_all(run, "cpu", 2, (11, 23), **kwargs)
            self.assertEqual(result["counts"], {"trained": 4})
            hashes = {key: row["checkpoint_sha256"] for key, row in result["jobs"].items()}
            self.assertEqual(len(set(hashes.values())), 4)
            with patch("scripts.idea_sweep.train_queue.train_cached_variant", side_effect=AssertionError("retrained")):
                resumed = train_all(run, "cpu", 2, (11, 23), **kwargs)
            self.assertEqual(hashes, {key: row["checkpoint_sha256"] for key, row in resumed["jobs"].items()})
            with self.assertRaisesRegex(ValueError, "checkpoint/config changed"):
                train_all(run, "cpu", 3, (11, 23), **kwargs)

    def test_consistency_view_and_control_use_identical_eligible_subset(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            result = train_all(run, "cpu", 1, (11,), variants=("equivariant",), budget=4,
                               batch_size=2, validation_every=1, model_config=CONFIG)
            self.assertEqual(result["counts"], {"trained": 2})
            active = result["jobs"]["equivariant__seed_11"]
            control = result["jobs"]["equivariant_subset_control__seed_11"]
            self.assertEqual(active["roster"], control["roster"])
            self.assertEqual(active["metadata"]["fit_rows"], 3)
            self.assertEqual(active["metadata"]["fit_exposures"], control["metadata"]["fit_exposures"])
            self.assertTrue(all(row["variant_view"] == "equivariant" for row in active["roster"]))

    def test_budget_variant_has_matching_shared_ranking_control(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            result = train_all(run, "cpu", 1, (11,), variants=("budget_conditioned",), budget=4,
                               batch_size=2, validation_every=1, model_config=CONFIG)
            self.assertEqual(result["counts"], {"trained": 2})
            conditioned = result["jobs"]["budget_conditioned__seed_11"]
            control = result["jobs"]["multibudget_shared_control__seed_11"]
            self.assertEqual(conditioned["roster"], control["roster"])
            self.assertEqual(conditioned["matched_control"], "multibudget_shared_control")

    def test_contrastive_real_label_subset_has_exact_matched_control(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); entries = cache_fixture(run)
            for index in (0, 2, 4):
                payload = torch.load(run / entries[index]["path"], weights_only=True)
                payload["contrastive"] = torch.rand(12)
                torch.save(payload, run / entries[index]["path"])
                entries[index]["sha256"] = hashlib.sha256((run / entries[index]["path"]).read_bytes()).hexdigest()
            (run / "cache/index.json").write_text(json.dumps({"rows": entries, "complete": True}))
            result = train_all(run, "cpu", 1, (11,), variants=("contrastive_teacher",), budget=4,
                               batch_size=2, validation_every=1, model_config=CONFIG)
            self.assertEqual(result["counts"], {"trained": 2})
            active = result["jobs"]["contrastive_teacher__seed_11"]
            control = result["jobs"]["contrastive_subset_control__seed_11"]
            self.assertEqual(active["roster"], control["roster"])
            self.assertEqual(active["subset_audit"]["eligible_fit"], 2)
            self.assertEqual(len(active["subset_audit"]["excluded"]), 2)
            self.assertIn("not independently human verified", active["subset_audit"]["label_scope"])

    def test_random_reliability_control_preserves_distribution_and_val_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); entries = cache_fixture(run)
            for index, entry in enumerate(entries):
                payload = torch.load(run / entry["path"], weights_only=True)
                payload["reliability"] = index / 5
                torch.save(payload, run / entry["path"])
                entry["sha256"] = hashlib.sha256((run / entry["path"]).read_bytes()).hexdigest()
            (run / "cache/index.json").write_text(json.dumps({"rows": entries, "complete": True}))
            result = train_all(run, "cpu", 1, (11,), variants=("reliable_teacher",), budget=4,
                               batch_size=2, validation_every=1, model_config=CONFIG)
            self.assertEqual(result["counts"], {"trained": 2})
            control = result["jobs"]["reliability_random_control__seed_11"]
            actual = [row["field_overrides"]["reliability"] for row in control["roster"] if row["role"] == "fit"]
            self.assertEqual(sorted(actual), [0., .2, .4, .6])
            self.assertTrue(all("field_overrides" not in row for row in control["roster"] if row["role"] == "val"))

    def test_active_labels_require_matched_different_fit_rosters(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            (run / "cache/active_rosters.json").write_text(json.dumps(dict(
                random_fit=["item0", "item1"], active_fit=["item2", "item3"],
                val=["item4"], selection={"method": "toy_input_disagreement"})))
            result = train_all(run, "cpu", 1, (11,), variants=("active_teacher",), budget=4,
                               batch_size=2, validation_every=1, model_config=CONFIG)
            self.assertEqual(result["counts"], {"trained": 2})
            active = result["jobs"]["active_teacher__seed_11"]
            control = result["jobs"]["active_random_control__seed_11"]
            self.assertEqual(active["metadata"]["fit_rows"], control["metadata"]["fit_rows"])
            self.assertNotEqual(active["roster"], control["roster"])
            self.assertEqual([r for r in active["roster"] if r["role"] == "val"],
                             [r for r in control["roster"] if r["role"] == "val"])

    def test_cached_screen_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); entries = cache_fixture(run)
            payload = torch.load(run / entries[0]["path"], weights_only=True)
            payload["role"] = "screen"
            torch.save(payload, run / entries[0]["path"])
            entries[0]["role"] = "screen"
            entries[0]["sha256"] = hashlib.sha256((run / entries[0]["path"]).read_bytes()).hexdigest()
            (run / "cache/index.json").write_text(json.dumps({"rows": entries, "complete": True}))
            with self.assertRaisesRegex(ValueError, "rejects screen"):
                train_all(run, "cpu", 1, (11,), variants=("trainfullbag",), budget=4, model_config=CONFIG)

    def test_tampered_checkpoint_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            result = train_all(run, "cpu", 1, (11,), variants=("trainfullbag",), budget=4, model_config=CONFIG)
            checkpoint = Path(result["jobs"]["trainfullbag__seed_11"]["checkpoint"])
            with checkpoint.open("ab") as handle:
                handle.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "checkpoint/config changed"):
                train_all(run, "cpu", 1, (11,), variants=("trainfullbag",), budget=4, model_config=CONFIG)

    def test_toy_native_evaluation_strips_answers_and_resumes_every_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory); cache_fixture(run)
            train_all(run, "cpu", 1, (11, 23), variants=("trainfullbag",), budget=4, model_config=CONFIG)
            fake = ModuleType("scripts.idea_sweep.runtime")
            fields = {"dataset", "item_id", "image_path", "image_sha256", "question"}
            fake.public_item = lambda item: {key: item[key] for key in fields}
            fake.sync = lambda: None
            calls = []
            def prepare(engine, item):
                self.assertEqual(set(item), fields)
                calls.append(item)
                return dict(V=torch.randn(12, 8), DS=[torch.randn(12, 8) for _ in range(3)],
                    question_embeddings=torch.randn(3, 8), prep={"n_vis": 12})
            fake.prepare_context = prepare
            fake.generate = lambda engine, ctx, keep, cap, fixed: dict(text="ok", token_ids=[1] * cap,
                truncated=False, generation_ready_perf_counter=time.perf_counter(), actual_visual_count=len(keep))
            fake.score_item = lambda item, text: float(text == item["answers"][0])
            manifest = {"datasets": {"toy": {role: [dict(dataset="toy", item_id=role,
                image_path="public.png", image_sha256="sha", question="read", answers=["ok"], parent_id=role)]
                for role in ("screen", "confirm", "dev")}}}
            engine = SimpleNamespace(model=SimpleNamespace(device="cpu"))
            with patch.dict("sys.modules", {"scripts.idea_sweep.runtime": fake}):
                with patch("scripts.idea_sweep.runtime", fake, create=True):
                    result = evaluate_trained(engine, run, manifest, roles=("screen", "confirm"), budget=4, timing_blocks=1, timing_warmup=0)
                    self.assertEqual(result["status"], "complete")
                    self.assertEqual(len(calls), 8)
                    before = len(calls)
                    evaluate_trained(engine, run, manifest, budget=4, timing_blocks=1, timing_warmup=0)
                    self.assertEqual(len(calls), before)
                    self.assertIn("confirm", json.loads((run / "training/evaluation.json").read_text())["jobs"]["trainfullbag__seed_11"]["roles"])
            store = Store(run / "results.sqlite")
            try:
                self.assertEqual(store.count("screen"), 2)
                self.assertEqual(store.count("confirm"), 2)
                self.assertEqual(store.count("student_timing"), 4)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
