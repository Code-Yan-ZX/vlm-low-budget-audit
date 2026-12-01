"""Report tests use artificial rows only, never research effectiveness evidence."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.idea_sweep.report import build_report, record_experiment, _paired_bootstrap
from scripts.idea_sweep.storage import Store


class ReportTests(unittest.TestCase):
    def setup_run(self, directory):
        run = Path(directory)
        (run / "training").mkdir()
        jobs = {}
        for variant in ("trainfullbag", "soft_boundary"):
            for seed in (11, 23, 37):
                jobs[f"{variant}__seed_{seed}"] = dict(variant=variant, seed=seed,
                    status="trained", matched_control="trainfullbag" if variant == "soft_boundary" else None)
        (run / "training/ledger.json").write_text(json.dumps(dict(jobs=jobs, requested_seeds=[11, 23, 37])))
        items = [dict(item_id=f"item{i}", parent_id=f"parent{i//2}") for i in range(4)]
        (run / "manifest.json").write_text(json.dumps({"datasets": {"toy": {"screen": items, "confirm": items}}}))
        return run, Store(run / "results.sqlite")

    def populate(self, store, missing_seed=False, phase="screen"):
        for i in range(4):
            for seed in (11, 23, 37):
                for variant in ("trainfullbag", "soft_boundary"):
                    if missing_seed and variant == "soft_boundary" and seed == 37:
                        continue
                    # Two of the candidate seeds help. The third hurts. A report
                    # selecting only a winning seed would overstate this effect.
                    score = (.0 if i < 2 else 1.) if variant == "trainfullbag" else (
                        (1. if seed != 37 else 0.) if i < 2 else 1.)
                    store.put(phase, f"item{i}", f"{variant}__seed_{seed}",
                        dict(score=score, dataset="toy", parent_id=f"parent{i//2}", truncated=(i == 0)))

    def test_all_thirty_rows_have_separate_state_and_specific_pending_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            result = build_report(directory, write=False, bootstrap_samples=100)
            self.assertEqual([row["id"] for row in result["ideas"]], list(range(1, 31)))
            self.assertTrue(all(row["implementation_state"] == "implemented" for row in result["ideas"]))
            self.assertTrue(all(row["pending_reason"] for row in result["ideas"]))
            self.assertFalse((Path(directory) / "results.sqlite").exists())

    def test_all_seed_mean_parent_ci_and_per_seed_repair_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                self.populate(store)
            finally:
                store.close()
            result = build_report(run, bootstrap_samples=1000)
            comparison = next(r for r in result["comparisons"] if r["candidate"] == "soft_boundary")
            self.assertEqual(comparison["status"], "paired")
            self.assertAlmostEqual(comparison["delta_pp"], 100 / 3)
            self.assertEqual(comparison["parent_clusters"], 2)
            self.assertEqual(comparison["per_seed_repair_break"]["37"]["repair"], 0)
            self.assertAlmostEqual(comparison["mean_repair_count"], 4 / 3)
            self.assertEqual(comparison["scope"], "exploratory_discovery")
            observed = result["qa_summary"]["screen"]["toy"]["soft_boundary"]
            self.assertEqual(observed["truncated_outputs"], 3)
            self.assertEqual(observed["n_items_all_seeds"], 4)
            self.assertTrue((run / "report.md").is_file())

    def test_missing_seed_cannot_be_replaced_by_winning_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                self.populate(store, missing_seed=True)
            finally:
                store.close()
            result = build_report(run, write=False, bootstrap_samples=100)
            comparison = next(r for r in result["comparisons"] if r["candidate"] == "soft_boundary")
            self.assertEqual(comparison["status"], "pending_all_seeds")
            self.assertNotIn("delta_pp", comparison)
            self.assertEqual(comparison["missing_seed_cells"], 4)

    def test_system_rows_without_dataset_do_not_break_qa_report(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                store.put("systems", "example", "i28_cost", dict(idea=28, error="kernel error"))
            finally:
                store.close()
            result = build_report(run, write=False, bootstrap_samples=100)
            idea = result["ideas"][27]
            self.assertEqual(idea["experiment_state"], "diagnostic_recorded")
            self.assertEqual(idea["diagnostic_errors"], 1)
            self.assertEqual(idea["qa_outputs"], 0)
            self.assertEqual(result["error_calls"], 1)

    def test_medium_resolution_requires_other_two_seeds_before_mean_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                for index in range(4):
                    for seed in (11, 23, 37):
                        store.put("screen", f"item{index}", f"bag{seed}",
                            dict(score=.5, dataset="toy", parent_id=f"parent{index//2}"))
                    store.put("screen", f"item{index}", "medium768_bag11",
                        dict(score=1., dataset="toy", parent_id=f"parent{index//2}"))
            finally:
                store.close()
            result = build_report(run, write=False, bootstrap_samples=100)
            comparison = next(row for row in result["comparisons"] if row["candidate"] == "medium768_bag")
            self.assertEqual(comparison["status"], "pending_all_seeds")
            self.assertNotIn("delta_pp", comparison)

    def test_saved_errors_count_as_zero_and_truncations_remain_in_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                for i in range(4):
                    payload = dict(dataset="toy", parent_id=f"parent{i//2}", truncated=True)
                    if i == 0: payload["error"] = "generation failed"
                    else: payload["score"] = 1.
                    store.put("screen", f"item{i}", "rres512", payload)
            finally:
                store.close()
            summary = build_report(run, write=False, bootstrap_samples=100)["qa_summary"]["screen"]["toy"]["rres512"]
            self.assertEqual(summary["score_percent"], 75)
            self.assertEqual(summary["n_items_all_seeds"], 4)
            self.assertEqual(summary["error_outputs"], 1)
            self.assertEqual(summary["truncated_outputs"], 4)

    def test_confirmation_is_labelled_separately_from_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            try:
                self.populate(store, phase="confirm")
            finally:
                store.close()
            result = build_report(run, write=False, bootstrap_samples=100)
            candidate = next(r for r in result["comparisons"] if r["candidate"] == "soft_boundary")
            self.assertEqual(candidate["scope"], "heldout_confirmation")
            self.assertEqual(result["ideas"][12]["experiment_state"], "confirmation_qa_recorded")

    def test_cluster_bootstrap_does_not_treat_same_parent_questions_as_independent(self):
        interval = _paired_bootstrap([1., 1., 0., 0.], ["a", "a", "b", "b"], 10000, 11)
        self.assertEqual(interval, [0., 100.])

    def test_extra_evidence_needs_a_real_artifact_and_pending_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            with self.assertRaisesRegex(ValueError, "does not exist"):
                record_experiment(run, 25, "diagnostic_completed", "imaginary.json")
            (run / "diagnosis.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "specific reason"):
                record_experiment(run, 25, "pending_input", "diagnosis.json")
            record_experiment(run, 25, "diagnostic_completed", "diagnosis.json", answer_dependent=True,
                              scope="finite crop bank oracle")
            row = build_report(run, write=False, bootstrap_samples=100)["ideas"][24]
            self.assertEqual(row["experiment_state"], "diagnostic_completed")
            self.assertEqual(row["qa_outputs"], 0)
            self.assertTrue(row["extra_evidence"]["answer_dependent"])

    def test_input_training_ledger_is_visible_and_all_seeds_compare_to_resizer_control(self):
        with tempfile.TemporaryDirectory() as directory:
            run, store = self.setup_run(directory)
            (run / "input_training").mkdir()
            jobs = {f"{kind}__seed_{seed}":dict(kind=kind,seed=seed,idea=3,status="trained")
                    for kind in ("ordinary_resizer", "discriminative_resizer") for seed in (11,23,37)}
            (run / "input_training/ledger.json").write_text(json.dumps(dict(jobs=jobs)))
            try:
                for index in range(4):
                    for key, job in jobs.items():
                        store.put("screen",f"item{index}",key,dict(dataset="toy",parent_id=f"parent{index//2}",
                            score=.5 if job['kind']=="ordinary_resizer" else 1.))
            finally:
                store.close()
            result=build_report(run,write=False,bootstrap_samples=100)
            candidate=next(row for row in result['comparisons'] if row['candidate']=='discriminative_resizer')
            self.assertEqual(candidate['control'],'ordinary_resizer')
            self.assertEqual(candidate['delta_pp'],50.)
            self.assertEqual(len(result['ideas'][2]['jobs']),6)
            self.assertIn(str(run/'input_training/ledger.json'),result['ideas'][2]['evidence_paths'])

    def test_acquisition_reports_actual_stage_times_without_claiming_time_match(self):
        with tempfile.TemporaryDirectory() as directory:
            run=Path(directory);(run/'cache').mkdir()
            entries=[]
            for index in range(4):
                path=run/'cache'/f'row{index}.pt'
                torch.save(dict(features=torch.ones(1),teacher_stage_seconds={'alias_0':float(index+1),'visual_words':2.}),path)
                entries.append(dict(path=str(path),role='fit',item_id=f'row{index}'))
            (run/'cache/index.json').write_text(json.dumps(dict(complete=True,rows=entries)))
            (run/'cache/active_rosters.json').write_text(json.dumps(dict(random_fit=['row0','row1'],active_fit=['row2','row3'])))
            costs=build_report(run,write=False,bootstrap_samples=100)['acquisition']
            self.assertEqual(costs['rosters']['random_fit']['primary_teacher_alias0_seconds'],3.)
            self.assertEqual(costs['rosters']['active_fit']['primary_teacher_alias0_seconds'],7.)
            self.assertAlmostEqual(costs['active_over_random_primary_teacher_time_ratio'],7/3)
            self.assertIn('not teacher-time-matched',costs['scope'])


if __name__ == "__main__":
    unittest.main()
