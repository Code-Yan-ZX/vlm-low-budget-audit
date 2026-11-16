"""CPU-only population/coverage gates, run after original formal timing."""
import unittest

from .report_e03 import MAIN, SIDE, STAGES, coverage, stats, wanted, valid_timing


class E03ReportingGates(unittest.TestCase):
    def config(self):
        screen=[dict(item_id=f'{d}_{i}',parent_id=f'{d}_{i}',dataset=d) for d in MAIN+SIDE for i in range(16)]
        pilot=[dict(item_id=f'{d}_dev{i}',parent_id=f'{d}_dev{i}',dataset=d) for d in MAIN for i in range(2)]
        timing=[dict(item_id=f'{d}_dev0',parent_id=f'{d}_dev0',dataset=d) for d in MAIN]
        return dict(screen=screen,pilot=pilot,timing=timing,timing_blocks=3,
            variants=['pc_halves','spatial_halves'],
            timing_arms=['pc_halves','spatial_halves','original_candidate','spatial','rres'],
            reference_arms=[f'ref{i}' for i in range(12)])

    def test_expected_exact_counts(self):
        config=self.config()
        for phase,count in [('pilot',24),('screen',192),('timing',90),('reference',1152)]:
            self.assertEqual(len(wanted(config,phase)),count)

    def test_missing_or_extra_key_rejected(self):
        config=self.config()
        rows=[dict(zip(('phase','item','arm','cap','block'),key)) for key in sorted(wanted(config,'screen'))]
        self.assertTrue(coverage(config,rows,'screen')['complete'])
        self.assertFalse(coverage(config,rows[:-1],'screen')['complete'])
        extra=dict(rows[0],arm='best_of_two')
        self.assertFalse(coverage(config,rows+[extra],'screen')['complete'])

    def test_main_macro_not_mixed_with_side(self):
        rows=[dict(parent_id=f'{d}_{i}',dataset=d,score=.2 if d in MAIN else .99)
              for d in MAIN+SIDE for i in range(2)]
        result=stats(rows)
        self.assertAlmostEqual(result['main']['mean'],.2)
        self.assertEqual(result['main']['parents'],6)
        self.assertAlmostEqual(result['side']['POPE']['mean'],.99)

    def test_missing_domain_does_not_change_target(self):
        rows=[dict(parent_id='p'+str(i),dataset=MAIN[0],score=.8) for i in range(2)]
        result=stats(rows)
        self.assertIsNone(result['main']['mean'])
        self.assertFalse(result['main']['estimand_available'])
        self.assertEqual(set(result['main']['missing_domains']),set(MAIN[1:]))

    def test_complete_pilot_rebuilds_gate_after_crash_without_inference(self):
        import json
        from pathlib import Path
        import tempfile
        from types import SimpleNamespace
        from .run_e03 import complete_phase
        config=self.config()
        rows=[dict(item=i['item_id'],arm='e03_'+v,token_ids=[7,11],keep_idx=[0,3])
              for i in config['pilot'] for v in (*config['variants'],'original_candidate','frozen_execution')]
        store=SimpleNamespace(rows=lambda phase:rows)
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            self.assertFalse((out/'pilot_gate.json').exists())
            complete_phase(store,config,'pilot',out,dict(complete=True,actual=24,expected=24),without_model_load=True)
            self.assertTrue(json.loads((out/'pilot_gate.json').read_text())['passed'])
            self.assertTrue(json.loads((out/'status.json').read_text())['completion_artifacts_rebuilt_without_model_load'])

    def test_cost_requires_exact_workload_freshness_and_finite_score(self):
        row=dict(status='complete',fresh_request=True,quality_context_cache_used=False,cap=16,
                 fixed_generation_length=True,token_ids=list(range(16)),elapsed_ms=7.,stages_ms={s:1. for s in STAGES})
        self.assertTrue(valid_timing(row))
        self.assertFalse(valid_timing(dict(row,fixed_generation_length=False)))
        self.assertFalse(valid_timing(dict(row,quality_context_cache_used=True)))
        self.assertFalse(valid_timing(dict(row,token_ids=[1])))
        natural=dict(row,cap=128,fixed_generation_length=False,score=.5)
        self.assertTrue(valid_timing(natural))
        self.assertFalse(valid_timing(dict(natural,score=float('nan'))))


if __name__=='__main__': unittest.main()
