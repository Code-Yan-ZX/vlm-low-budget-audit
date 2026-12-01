"""CPU regression checks for qualification and projected-run denominators."""
from pathlib import Path
import tempfile
import unittest

from scripts.rres_repair.common import append, save, sha

from . import report


def item(uid, role, answer='20', chart=False, color=False):
    row = {'id': uid, 'role': role, 'parent': uid, 'dataset': 'ChartQA_TEST' if chart else 'TextVQA_TRAIN',
           'image_path': f'/images/{uid}.png', 'prompt': 'Read the image.', 'question': 'What is the number?',
           'answers': [answer] * (1 if chart else 10), 'training_answer': answer}
    if chart:
        row.update(chart_split='test_human', chart_human_color=color)
        if color:
            row['question'] = 'What is the value for red?'
    return row


def native(item, prediction, *, up=False, forced=False, elapsed=8.0):
    count = 16 if forced else 2
    low = item['id'] + '-pixels'
    return {'status': 'complete', 'deadline_exceeded_on_return': False, 'runtime_integrity': {'a': True},
            'force_length': forced, 'generated_tokens': count, 'output_token_ids': [10] * count,
            'keep_ratio': 1.0, 'initial_visual_tokens': 256, 'actual_keep_tokens': 256, 'vision_encode_count': 1,
            'text': prediction, 'image_path': item['image_path'], 'prompt': item['prompt'], 'input_ids_sha256': 'ids',
            'image_grid_thw': [[1, 32, 32]], 'truncated': False, 'peak_allocated_bytes': 1024,
            'elapsed_ms': elapsed, 'first_token_seconds': .001,
            'view_audit': {'view': 'up' if up else 'native', 'low_rgb_sha256': low,
                           'delivered_rgb_sha256': low + '-up' if up else low}}


class TestReport(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.run = Path(self.directory.name)
        gate = item('gate', 'gate')
        gate['variants'] = {variant: item(variant, 'gate', answer='80' if variant == 'target_edit' else '20')
                            for variant in report.VARIANTS}
        text = item('new', 'test')
        chart = item('chart', 'chart', chart=True)
        color = item('color', 'chart_color', chart=True, color=True)
        train = item('train', 'train')
        self.evaluation = [text, chart, color]
        self.protocol = {'seed': 7, 'epochs': 2, 'natural_cap': 32, 'gate_cap': 16, 'timing_cap': 16, 'timing_repeats': 2}
        save(self.run / 'data' / 'manifest.json', {'gate': [gate], 'train': [train], 'validation': [],
                                                   'test': [text], 'chart': [chart], 'chart_color': [color], 'timing': ['new']})
        save(self.run / 'protocol.json', self.protocol)
        self.gate = []
        for view in report.VIEWS:
            for variant, entry in gate['variants'].items():
                target = entry['training_answer']
                prediction = target if view == 'up' or variant != 'base' else '50'
                self.gate.append({'split': 'gate', 'id': gate['id'], 'parent': gate['parent'], 'variant': variant,
                                  'view': view, 'target': target, 'prediction': prediction, 'correct': prediction == target,
                                  'native': native(entry, prediction, up=view == 'up')})

    def write_gate(self, decision):
        for row in self.gate:
            append(self.run / 'gate.jsonl', row)
        save(self.run / 'gate_summary.json', {'decision': decision, 'train': None,
                                              'independent': {'families': 1, 'up_pass': 1, 'native_pass': 0,
                                                              'rescued': 1, 'broken': 0, 'up_pass_native_base_miss': 1}})

    def write_training(self):
        schedule = self.run / 'training' / 'schedule.json'
        save(schedule, {'epochs': 2, 'seed': 7, 'ids': ['train', 'train']})
        arms = {}
        for arm in report.ARMS[1:]:
            path = self.run / 'training' / arm
            checkpoint = path / 'projector.pt'
            save(checkpoint, {'dummy': 0})
            has_kd = arm != 'sft'
            for step in (1, 2):
                append(path / 'updates.jsonl', {'step': step, 'id': 'train', 'ce': .1, 'loss': .11,
                                                 'gradient_norm': .2, 'kd': .01 if has_kd else None})
            arms[arm] = {'arm': arm, 'seed': 7, 'optimizer_updates': 2, 'checkpoint': str(checkpoint),
                         'checkpoint_sha256': sha(checkpoint), 'final_step_only': True,
                         'distilled_exposures': 2 if has_kd else 0, 'distilled_item_count': int(has_kd),
                         'trainable_projection': {'dummy': 1}}
        save(self.run / 'training' / 'summary.json', {'arms': arms, 'schedule_sha256': sha(schedule)})

    def test_held_gate_does_not_produce_main_scores(self):
        self.write_gate('hold')
        result = report.analyze(self.run)
        self.assertEqual(result['gate']['raw_recomputed']['gate']['teacher_only_pass'], 1)
        self.assertFalse(result['quality'])
        self.assertEqual(result['audit']['natural'], {'expected': 12, 'completed': 0, 'complete': False})

    def test_wrong_teacher_ancestry_fails_even_with_correct_predictions(self):
        self.gate[-1]['native']['view_audit']['low_rgb_sha256'] = 'other'
        self.write_gate('hold')
        with self.assertRaisesRegex(ValueError, 'matching R-res RGB'):
            report.analyze(self.run)

    def test_main_contrasts_use_matched_arms_and_separate_color_denominator(self):
        self.write_gate('run_training')
        self.write_training()
        for arm in report.ARMS:
            for row in self.evaluation:
                prediction = '50' if row['id'] == 'new' and arm in ('stock', 'direct') else '20'
                append(self.run / 'qa.jsonl', {'id': row['id'], 'arm': arm, 'prediction': prediction,
                                               'native': native(row, prediction)})
            for repeat in range(2):
                append(self.run / 'timing.jsonl', {'id': 'new', 'arm': arm, 'repeat': repeat, 'cap': 16,
                                                   'native': native(self.evaluation[0], '20', forced=True)})
        result = report.analyze(self.run)
        self.assertEqual(result['quality']['chart_overall']['questions'], 1)
        self.assertEqual(result['quality']['chart_human_color']['questions'], 1)
        self.assertEqual(result['quality']['text_new']['contrasts']['screened_minus_direct']['delta_pp'], 100.)
        self.assertTrue(result['assessment']['chart_ci_supports_noninferiority'])
        self.assertTrue(result['assessment']['fixed16_latency_ci_within_margin'])
        self.assertTrue(result['audit']['natural']['complete'])


if __name__ == '__main__':
    unittest.main()
