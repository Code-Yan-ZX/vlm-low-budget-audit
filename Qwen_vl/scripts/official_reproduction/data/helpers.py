"""Explicit prompt/metric profiles; no model imports or GPU calls.

Q-Zoom functions are extracted from the pinned author's evaluator rather than
reimplemented. Hi-Lo has no released benchmark harness in its pinned snapshot;
the VLMEvalKit profile is an explicitly named evaluation adaptation.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import statistics
from typing import Optional

REPO = Path(__file__).resolve().parents[4]
UPSTREAM = REPO / 'Qwen_vl/outputs/research_reassessment/run_20261117/upstream/Q-Zoom'
LMMS = UPSTREAM / 'lmms-eval/lmms_eval'
VLM = REPO / 'Qwen_vl/VLMEvalKit/vlmeval'
DATASETS = ('TextVQA_VAL', 'DocVQA_VAL', 'ChartQA_TEST')
PROFILES = ('qzoom_official_lmms', 'vlmevalkit_qwen3_adaptation')
SHORT = '\nAnswer the question using a single word or phrase.'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_paths():
    return [
        LMMS / 'tasks/_task_utils/vqa_eval_metric.py',
        LMMS / 'tasks/textvqa/utils.py',
        LMMS / 'tasks/textvqa/_default_template_textvqa_yaml',
        LMMS / 'tasks/textvqa/textvqa_val.yaml',
        LMMS / 'tasks/docvqa/utils.py',
        LMMS / 'tasks/docvqa/_default_template_docvqa_yaml',
        LMMS / 'tasks/docvqa/docvqa_val.yaml',
        LMMS / 'tasks/chartqa/utils.py',
        LMMS / 'tasks/chartqa/chartqa.yaml',
        LMMS / 'api/metrics.py',
        LMMS / 'models/chat/qwen3_vl.py',
        VLM / 'dataset/utils/vqa_eval.py',
        VLM / 'smp/misc.py',
        VLM / 'vlm/qwen3_vl/prompt.py',
    ]


def source_metadata():
    return {str(p): sha256(p) for p in source_paths()}


def prompt_text(dataset, question, profile='qzoom_official_lmms'):
    """Return final user text, including Q-Zoom chat-wrapper's suffix step.

    The original question stays unchanged in the public manifest. Q-Zoom's
    TextVQA task calls str.capitalize(), which also lowercases later letters.
    The chat wrapper adds SHORT to ChartQA after that task's own suffix.
    System-message insertion is a separate model-branch behavior and must be
    recorded by the runner (ROI on inserts 'You are a helpful assistant.').
    """
    if dataset not in DATASETS or profile not in PROFILES:
        raise ValueError((dataset, profile))
    if profile == 'vlmevalkit_qwen3_adaptation':
        return question + '\nPlease answer concisely with short words or phrases when possible.'
    if dataset == 'TextVQA_VAL':
        return question.capitalize() + SHORT
    if dataset == 'DocVQA_VAL':
        return question + SHORT
    return question + '\nAnswer the question with a single word.' + SHORT


def generation_kwargs(dataset, profile='qzoom_official_lmms'):
    if dataset not in DATASETS or profile not in PROFILES:
        raise ValueError((dataset, profile))
    cap = {'TextVQA_VAL': 128, 'DocVQA_VAL': 32, 'ChartQA_TEST': 16}[dataset]
    if profile == 'vlmevalkit_qwen3_adaptation':
        cap = 128
    return {'max_new_tokens': cap, 'do_sample': False}


def _extract(path, names, namespace):
    nodes = [x for x in ast.parse(Path(path).read_text()).body
             if isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name in names]
    if {x.name for x in nodes} != set(names):
        raise ValueError('Pinned evaluator definitions missing: ' + str(path))
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)


@lru_cache(maxsize=1)
def _official():
    q = {'re': re, 'statistics': statistics}
    _extract(LMMS / 'tasks/_task_utils/vqa_eval_metric.py', {'EvalAIAnswerProcessor'}, q)
    _extract(LMMS / 'tasks/textvqa/utils.py', {'textvqa_process_results'}, q)
    _extract(LMMS / 'api/metrics.py', {'levenshtein_distance', 'anls'}, q)
    _extract(LMMS / 'tasks/chartqa/utils.py', {'relaxed_correctness'}, q)
    v = {'Optional': Optional}
    _extract(VLM / 'smp/misc.py', {'process_punctuation', 'istype'}, v)
    _extract(VLM / 'dataset/utils/vqa_eval.py',
             {'_process_digit_article', 'process_answer', 'process_line',
              'levenshtein_distance', 'anls_compute', 'relaxed_correctness'}, v)
    return q, v


def metric_name(dataset, profile='qzoom_official_lmms'):
    if dataset not in DATASETS or profile not in PROFILES:
        raise ValueError((dataset, profile))
    return {'TextVQA_VAL': 'ten-vote leave-one-annotator-out VQA consensus',
            'DocVQA_VAL': 'ANLS (threshold 0.5)',
            'ChartQA_TEST': 'relaxed accuracy (5% numeric tolerance)'}[dataset]


def score_prediction(dataset, prediction, target, profile='qzoom_official_lmms'):
    """Score saved raw answer. Never strip/extract/repair model predictions.

    ChartQA's released Q-Zoom evaluator compares the scalar answer text,
    including list-shaped answer strings. VLMEvalKit interprets valid Python
    lists as alternative labels. Both raw and parsed labels are preserved.
    """
    metric_name(dataset, profile)
    if not isinstance(prediction, str):
        raise TypeError('Raw prediction must be a string')
    answers = target['answers']
    q, v = _official()
    if profile == 'qzoom_official_lmms':
        if dataset == 'TextVQA_VAL':
            return float(q['textvqa_process_results'](
                {'answers': list(answers), 'question_id': target['source_id']},
                [prediction])['exact_match'])
        if dataset == 'DocVQA_VAL':
            return float(q['anls'](answers, [prediction])['anls'])
        return float(q['relaxed_correctness'](prediction, target['source_answer_text']))
    method = {'TextVQA_VAL': 'vqa_score', 'DocVQA_VAL': 'anls',
              'ChartQA_TEST': 'relaxed_accuracy'}[dataset]
    result = v['process_line']({'answer': repr(answers), 'prediction': prediction}, method)
    if dataset == 'DocVQA_VAL':
        similarity = 1 - min(result['match'])
        return float(similarity if similarity >= .5 else 0.)
    if dataset == 'ChartQA_TEST':
        return float(max(result['match']))
    return float(statistics.mean(result['match']))
