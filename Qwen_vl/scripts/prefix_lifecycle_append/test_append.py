"""CPU orchestration checks; numerical/native cache gates remain frozen upstream."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from . import run


def manifest_fixture(tmp_path, n=1):
    pdf = tmp_path/'doc.pdf'
    image = tmp_path/'page.png'
    pdf.write_bytes(b'fixed complete PDF identity')
    image.write_bytes(b'fixed rendered page identity')
    pages = [dict(page_index=0, image_path=str(image), image_sha256=run.sha256(image))]
    old_doc = dict(document_id='doc', pdf_path=str(pdf), pdf_sha256=run.sha256(pdf),
        page_count=1, native_tokens=64, pages=pages, questions=[dict(question_id='old', question='Old question')])
    prior = tmp_path/'parent.json'
    prior.write_text(json.dumps(dict(documents=[old_doc])))
    doc = dict(old_doc, questions=[dict(question_id=f'new{i}', question=f'New question {i}') for i in range(n)])
    return dict(parent_manifest_path=str(prior), parent_manifest_sha256=run.sha256(prior),
                excluded_question_ids=['old'], documents=[doc])


@pytest.mark.parametrize('n', [1, 5, 12])
def test_variable_question_panel_preserves_parent_and_counts_actual_calls(tmp_path, n):
    manifest = manifest_fixture(tmp_path, n)
    audit = run.audit_manifest(manifest)
    assert audit['questions'] == n and audit['natural_answers'] == 4*n
    manifest['documents'][0]['questions'][0]['question_id'] = 'old'
    with pytest.raises(ValueError, match='repeats'):
        run.audit_manifest(manifest)


def test_append_rejects_oracle_page_change_and_answer_leak(tmp_path):
    manifest = manifest_fixture(tmp_path)
    manifest['documents'][0]['questions'][0]['answers'] = ['forbidden']
    with pytest.raises(ValueError, match='gold'):
        run.audit_manifest(manifest)
    del manifest['documents'][0]['questions'][0]['answers']
    manifest['documents'][0]['pages'] = []
    with pytest.raises(ValueError, match='same complete'):
        run.audit_manifest(manifest)


def test_prior_stock_identity_strips_terminal_eos_and_preserves_raw_before_failure(tmp_path, monkeypatch):
    from PIL import Image
    image = tmp_path/'page.png'
    Image.new('RGB', (8, 8)).save(image)
    docs = [dict(document_id=f'doc{i}', pages=[dict(image_path=str(image))],
                 questions=[dict(question_id=f'q{i}_{j}', question='Question') for j in range(2)])
            for i in range(3)]
    manifest = tmp_path/'prior.json'
    manifest.write_text(json.dumps(dict(documents=docs)))
    attempt = tmp_path/'prior_attempt'
    attempt.mkdir()
    expected = [dict(phase='natural_answer', arm='full_bf16_prefix', document_id=d['document_id'],
                question_id=q['question_id'], token_ids=[7, 8], truncated=False)
                for d in docs for q in d['questions']]
    (attempt/'events.jsonl').write_text('\n'.join(map(json.dumps, expected)))

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, *a, **kw):
            return 'fixed prompt'
        def __call__(self, *a, **kw):
            return Inputs(input_ids=torch.tensor([[1, 2]]), pixel_values=torch.zeros(1, 2))

    model = SimpleNamespace(device=torch.device('cpu'),
        generate=lambda **kw: torch.tensor([[1, 2, 7, 8, 9]]))
    engine = SimpleNamespace(model=model, inner=SimpleNamespace(visual=SimpleNamespace(dtype=torch.float32)),
        tok=SimpleNamespace(decode=lambda ids, **kw: str(ids)), eos_ids={9})
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: None)
    args = SimpleNamespace(prior_manifest=manifest, prior_attempt=attempt, run_dir=tmp_path/'audit')
    records = run.Records(tmp_path/'audit')
    run.prior_identity_snapshot(args)
    assert run.prior_stock_identity(engine, Processor(), args, records, float('inf'), 0.) == 4
    rows = [json.loads(l) for l in records.events.read_text().splitlines()]
    assert sum(x['phase']=='prior_stock_identity' for x in rows) == 4
    assert all(x['stopped_on_eos'] for x in rows if x['phase']=='prior_stock_raw_answer')
    model.generate = lambda **kw: torch.tensor([[1, 2, 10, 9]])
    with pytest.raises(AssertionError, match='differs'):
        run.prior_stock_identity(engine, Processor(), args, records, float('inf'), 0.)
    rows = [json.loads(l) for l in records.events.read_text().splitlines()]
    assert rows[-2]['phase'] == 'prior_stock_raw_answer' and rows[-2]['token_ids'] == [10]
    assert rows[-1]['phase'] == 'prior_stock_identity' and not rows[-1]['tokens_equal']


def test_stock_generate_token_budget_stop_raises_before_next_token(tmp_path, monkeypatch):
    sentinel = tmp_path/'STOP_REQUESTED'
    monkeypatch.setattr(run, 'STOP_FILE', sentinel)
    stop = run.OwnerBudgetStop(float('inf'))
    assert stop(torch.tensor([[1]]), None) is False
    sentinel.write_text('owner stop')
    with pytest.raises(InterruptedError):
        stop(torch.tensor([[1, 2]]), None)
