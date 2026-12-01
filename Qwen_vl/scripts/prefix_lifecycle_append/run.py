"""Append-only bounded inference runner; default invocation audits CPU inputs.

All inference inputs are public manifest fields. Gold is deliberately never
opened here. Natural answers and fixed-length timing are separate records.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import time
import traceback
from types import SimpleNamespace

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

from scripts.prefix_lifecycle.core import (backend_audit, build_prefix, decode, forward_span, packet_from_inputs,
                   query_prefill, spatial_mean, sync, tensor_bytes, quantized_backend_tensor_gate)

ARMS = ('full_bf16_prefix', 'full_quanto4_prefix', 'rres_prefix', 'feature_spatial_mean_prefix')
SUFFIX = '\nAnswer the question using the entire document. Give only the short answer. If the document cannot answer it, answer Not answerable.'
BF16_IDENTITY_MAX_ABS_LOGIT = 0.5
STOP_FILE = None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


class Records:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = self.root / 'events.jsonl'

    def emit(self, phase, **values):
        record = dict(phase=phase, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **values)
        # Every event is durable before the atomic status points to it.
        with self.events.open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        atomic_json(self.root / 'status.json', record)
        return record


def message(document, question):
    return [dict(role='user', content=[*[dict(type='image', image=p['image_path'])
             for p in document['pages']], dict(type='text', text=question + SUFFIX)])]


def render_ids(processor, document, question, grid):
    """Exact installed processor placeholder expansion, without pixel reprocessing."""
    text = processor.apply_chat_template(message(document, question), tokenize=False,
                                          add_generation_prompt=True)
    marker = '<|prefix_lifecycle_placeholder|>'
    if marker in text or processor.image_token in question:
        raise ValueError('Question contains reserved image/template placeholder')
    for g in grid:
        count = int(g.prod()) // processor.image_processor.merge_size**2
        if processor.image_token not in text:
            raise ValueError('Rendered page/image placeholder count disagrees')
        text = text.replace(processor.image_token, marker * count, 1)
    if processor.image_token in text:
        raise ValueError('Unexpanded page marker')
    text = text.replace(marker, processor.image_token)
    return processor.tokenizer(text, return_tensors='pt', truncation=False)['input_ids']


def audit_manifest(manifest):
    documents = manifest['documents']
    prior_path = Path(manifest['parent_manifest_path'])
    if sha256(prior_path) != manifest['parent_manifest_sha256']:
        raise ValueError('Parent manifest changed')
    prior = json.loads(prior_path.read_text())
    old_ids = {q['question_id'] for d in prior['documents'] for q in d['questions']}
    prior_docs = {d['document_id']: d for d in prior['documents']}
    new_ids = [q['question_id'] for d in documents for q in d['questions']]
    if len(new_ids) != len(set(new_ids)) or old_ids.intersection(new_ids):
        raise ValueError('Append panel repeats a previous or current question')
    if set(manifest['excluded_question_ids']) != old_ids:
        raise ValueError('Append exclusions do not exactly match the previous panel')
    if not 1 <= len(documents) <= 8:
        raise ValueError('Bounded panel needs 1..8 documents')
    for doc in documents:
        old_doc = prior_docs.get(doc['document_id'])
        if old_doc is None or doc['pdf_sha256'] != old_doc['pdf_sha256'] or [p['image_sha256'] for p in doc['pages']] != [p['image_sha256'] for p in old_doc['pages']]:
            raise ValueError('Append must preserve the same complete source documents')
        if len(doc['pages']) != doc['page_count'] or not 1 <= len(doc['questions']) <= 12:
            raise ValueError('Complete PDF and 1..12 preselected new questions required')
        if doc['native_tokens'] > 20000:
            raise ValueError('Native visual token CPU qualification cap exceeded')
        if sha256(doc['pdf_path']) != doc['pdf_sha256']:
            raise ValueError('Original PDF changed')
        for i, page in enumerate(doc['pages']):
            if page['page_index'] != i or sha256(page['image_path']) != page['image_sha256']:
                raise ValueError('Missing, reordered or changed rendered page')
        for q in doc['questions']:
            if any(k in q for k in ('answer', 'answers', 'gold', 'reference_answer')):
                raise ValueError('Inference manifest must not contain gold')
    return dict(documents=len(documents), questions=sum(len(d['questions']) for d in documents),
                natural_answers=sum(len(d['questions']) for d in documents)*len(ARMS), all_pdf_pages=True,
                gold_opened=False, native_tokens=[d['native_tokens'] for d in documents])


def freeze_sources(root, manifest_path, model_path, prior_attempt=None):
    """Freeze source copies, not mutable live navigation as an inference dependency."""
    from transformers.cache_utils import Cache
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast
    root = Path(root)
    dest = root/'source_snapshot'
    paths = list(Path(__file__).parent.glob('*.py')) + [Path(manifest_path)]
    paths += [Path(__file__).parent.parent/'prefix_lifecycle'/name for name in ('run.py', 'core.py', '__init__.py')]
    metadata = json.loads(Path(manifest_path).read_text())
    paths += [Path(metadata['parent_manifest_path'])]
    if prior_attempt is not None:
        paths += [Path(prior_attempt)/name for name in ('events.jsonl', 'status.json', 'freeze.json')]
    paths += [root/'prior_identity_targets.json']
    paths += [Path(inspect.getfile(x)) for x in (Cache, Qwen3VLTextModel, Qwen3VLProcessor, Qwen2VLImageProcessorFast)]
    if backend_audit()['supported']:
        import optimum.quanto
        paths += list(Path(inspect.getfile(optimum.quanto)).parents[2].glob('pypi_*.json'))
        paths += [p for p in Path(inspect.getfile(optimum.quanto)).parent.rglob('*')
                  if p.is_file() and 'build' not in p.relative_to(Path(inspect.getfile(optimum.quanto)).parent).parts
                  and p.suffix in ('.py', '.cu', '.cpp', '.h', '.hpp', '.cuh')]
        jit = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p))
               for p in Path(inspect.getfile(optimum.quanto)).parent.rglob('*')
               if p.is_file() and 'build' in p.relative_to(Path(inspect.getfile(optimum.quanto)).parent).parts]
        atomic_json(root/'jit_artifacts_before.json', dict(files=jit, mutable_build_products=True,
                    excluded_from_scientific_source_contract=True))
    deps = Path(manifest_path).parent.parent/'runtime_deps'
    paths += list(deps.glob('pypi_*.json'))
    paths += [Path(model_path)/name for name in ('config.json', 'preprocessor_config.json',
              'processor_config.json', 'generation_config.json', 'tokenizer_config.json', 'chat_template.json')]
    entries = []
    for i, path in enumerate(sorted({p.resolve() for p in paths if p.exists()})):
        copied = dest/f'{i:03d}_{path.name}'
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, copied)
        entries.append(dict(source=str(path), snapshot=str(copied), sha256=sha256(copied)))
    navigation = Path(__file__).resolve().parents[3]/'docs'
    for name in ('RESEARCH_CURRENT.md', 'project_handoff.md', 'research_decision_20261116.md', 'prefix_lifecycle_prereg.md', 'prefix_lifecycle_append_prereg.md'):
        if (navigation/name).exists():
            shutil.copyfile(navigation/name, dest/f'navigation_{name}')
    shutil.copyfile(navigation.parent/'AGENTS.md', dest/'navigation_AGENTS.md')
    atomic_json(root/'freeze.json', dict(files=entries, manifest_sha256=sha256(manifest_path),
        model_weights=[dict(name=p.name, bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                       for p in sorted(Path(model_path).glob('*.safetensors'))],
        weights_contract='stat plus local HF revision; metadata SHA only, not weight-byte SHA',
        navigation_snapshots=[dict(snapshot=str(p), sha256=sha256(p)) for p in dest.glob('navigation_*')],
        backend=backend_audit(),
        quanto_wheel_sha256='1369b1d9a4a197f88c0d1c67e8d950694e5b86ce4c9f3878e178d5be35339f61'))


def memory(device):
    return dict(allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device),
                peak_allocated=torch.cuda.max_memory_allocated(device),
                peak_reserved=torch.cuda.max_memory_reserved(device))


def check_deadline(deadline):
    if STOP_FILE is not None and STOP_FILE.exists():
        raise InterruptedError(f'Owner stop sentinel present: {STOP_FILE}')
    if time.monotonic() > deadline:
        raise TimeoutError('Cumulative post-load budget exceeded')


class OwnerBudgetStop(StoppingCriteria):
    """Raise at each stock-generate step if owner stopped or budget expired."""
    def __init__(self, deadline):
        self.deadline = deadline

    def __call__(self, input_ids, scores, **kwargs):
        check_deadline(self.deadline)
        return False


def prior_identity_snapshot(args):
    prior = json.loads(args.prior_manifest.read_text())
    targets = {(d['document_id'], q['question_id']) for d in prior['documents'][1:3] for q in d['questions']}
    if len(targets) != 4:
        raise ValueError('Previous stock identity must target exactly four old questions')
    path = args.prior_attempt/'events.jsonl'
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get('phase') == 'natural_answer' and row.get('arm') == 'full_bf16_prefix' and (row['document_id'], row['question_id']) in targets:
            rows.append(dict(document_id=row['document_id'], question_id=row['question_id'],
                             token_ids=row['token_ids'], truncated=row.get('truncated')))
    if len(rows) != 4 or len({(x['document_id'], x['question_id']) for x in rows}) != 4 or any(x['truncated'] for x in rows):
        raise ValueError('Previous target answers missing, repeated or truncated')
    payload = dict(source_events_path=str(path.resolve()), source_events_sha256=sha256(path),
                   prior_manifest_sha256=sha256(args.prior_manifest), targets=rows,
                   purpose='fixed interface identity only; no gold or question selection')
    atomic_json(args.run_dir/'prior_identity_targets.json', payload)
    return payload


@torch.inference_mode()
def prior_stock_identity(engine, processor, args, records, deadline, started):
    """Four full stock generate calls audit previous docs 2/3; never select new Qs."""
    if args.prior_manifest is None or args.prior_attempt is None:
        raise ValueError('GPU append requires --prior-manifest and --prior-attempt')
    prior = json.loads(args.prior_manifest.read_text())
    frozen = json.loads((args.run_dir/'prior_identity_targets.json').read_text())
    if sha256(args.prior_attempt/'events.jsonl') != frozen['source_events_sha256'] or sha256(args.prior_manifest) != frozen['prior_manifest_sha256']:
        raise ValueError('Previous identity inputs changed after target snapshot')
    expected = {(x['document_id'], x['question_id']): x['token_ids'] for x in frozen['targets']}
    device = engine.model.device
    count = 0
    for doc in prior['documents'][1:3]:
        images = [Image.open(p['image_path']).convert('RGB') for p in doc['pages']]
        for q in doc['questions']:
            check_deadline(deadline)
            key = doc['document_id'], q['question_id']
            if key not in expected:
                raise ValueError('Missing frozen previous full-prefix target')
            text = processor.apply_chat_template(message(doc, q['question']), tokenize=False,
                                                  add_generation_prompt=True)
            inputs = processor(text=text, images=images, return_tensors='pt').to(device)
            inputs['pixel_values'] = inputs['pixel_values'].to(engine.inner.visual.dtype)
            records.emit('call_started', kind='prior_stock_identity', document_id=key[0],
                         question_id=key[1], cap=128, no_new_QA=True)
            sync(device)
            begun = time.perf_counter()
            generated = engine.model.generate(**inputs, max_new_tokens=128, do_sample=False,
                stopping_criteria=StoppingCriteriaList([OwnerBudgetStop(deadline)]))
            sync(device)
            wall_ms = (time.perf_counter()-begun)*1000
            raw_tokens = generated[0, inputs['input_ids'].shape[1]:].tolist()
            tokens = []
            eos = None
            for token in raw_tokens:
                if token in engine.eos_ids:
                    eos = token
                    break
                tokens.append(token)
            records.emit('prior_stock_raw_answer', document_id=key[0], question_id=key[1],
                raw_token_ids=raw_tokens, token_ids=tokens, text=engine.tok.decode(tokens, skip_special_tokens=True),
                stopped_on_eos=eos is not None, eos_token_id=eos, query_total_ms=wall_ms,
                no_new_QA=True, no_gold_access=True, postload_seconds=time.monotonic()-started)
            matched = tokens == expected[key]
            records.emit('prior_stock_identity', document_id=key[0], question_id=key[1],
                tokens_equal=matched, generated_length=len(tokens), expected_length=len(expected[key]),
                normal_EOS=True, generation_cap=128, no_new_QA=True,
                expected_source=str(args.prior_attempt/'events.jsonl'))
            if not matched:
                raise AssertionError('Prior stock model.generate differs from frozen complete full-prefix answer')
            count += 1
            del generated, inputs
        del images
    if count != 4:
        raise AssertionError('Expected exactly four old stock identity calls')
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return count


def prepare(engine, processor, doc, arm, stock_gate=False):
    device = next(engine.model.parameters()).device
    sync(device)
    start = time.perf_counter()
    pages = []
    for page in doc['pages']:
        image = Image.open(page['image_path']).convert('RGB')
        if arm == 'rres_prefix':
            image = image.resize((max(1, image.width//2), max(1, image.height//2)), Image.Resampling.LANCZOS)
        pages.append(image)
    text = processor.apply_chat_template(message(doc, doc['questions'][0]['question']),
                                          tokenize=False, add_generation_prompt=True)
    inputs = processor(text=text, images=pages, return_tensors='pt')
    if not torch.equal(inputs['input_ids'], render_ids(processor, doc, doc['questions'][0]['question'], inputs['image_grid_thw'])):
        raise AssertionError('Cached-grid tokenizer differs from full native processor')
    if arm != 'rres_prefix' and int(inputs['image_grid_thw'].prod(-1).sum()//4) != doc['native_tokens']:
        raise AssertionError('Native token inventory drifted')
    inputs = inputs.to(device)
    inputs['pixel_values'] = inputs['pixel_values'].to(engine.inner.visual.dtype)
    sync(device)
    pixels = time.perf_counter()
    out = engine.inner.visual(inputs['pixel_values'], grid_thw=inputs['image_grid_thw'])
    V, DS = out if isinstance(out, tuple) else (out.pooler_output, out.deepstack_features)
    sync(device)
    encoded = time.perf_counter()
    gate_inputs = dict(inputs) if stock_gate else None
    del inputs['pixel_values']
    keep, pooled, pooled_ds = (spatial_mean(engine, inputs, V, DS)
        if arm == 'feature_spatial_mean_prefix' else (None, None, None))
    packets = []
    for q in doc['questions']:
        query_inputs = dict(inputs)
        query_inputs['_source_identity'] = doc['pdf_sha256'] + ':' + ':'.join(p['image_sha256'] for p in doc['pages'])
        query_inputs['input_ids'] = render_ids(processor, doc, q['question'], inputs['image_grid_thw'].cpu()).to(device)
        packet = packet_from_inputs(engine, query_inputs, V, DS, keep,
            selected_streams=(pooled, pooled_ds) if pooled is not None else None)
        packets.append(packet)
    sync(device)
    ready = time.perf_counter()
    if any(p.signature() != packets[0].signature() for p in packets[1:]):
        raise AssertionError('Current questions changed image prefix IDs or original mRoPE')
    return packets, dict(preprocess_ms=(pixels-start)*1000, encoder_ms=(encoded-pixels)*1000,
                          selector_and_packet_ms=(ready-encoded)*1000,
                          build_features_ms=(ready-start)*1000,
                          grid_thw=inputs['image_grid_thw'].cpu().tolist(),
                          source_visual_count=len(V), actual_visual_count=len(packets[0].keep),
                          feature_bank_bytes=tensor_bytes([V, DS])), gate_inputs


@torch.inference_mode()
def execute(args, manifest, records):
    global STOP_FILE
    STOP_FILE = args.run_dir/'STOP_REQUESTED'
    check_deadline(float('inf'))
    if args.prior_manifest is None or args.prior_attempt is None:
        raise ValueError('GPU append requires frozen previous manifest and attempt')
    if (args.prior_manifest.resolve() != Path(manifest['parent_manifest_path']).resolve() or
            sha256(args.prior_manifest) != manifest['parent_manifest_sha256']):
        raise ValueError('CLI prior manifest differs from append parent identity')
    prior_freeze = json.loads((args.prior_attempt/'freeze.json').read_text())
    prior_status = json.loads((args.prior_attempt/'status.json').read_text())
    if prior_freeze['manifest_sha256'] != manifest['parent_manifest_sha256'] or prior_status['phase'] != 'complete':
        raise ValueError('Previous attempt must be a completed run of the frozen parent manifest')
    prior_identity_snapshot(args)
    freeze_sources(args.run_dir, args.manifest, args.model, args.prior_attempt)
    load_start = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
        dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa').eval().requires_grad_(False)
    device = model.device
    eos = model.generation_config.eos_token_id
    engine = SimpleNamespace(model=model, inner=model.model, text=model.model.language_model,
                              tok=processor.tokenizer, eos_ids=set(eos if isinstance(eos, list) else [eos]))
    started = time.monotonic()
    deadline = started + args.postload_seconds
    records.emit('loaded', model_load_seconds=started-load_start, postload_limit=args.postload_seconds,
                 text_layers=len(engine.text.layers), deepstack_indexes=list(engine.inner.visual.deepstack_visual_indexes),
                 backend=backend_audit(engine.text.config), memory=memory(device))
    if not backend_audit(engine.text.config)['supported']:
        raise RuntimeError('Four-arm comparison requires real supported Quanto backend')
    records.emit('call_started', kind='cuda_quanto_tensor_gate', no_QA=True)
    gate_started = time.perf_counter()
    tensor_gate = quantized_backend_tensor_gate(engine.text.config, device)
    sync(device)
    records.emit('cuda_quanto_tensor_gate', **tensor_gate, no_QA=True,
                 elapsed_ms=(time.perf_counter()-gate_started)*1000,
                 postload_seconds=time.monotonic()-started, memory=memory(device))
    check_deadline(deadline)
    prior_count = prior_stock_identity(engine, processor, args, records, deadline, started)
    counts = dict(natural=0, fixed=0, gate=prior_count)
    # Fixed pre-registered negative control. Never remove questions based on it.
    for doc in manifest['documents'][:args.documents]:
        for q in doc['questions']:
            check_deadline(deadline)
            text = processor.apply_chat_template([dict(role='user', content=[
                dict(type='text', text=q['question']+SUFFIX)])], tokenize=False, add_generation_prompt=True)
            inputs = processor(text=text, return_tensors='pt').to(device)
            records.emit('call_started', kind='text_only_negative_control', document_id=doc['document_id'],
                         question_id=q['question_id'], cap=128, fixed=False)
            sync(device)
            begun = time.perf_counter()
            generated = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                stopping_criteria=StoppingCriteriaList([OwnerBudgetStop(deadline)]))
            sync(device)
            tokens = generated[0, inputs['input_ids'].shape[1]:].tolist()
            records.emit('text_only_negative_control', document_id=doc['document_id'],
                         question_id=q['question_id'], token_ids=tokens,
                         text=engine.tok.decode(tokens, skip_special_tokens=True),
                         query_total_ms=(time.perf_counter()-begun)*1000,
                         postload_seconds=time.monotonic()-started,
                         no_gold_access=True, cannot_use_to_reselect_questions=True,
                         stopped_on_eos=bool(tokens and tokens[-1] in engine.eos_ids),
                         eos_token_id=tokens[-1] if tokens and tokens[-1] in engine.eos_ids else None,
                         cap_reached=len(tokens) == 128)
            counts['gate'] += 1
            del generated, inputs
    for doc_index, doc in enumerate(manifest['documents'][:args.documents]):
        for arm in ARMS:
            check_deadline(deadline)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            records.emit('arm_started', document_id=doc['document_id'], arm=arm,
                         postload_seconds=time.monotonic()-started)
            packets, build, gate_inputs = prepare(engine, processor, doc, arm,
                stock_gate=arm == 'full_bf16_prefix')
            build['feature_build_memory'] = memory(device)
            check_deadline(deadline)
            if arm == 'full_bf16_prefix':
                # Fresh full vs true prefix branch is independent of quality outcomes.
                bank_gate = build_prefix(engine, packets[0])
                for q, packet in zip(doc['questions'][:2], packets[:2]):
                    records.emit('call_started', kind='identity_pair', document_id=doc['document_id'],
                                 question_id=q['question_id'], cap=8, fixed=False)
                    (a, la), _ = query_prefill(engine, packet, bank_gate)
                    stock_inputs = dict(gate_inputs, input_ids=packet.ids,
                                        attention_mask=torch.ones_like(packet.ids))
                    stock = model(**stock_inputs, use_cache=True, logits_to_keep=1, return_dict=True)
                    b, lb = stock.past_key_values, stock.logits
                    x = decode(engine, packet, a, la, 8, False, deadline)
                    y = decode(engine, packet, b, lb, 8, False, deadline)
                    counts['gate'] += 2
                    delta = float((la.float()-lb.float()).abs().max())
                    rmse = float((la.float()-lb.float()).square().mean().sqrt())
                    kl = float(torch.nn.functional.kl_div(la.float().log_softmax(-1), lb.float().softmax(-1), reduction='batchmean'))
                    records.emit('identity_gate', document_id=doc['document_id'], question_id=q['question_id'], tokens_equal=x==y,
                                 max_abs_logit_difference=delta, generated_prefix=x,
                                 stock_native_full_model=True, full_visual_deepstack_streams=3,
                                 max_abs_logit_threshold=BF16_IDENTITY_MAX_ABS_LOGIT,
                                 root_mean_square_logit_difference=rmse, KL_stock_to_prefix=kl,
                                 generation_cap=8, ignore_EOS=False)
                    if x != y or not math.isfinite(delta) or delta > BF16_IDENTITY_MAX_ABS_LOGIT:
                        raise AssertionError('BF16 prefix branch differs from fresh full 8-token generation')
                    del a, b, la, lb, stock, stock_inputs
                del bank_gate, gate_inputs
                # Identity control workspace is not part of the arm's cost.
                # Feature-build peak was saved before those extra forwards.
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            sync(device)
            before = time.perf_counter()
            bank = build_prefix(engine, packets[0], arm == 'full_quanto4_prefix')
            sync(device)
            build['prefix_build_ms'] = (time.perf_counter()-before)*1000
            build['prefix_bank_bytes'] = tensor_bytes(bank.cache) if bank else {'cpu': 0, 'cuda': 0}
            if bank is not None:
                # Prefix arms retain no redundant visual feature bank.
                for packet in packets:
                    packet.V = torch.empty(0, engine.text.config.hidden_size, device=device)
                    packet.DS = []
                gc.collect()
            build['persistent_feature_bank_bytes'] = tensor_bytes([p.V for p in packets]+[p.DS for p in packets])
            records.emit('arm_build', document_id=doc['document_id'], arm=arm, **build,
                         memory=memory(device), postload_seconds=time.monotonic()-started,
                         PDF_all_pages=len(doc['pages']), answer_in_selection=False,
                         persistent_full_source_feature_bytes=0)
            for qi, (q, packet) in enumerate(zip(doc['questions'], packets)):
                for fixed in (False, True):
                    check_deadline(deadline)
                    audit_start = time.perf_counter()
                    validated_signature = packet.signature()
                    if validated_signature != bank.signature:
                        raise AssertionError('Reusable document prefix identity changed')
                    sync(device)
                    audit_ms = (time.perf_counter()-audit_start)*1000
                    records.emit('call_started', kind='fixed_timing' if fixed else 'natural_answer',
                        document_id=doc['document_id'], question_id=q['question_id'], arm=arm,
                        cap=16 if fixed else 128, fixed=fixed)
                    torch.cuda.reset_peak_memory_stats(device)
                    sync(device)
                    begun = time.perf_counter()
                    (cache, logits), stages = query_prefill(engine, packet, bank, validated_signature)
                    sync(device)
                    first_ready = time.perf_counter()
                    trace = {}
                    tokens = decode(engine, packet, cache, logits, 16 if fixed else 128, fixed, deadline, trace)
                    sync(device)
                    done = time.perf_counter()
                    text = engine.tok.decode(tokens, skip_special_tokens=True)
                    raw = dict(document_id=doc['document_id'], question_id=q['question_id'], arm=arm,
                        fixed_generation_length=fixed, cap=16 if fixed else 128,
                        generated_length=len(tokens), truncated=(len(tokens)==128 if not fixed else False),
                        token_ids=tokens, text=text, query_ttft_ms=(first_ready-begun)*1000,
                        query_total_ms=(done-begun)*1000, **trace,
                        identity_audit_ms=audit_ms, query_wall_including_audit_ms=audit_ms+(done-begun)*1000,
                        **stages, no_gold_access=True, postload_seconds=time.monotonic()-started)
                    # Preserve answer/length/timing before potentially fallible extra audits.
                    records.emit('raw_answer', **raw)
                    counts['fixed' if fixed else 'natural'] += 1
                    records.emit('fixed_timing' if fixed else 'natural_answer',
                        **raw,
                        cold=(qi == 0), prefix_built_before_queries=bank is not None,
                        memory=memory(device), cache_bytes=tensor_bytes(cache),
                        actual_visual_count=len(packet.keep), source_visual_count=packet.source_visual_count,
                        query_prefill_length=packet.ids.shape[1]-(packet.boundary if bank else 0))
                    del cache, logits
            del packets, bank
    records.emit('complete', counts=counts, postload_seconds=time.monotonic()-started,
                 scientific_status='qualification only; no trained method and no official judge score')


def main():
    global STOP_FILE
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--prior-manifest', type=Path)
    parser.add_argument('--prior-attempt', type=Path)
    parser.add_argument('--documents', type=int, default=3)
    parser.add_argument('--postload-seconds', type=int, default=900)
    parser.add_argument('--execute', action='store_true', help='Explicit opt-in GPU execution')
    args = parser.parse_args()
    STOP_FILE = args.run_dir.resolve()/'STOP_REQUESTED'
    if not 1 <= args.documents <= 8 or not 1 <= args.postload_seconds <= 900:
        parser.error('Document and post-load wall budgets cannot exceed 8 / 900 seconds')
    records = Records(args.run_dir)
    if (args.run_dir/'execution_started.json').exists():
        raise RuntimeError('Existing attempt is immutable; use a new run-dir and keep previous evidence')
    manifest = json.loads(args.manifest.read_text())
    records.emit('cpu_audit', manifest=audit_manifest(manifest), backend=backend_audit(),
                 GPU_started=False, training=False)
    if not args.execute:
        return
    atomic_json(args.run_dir/'execution_started.json', dict(pid=os.getpid(), manifest_sha256=sha256(args.manifest)))
    try:
        execute(args, manifest, records)
    except Exception as exc:
        records.emit('stopped', error=repr(exc), traceback=traceback.format_exc(),
                     incomplete=True, must_not_claim_quality_or_cost_success=True)
        raise


if __name__ == '__main__':
    main()
