"""Conservative import of exposed, protocol-matched historical QA only.

Old latency is never a new timing. No old database or source is modified.
The native preparation/generation equivalences below were source-reviewed;
the current full/native token-identity gate is additionally required.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import sqlite3
import time

from scripts.paired_pruning.artifacts import atomic_json, sha256
from . import common, data, catalog

QWEN = Path(__file__).resolve().parents[2]
CONTEXT = QWEN/'outputs/context_substitution/run_20261116'
BROAD = QWEN/'outputs/student_broad/run_20261113_v2'
BASE = QWEN/'outputs/paired_pruning/run_20261111/protocol.json'


def _json(path):
    return json.loads(Path(path).read_text())


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _native_gate(run):
    """Accept only a completed current-run identity gate, or the native benchmark.

    A failed batching gate does not invalidate its separate single-request gate.
    The benchmark's source launch hashes must still match current common.py.
    """
    gate = Path(run)/'native_gates.json'
    if gate.exists():
        value = _json(gate)
        rows = [r for r in value.get('rows', []) if r.get('check') in ('full', 'uniform')]
        if value.get('complete') and len(rows) >= 6 and all(r['passed'] for r in rows):
            frozen = Path(run)/'freeze_pilot.json'
            if frozen.exists():
                files = _json(frozen)['files']
                key = str(Path(common.__file__).resolve())
                if files.get(key) == sha256(key):
                    return dict(path=str(gate), sha256=sha256(gate), source_freeze_sha256=sha256(frozen))
    directory = QWEN/'outputs/research20/benchmark_20261116_v1'
    gate = directory/'benchmark.json'; launch = directory/'launch.json'
    if gate.exists() and launch.exists():
        value = _json(gate); sources = _json(launch)['source']
        key = str(Path(common.__file__).resolve())
        if value.get('all_native_pass') and sources.get(key) == sha256(key):
            return dict(path=str(gate), sha256=sha256(gate), source_freeze_sha256=sha256(launch))
    raise ValueError('No completed, unchanged-source single-request native token-identity gate')


def _model_identity(protocol):
    """Check all frozen metadata, exact local model snapshot and weight stats."""
    base = _json(BASE)
    for field in ('model_metadata_sha256', 'model_weight_stat'):
        if protocol[field] != base[field]:
            raise ValueError(f'Historical {field} differs from the frozen native baseline')
    configured = os.environ.get('QWEN3_VL_8B_MODEL_PATH', 'Qwen/Qwen3-VL-8B-Instruct')
    if Path(configured).exists():
        resolved = Path(configured).resolve()
    else:
        from huggingface_hub import snapshot_download
        resolved = Path(snapshot_download(configured, local_files_only=True)).resolve()
    if resolved != Path(base['model_path']).resolve():
        raise ValueError('Current model configuration resolves to a different local snapshot')
    for path, expected in protocol['model_metadata_sha256'].items():
        if sha256(path) != expected:
            raise ValueError(f'Model metadata changed: {path}')
    for path, expected in protocol['model_weight_stat'].items():
        stat = Path(path).stat()
        if dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns) != expected:
            raise ValueError(f'Model weights changed: {path}')
    import torch, transformers
    from PIL import __version__ as pillow
    actual = dict(torch=torch.__version__, transformers=transformers.__version__, pillow=pillow)
    if any(protocol['environment'].get(k) != v for k, v in actual.items()):
        raise ValueError('Historical/current torch, transformers or Pillow version mismatch')
    return dict(model_path=str(resolved), model_metadata_sha256=protocol['model_metadata_sha256'],
                model_weight_stat=protocol['model_weight_stat'], environment=actual)


def _source(kind):
    run = CONTEXT if kind == 'context' else BROAD
    protocol = _json(run/'protocol.json'); identity = _model_identity(protocol)
    if kind == 'context':
        from scripts.context_substitution.run import verify
        verify(protocol)
        frozen = run/'protocol.json'; db = run/'results.sqlite'
        rows = [r for s in _json(run/'manifest.json')['datasets'].values() for r in s['screen']]
    else:
        from scripts.paired_pruning.evaluate import json_hash
        freeze = _json(run/'freeze.json')
        if json_hash({k:v for k,v in freeze.items() if k != 'freeze_sha256'}) != freeze['freeze_sha256']:
            raise ValueError('Historical broad freeze identity changed')
        # The full broad archive contains gigabytes of unrelated image/TSV
        # data. Validate its frozen inference sources/configs/manifests here;
        # every actually imported raster is separately hash-checked below.
        dataset_suffixes = {'.tsv','.csv','.parquet','.jpg','.jpeg','.png','.webp','.bmp','.gif'}
        verified = 0
        for path, expected in freeze['files'].items():
            if Path(path).suffix.lower() in dataset_suffixes: continue
            if sha256(path) != expected:
                raise ValueError(f'Historical frozen source/config changed: {path}')
            verified += 1
        identity['verified_source_config_files'] = verified
        identity['dataset_verification'] = 'frozen manifest plus SHA256 of each imported raster; unrelated dataset archives not reread'
        if (protocol['n'], protocol['k'], protocol['max_new_tokens']) != (1024,256,128):
            raise ValueError('Historical broad token/generation budget differs')
        frozen = run/'freeze.json'; db = run/'evaluation/predictions.sqlite3'
        rows = [r for s in _json(run/'manifest.json')['datasets'].values() for r in s['items']]
        identity['freeze_id'] = freeze['freeze_sha256']
    connection = sqlite3.connect(f'file:{db.resolve()}?mode=ro', uri=True)
    if connection.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
        connection.close(); raise ValueError('Historical database quick_check failed')
    return dict(kind=kind, run=run, protocol=protocol, rows={(r['dataset'], str(r['item_id'])):r for r in rows},
        connection=connection, identity=identity, provenance=dict(source_run=str(run),
            source_database=str(db), source_database_sha256=sha256(db),
            source_freeze_path=str(frozen), source_freeze_sha256=sha256(frozen),
            source_manifest_sha256=sha256(run/'manifest.json'), model=identity))


def _match(source, item, old_arm, new_arm):
    old = source['rows'].get((item['dataset'], str(item['item_id'])))
    if old is None:
        raise ValueError('Item absent from the historical exposed QA manifest')
    for field in ('parent_id', 'image_sha256', 'question'):
        if old[field] != item[field]:
            raise ValueError(f'Historical/current item {field} mismatch')
    if sha256(item['image_path']) != item['image_sha256']:
        raise ValueError('Current image bytes do not match the frozen image identity')
    if source['kind'] == 'context':
        old_message = common.old.message_for(common.old.public_item(old))
    else:
        from scripts.student_broad import runtime as broad
        old_message = broad.message_for(broad.public_item(old))
    current_message = common.message_for(common.public_item(item))
    if old_message != current_message:
        raise ValueError('Rendered image/text prompt differs from the historical native prompt')
    connection = source['connection']
    if source['kind'] == 'context':
        values = connection.execute("SELECT payload FROM calls WHERE phase='screen' AND item=? AND arm=? AND cap=128 AND block=0",
                                    (str(item['item_id']), old_arm)).fetchall()
    else:
        values = connection.execute('SELECT payload FROM predictions WHERE dataset=? AND item_id=? AND arm=?',
                                    (item['dataset'], str(item['item_id']), old_arm)).fetchall()
    if len(values) != 1:
        raise ValueError('Exactly one matching natural-EOS historical prediction is required')
    raw = json.loads(values[0][0]); count = 1024 if new_arm == 'full' else 256
    source_count = 256 if new_arm == 'rres' else 1024
    if raw.get('actual_visual_count') != count or raw.get('source_visual_count') != source_count:
        raise ValueError('Actual visual count or source grid does not match current arm')
    if raw.get('ds_lengths') != [count]*3 or raw.get('fixed_generation_length', False):
        raise ValueError('DeepStack alignment or natural-EOS contract differs')
    audit = raw.get('audit', raw)
    if not audit.get('fresh_kv') or audit.get('answer_in_selection', True):
        raise ValueError('Historical answer-free fresh native KV audit unavailable')
    if not (raw.get('native_positions') or audit.get('positions_preserved')):
        raise ValueError('Historical native position audit unavailable')
    if source['kind'] == 'broad':
        if raw.get('freeze_sha256') != source['identity']['freeze_id'] or raw.get('max_new_tokens') != 128:
            raise ValueError('Prediction freeze or max generation budget differs')
        if new_arm.startswith('bag'):
            checkpoint = source['protocol']['checkpoints'][old_arm]
            expected = QWEN/f'outputs/paired_pruning/run_20261111/checkpoints/bag_rank__seed_{new_arm[3:]}.pt'
            if Path(checkpoint['path']).resolve() != expected.resolve() or sha256(expected) != checkpoint['sha256']:
                raise ValueError('Student checkpoint path/SHA differs')
        if new_arm == 'eadp':
            # The current adapter must use the same full instruction embedding
            # API. A formerly found unbatched [D]/[T,D] implementation is refused.
            from . import execution
            if 'engine.instruction_embeds(' not in inspect.getsource(execution.select):
                raise ValueError('Current EADP selector lacks reviewed native instruction_embeds convention')
    if not isinstance(raw.get('text'), str) or not isinstance(raw.get('token_ids'), list) or len(raw['token_ids']) > 128:
        raise ValueError('Historical raw generation is missing or outside budget')
    return raw, current_message


def import_matching(store, manifest, run_dir):
    """Import safe reference QA without overwriting existing rows; return audit."""
    run = Path(run_dir); rejected = Counter(); imported = Counter(); skipped = 0
    source_failures = {}; sources = {}
    try:
        gate = _native_gate(run)
    except Exception as error:
        return dict(imported_count=0, imported={}, rejected={'native_gate':str(error)},
                    historical_timing_imported=False)
    for kind in ('context', 'broad'):
        try: sources[kind] = _source(kind)
        except Exception as error: source_failures[kind] = str(error)
    try:
        for dataset, splits in manifest['datasets'].items():
            kind = 'broad' if dataset in ('AI2D_TEST','ChartQA_TEST','POPE') else 'context'
            mappings = [('full1024','full'),('rres256','rres')] if kind == 'context' else [
                ('full','full'),('rres512','rres'),('b1','eadp'),
                *[(f'bag_rank__seed_{seed}',f'bag{seed}') for seed in (11,23,37)]]
            for item in splits['screen']:
                for old_arm, new_arm in mappings:
                    if store.has('screen', item['item_id'], new_arm, 128, 0):
                        skipped += 1; continue
                    if kind not in sources:
                        rejected[f'{kind}: source verification failed'] += 1; continue
                    try:
                        raw, message = _match(sources[kind],item,old_arm,new_arm)
                        score, details = data.score(item, raw['text'])
                        provenance = dict(sources[kind]['provenance'], source_arm=old_arm,
                            source_prediction_sha256=_digest(raw), source_score=raw.get('score'),
                            native_generation_gate=gate, importer_sha256=sha256(__file__),
                            reviewed_equivalence='same fixed-res RGB raster, prompt, source grid, native V/3DS/mRoPE, greedy natural EOS; current score recomputed')
                        row = {k:raw[k] for k in ('text','token_ids','truncated','actual_visual_count','source_visual_count','ds_lengths','keep_idx') if k in raw}
                        row.update(dataset=dataset, item_id=item['item_id'], parent_id=item['parent_id'],
                            image_sha256=item['image_sha256'], score=score, score_details=details,
                            status='complete', historical_import=True, provenance=provenance,
                            arm_config=catalog.ARMS[new_arm], public_prompt_sha256=hashlib.sha256(message[-1]['value'].encode()).hexdigest(),
                            elapsed_ms=0., wall_seconds_including_audit=0., newly_executed_model_calls=0,
                            historical_elapsed_ms=raw.get('elapsed_ms',raw.get('cached_generation_ms')),
                            quality_context_cache_used=True, fresh_request=False,
                            cost_scope='Historical matching QA only; no new inference and no timing imported',
                            contaminated=False, training_samples='historical frozen student' if new_arm.startswith('bag') else 0)
                        store.put('screen',item['item_id'],new_arm,row,128,0)
                        imported[f'{dataset}/{new_arm}'] += 1
                    except Exception as error:
                        rejected[f'{kind}/{new_arm}: {error}'] += 1
    finally:
        for source in sources.values(): source['connection'].close()
    audit = dict(imported_count=sum(imported.values()), imported=dict(imported),
        existing_rows_untouched=skipped, rejected=dict(rejected), source_verification_failures=source_failures,
        historical_timing_imported=False, importer_sha256=sha256(__file__), time=time.time())
    atomic_json(run/f'history_import_{time.time_ns()}.json',audit)
    return audit
