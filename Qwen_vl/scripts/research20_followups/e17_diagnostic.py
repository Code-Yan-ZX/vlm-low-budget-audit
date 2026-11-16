"""Read-only observation of frozen E17 dynamic retrieval; never a method score.

The wrapped retrieval returns the original tensor object untouched. Complete
scans are diagnostic and do not refresh shadow lazy anchors unless the frozen
predicate requests it. GPU execution is opt-in and fail-closed until the parent
queue is finished. Resume is per completed parent, retaining failed attempts.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import time
import traceback

import torch


EXPECTED_DECODER_SHA = '1067af394dd5de64c3167fc999926479624bfaddb2101970116675053c4ded45'
DONE_STATE = 'all_planned_queues_complete_requires_analysis'
SCHEMA = 'research20.e17.shadow_diagnostic.v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def jsonable(value):
    if isinstance(value, float) and not math.isfinite(value):
        return 'nan' if math.isnan(value) else ('+inf' if value > 0 else '-inf')
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value, *, replace=False):
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp.' + str(os.getpid()))
    with temporary.open('x') as handle:
        json.dump(jsonable(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def decode_calls(row):
    return max(0, len(row['token_ids']) - int(bool(row['truncated'])))


def choose_parent_count(completed):
    """Expansion depends only on opportunity count, never scores/hit rates."""
    if len(completed) < 3:
        return 3
    return 6 if sum(x['eligible_head_steps'] for x in completed[:3]) < 1000 else 3


def require_original_complete(original):
    path = Path(original) / 'coordination/supervisor_status.json'
    if not path.is_file():
        raise RuntimeError('Missing original supervisor completion status; diagnostic is blocked')
    value = json.loads(path.read_text())
    if value.get('state') != DONE_STATE:
        raise RuntimeError('Original GPU queues are not complete; diagnostic is blocked')
    return {'path': str(path.resolve()), 'sha256': sha(path), 'state': value['state']}


def row_from_db(original, item_id):
    db = sqlite3.connect((Path(original) / 'results.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('PRAGMA query_only=ON')
        found = db.execute('SELECT payload FROM calls WHERE phase=? AND item=? AND arm=? AND cap=? AND block=?',
                           ('bundle', item_id, 'i17_dynamic', 256, 0)).fetchall()
    finally:
        db.close()
    if len(found) != 1:
        raise RuntimeError(f'Exactly one completed bundle i17_dynamic row required: {item_id}')
    raw = found[0][0]
    row = json.loads(raw)
    if row.get('status') != 'complete' or row.get('fixed_generation_length'):
        raise RuntimeError('Reference row is not completed natural generation')
    return row, payload_sha(raw)


class ShadowLayer:
    """Tensor-only observer; all operations use detached copies or new outputs."""

    def __init__(self, decoder, keys, scaling, k):
        self.d = decoder
        self.k = int(k)
        self.keys = keys.detach().clone()
        self.h, self.n, self.dim = self.keys.shape
        if not 0 < self.k <= self.n:
            raise ValueError('Invalid retrieval K')
        self.scaling = scaling
        self.max_abs = self.keys.double().abs().amax(1)
        self.key_finite = torch.isfinite(self.keys).all((1, 2))
        self.key_normal = ((self.keys == 0) | (self.keys.float().abs() >= torch.finfo(torch.float32).tiny)).all((1, 2))
        self.key_safe = self.key_finite & self.key_normal
        self.anchor = None
        self.previous = None
        self.step = 0

    def _current(self, q, scores):
        d = self.d
        top = scores.topk(min(self.k + 1, self.n), dim=-1)
        selected = top.indices[:, :self.k].sort(-1).values
        low = top.values[:, self.k-1].double()
        high = top.values[:, self.k].double() if self.k < self.n else torch.full_like(low, -torch.inf)
        gap = torch.nextafter(low-high, torch.full_like(low, -torch.inf)) if self.k < self.n else torch.full_like(low, torch.inf)
        error, safe = d._retrieval_error_bound(q, self.max_abs, self.scaling)
        scale = torch.tensor(self.scaling, device=q.device, dtype=torch.float32).double().abs()
        absolute = d._positive_sum_upper(d._up(q.double().abs()*self.max_abs))
        magnitude = d._up(absolute*scale)
        flags = dict(query_finite=torch.isfinite(q).all(-1),
                     query_normal_or_zero=((q == 0) | (q.abs() >= torch.finfo(torch.float32).tiny)).all(-1),
                     keys_finite=self.key_finite, keys_normal_or_zero=self.key_normal,
                     error_finite=torch.isfinite(error),
                     absolute_sum_safe=absolute < torch.finfo(torch.float32).max/4,
                     scaled_magnitude_safe=magnitude < torch.finfo(torch.float32).max/4,
                     scores_finite=torch.isfinite(scores).all(-1))
        return dict(q=q.detach().clone(), scores=scores.detach().clone(), selected=selected,
                    gap=gap, boundary_selected=low, boundary_unselected=high,
                    raw_error=error, error=torch.where(safe, error, torch.inf), safe=safe,
                    step=torch.full((self.h,), self.step, device=q.device, dtype=torch.long),
                    absolute_sum_upper=absolute, scaled_magnitude_upper=magnitude, flags=flags)

    def _reference(self, current, ref):
        d = self.d
        movement = d._retrieval_movement_bound(current['q'], ref['q'], self.max_abs, self.scaling)
        bound = d._up(2*d._positive_sum_upper(torch.stack([movement, ref['error'], current['raw_error']], -1)))
        stable = ((bound < ref['gap']) & current['safe'] & self.key_safe & torch.isfinite(bound))
        old_mask = torch.zeros((self.h, self.n), device=movement.device, dtype=torch.bool)
        new_mask = torch.zeros_like(old_mask)
        old_mask.scatter_(1, ref['selected'], True)
        new_mask.scatter_(1, current['selected'], True)
        overlap = (old_mask & new_mask).sum(-1)
        changes = current['scores'].double()-ref['scores'].double()
        drift = changes.abs().amax(-1)
        centered = (changes.amax(-1)-changes.amin(-1))/2
        current_scores = current['scores'].double()
        margin = (current_scores.masked_fill(~old_mask, torch.inf).amin(-1)
                  - current_scores.masked_fill(old_mask, -torch.inf).amax(-1))
        values = dict(age=self.step-ref['step'],
                      set_equal=(overlap == self.k), intersection=overlap,
                      jaccard=overlap.double()/(2*self.k-overlap),
                      stored_gap_lower=ref['gap'], boundary_selected=ref['boundary_selected'],
                      boundary_unselected=ref['boundary_unselected'], boundary_tie=ref['boundary_selected'] == ref['boundary_unselected'],
                      movement_B=movement, error_old=ref['error'], error_new=current['raw_error'],
                      certified_bound=bound, certified=stable,
                      no_rounding_diagnostic=ref['gap'] > 2*movement,
                      observed_drift_oracle=ref['gap'] > 2*drift,
                      actual_max_logit_drift=drift, actual_centered_drift=centered,
                      old_set_current_margin=margin, bound_finite=torch.isfinite(bound),
                      anchor_error_finite=torch.isfinite(ref['error']))
        return stable, {name: value.detach().cpu().tolist() for name, value in values.items()}

    def observe(self, q, keys, scaling, scores):
        if tuple(q.shape) != (self.h, self.dim) or tuple(keys.shape) != (self.h, self.n, self.dim):
            raise ValueError('Layer/head/dimension changed during diagnostic')
        # Bitwise comparison also permits unchanged non-finite banks to be
        # recorded as unsafe, instead of failing merely because NaN != NaN.
        same_bank = torch.equal(keys.contiguous().view(torch.uint8), self.keys.contiguous().view(torch.uint8))
        if float(scaling) != float(self.scaling) or not same_bank:
            raise ValueError('Original visual retrieval bank changed')
        current = self._current(q, scores)
        stable = torch.zeros(self.h, device=q.device, dtype=torch.bool)
        references = {}
        for label, ref in (('shadow_anchor', self.anchor), ('previous_query', self.previous)):
            if ref is not None:
                pred, references[label] = self._reference(current, ref)
                if label == 'shadow_anchor':
                    stable = pred
        flags = {name: value.cpu().tolist() for name, value in current['flags'].items()}
        selected = current['selected'].cpu().tolist()
        cur_values = {name: current[name].cpu().tolist() for name in
                      ('gap', 'boundary_selected', 'boundary_unselected', 'raw_error', 'absolute_sum_upper', 'scaled_magnitude_upper')}
        stable_list = stable.cpu().tolist()
        rows = []
        for head in range(self.h):
            safety = {name: value[head] for name, value in flags.items()}
            refs = {}
            for name, values in references.items():
                record = {field: value[head] for field, value in values.items()}
                record['unsafe_reasons'] = [name for name, passed in safety.items() if not passed]
                if not record['bound_finite']:
                    record['unsafe_reasons'].append('bound_nonfinite')
                if not record['anchor_error_finite']:
                    record['unsafe_reasons'].append('stored_anchor_error_nonfinite')
                refs[name] = record
            rows.append(dict(head=head, decode_step=self.step, eligible=self.anchor is not None,
                mandatory_first_scan=self.anchor is None, shadow_certified=stable_list[head],
                shadow_refresh=not stable_list[head], references=refs, safety=safety,
                current={name: value[head] for name, value in cur_values.items()},
                current_selection_sha256=payload_sha(json.dumps(selected[head], separators=(',', ':')))))
        # The diagnostic full scan NEVER unconditionally resets the lazy anchor.
        if self.anchor is None:
            self.anchor = {name: current[name].clone() for name in
                           ('q', 'scores', 'selected', 'gap', 'boundary_selected', 'boundary_unselected', 'error', 'step')}
        else:
            refresh = ~stable
            for name in self.anchor:
                self.anchor[name][refresh] = current[name][refresh]
        self.previous = {name: current[name].clone() for name in self.anchor}
        self.step += 1
        return rows


class Collector:
    def __init__(self, decoder, layers, heads, dim, k, path, metadata):
        self.decoder, self.layers, self.heads, self.dim, self.k = decoder, layers, heads, dim, k
        self.path, self.metadata = Path(path), metadata
        self.bank = {}
        self.calls = 0
        self.counts = Counter()
        self.diag_ms = 0.
        self.handle = self.path.open('x')

    def capture(self, q, keys, scaling, scores):
        if q.device.type == 'cuda':
            torch.cuda.synchronize(q.device)
        begun = time.perf_counter()
        layer = self.calls % self.layers
        step = self.calls // self.layers
        if q.shape != (self.heads, self.dim) or keys.shape[0] != self.heads or keys.shape[2] != self.dim:
            raise ValueError('Unexpected grouped-query dimensions; cannot infer layer traversal')
        if layer not in self.bank:
            self.bank[layer] = ShadowLayer(self.decoder, keys, scaling, self.k)
        if self.bank[layer].step != step:
            raise ValueError('Non-round-robin layer execution is unsupported')
        rows = self.bank[layer].observe(q, keys, scaling, scores)
        violation = False
        for row in rows:
            row.update(self.metadata, layer=layer, n_visual=keys.shape[1], k=self.k,
                       scaling_float32=float(torch.tensor(scaling, dtype=torch.float32)))
            self.counts['total_head_steps'] += 1
            self.counts['eligible_head_steps'] += int(row['eligible'])
            self.counts['mandatory_head_steps'] += int(row['mandatory_first_scan'])
            self.counts['shadow_certified_head_steps'] += int(row['shadow_certified'])
            for reference, values in row['references'].items():
                for name in ('set_equal', 'certified', 'no_rounding_diagnostic', 'observed_drift_oracle', 'boundary_tie'):
                    self.counts[f'{reference}:{name}'] += int(values[name])
                self.counts[f'{reference}:unsafe'] += bool(values['unsafe_reasons'])
                for reason in values['unsafe_reasons']:
                    self.counts[f'{reference}:unsafe:{reason}'] += 1
                signature = ''.join(str(int(values[name])) for name in
                                    ('set_equal', 'certified', 'no_rounding_diagnostic', 'observed_drift_oracle'))
                self.counts[f'{reference}:joint_set_cert_noround_observed:{signature}'] += 1
                self.counts[f'{reference}:certified_and_set_changed'] += int(values['certified'] and not values['set_equal'])
                violation |= values['certified'] and not values['set_equal']
            self.handle.write(json.dumps(jsonable(row), ensure_ascii=False, allow_nan=False) + '\n')
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.calls += 1
        if q.device.type == 'cuda':
            torch.cuda.synchronize(q.device)
        self.diag_ms += (time.perf_counter()-begun)*1000
        if violation:
            raise AssertionError('Certified per-head set identity failed; diagnostic rows retained')

    def close(self):
        if not self.handle.closed:
            self.handle.flush()
            os.fsync(self.handle.fileno())
            self.handle.close()


@contextmanager
def observe_retrieval(decoder, collector):
    original = decoder._retrieval_logits
    def wrapped(q, keys, scaling):
        result = original(q, keys, scaling)
        collector.capture(q, keys, scaling, result)
        return result
    decoder._retrieval_logits = wrapped
    try:
        yield
    finally:
        decoder._retrieval_logits = original


def make_protocol(original, completion):
    from scripts.research20 import decoder
    from scripts.research20.audit_sources import model_identity
    freeze_path = original/'freeze_bundle.json'
    frozen = json.loads(freeze_path.read_text())
    if sha(decoder.__file__) != EXPECTED_DECODER_SHA:
        raise ValueError('Diagnostic must be reviewed for changed decoder source')
    for name, digest in frozen['files'].items():
        if sha(name) != digest:
            raise ValueError(f'Original frozen input/source changed: {name}')
    identity = model_identity()
    if identity != frozen['model_identity']:
        raise ValueError('Original model checkpoint metadata/stat/runtime identity changed')
    manifest = json.loads((original/'manifest.json').read_text())
    items = manifest['bundles'][:6]
    if len(items) != 6 or len({x['parent_id'] for x in items}) != 6:
        raise ValueError('Six independent bundle parents in fixed order required')
    rows = []
    for item in items:
        row, digest = row_from_db(original, item['item_id'])
        if row['image_sha256'] != item['image_sha256']:
            raise ValueError('Reference image identity differs')
        rows.append(dict(item_id=item['item_id'], parent_id=item['parent_id'], image_sha256=item['image_sha256'],
                         raw_payload_sha256=digest, cap=256, phase='bundle', arm='i17_dynamic'))
    files = dict(frozen['files'])
    files[str(freeze_path.resolve())] = sha(freeze_path)
    for path in (Path(__file__), Path(__file__).with_name('test_e17_diagnostic.py'), Path(__file__).with_name('E17_README.md')):
        files[str(path.resolve())] = sha(path)
    return dict(schema=SCHEMA, original_run=str(original.resolve()), original_completion=completion,
                original_freeze_sha256=sha(freeze_path), files=files, model_identity=identity, items=rows,
                selection='First 3 manifest bundle parents; expand to first 6 only if eligible head-steps < 1000',
                min_eligible=1000, cap=256, answer_used_in_inference=False, confirmation_used=False,
                diagnostic_only=True, trajectory='native natural generation; exact saved i17_dynamic identity required',
                cost_scope='All capture/recompute/serialization cost is diagnostic process cost, never deployment latency')


def load_or_create_protocol(original, out, completion):
    current = make_protocol(original, completion)
    target = out/'protocol.json'
    if target.exists():
        previous = json.loads(target.read_text())
        # Completion status could gain analysis metadata after queue completion.
        for field in ('files', 'items', 'model_identity', 'original_run', 'schema'):
            if previous[field] != current[field]:
                raise RuntimeError(f'Resume identity changed: {field}; choose a new output directory')
        selected = previous
    else:
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise RuntimeError('Output directory exists without protocol; preserve it and choose a new directory')
        current['created_utc'] = now()
        write_json(target, current)
        selected = current
    for name, digest in selected['files'].items():
        path = Path(name)
        if path.suffix in ('.py', '.json', '.sh', '.md'):
            dest = out/'source_snapshot'/str(path.resolve()).lstrip('/')
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if sha(dest) != digest:
                    raise RuntimeError(f'Archived source/input changed: {dest}')
            else:
                shutil.copy2(path, dest)
                if sha(dest) != digest:
                    raise RuntimeError(f'Source changed during snapshot: {path}')
    return selected


def validate_completed(folder, reference_sha):
    path = folder/'complete.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if row['reference_payload_sha256'] != reference_sha or not row['identity_gate_passed']:
        raise RuntimeError('Completed diagnostic reference/gate changed')
    for name, digest in row['artifact_sha256'].items():
        if sha(folder/name) != digest:
            raise RuntimeError('Completed diagnostic artifact changed')
    return row


def run_item(engine, item, original, out, protocol):
    from scripts.research20 import common, decoder, execution, catalog
    from scripts.context_substitution.run import other_compute_pids
    reference, reference_sha = row_from_db(original, item['item_id'])
    folder = out/'parents'/item['item_id']
    done = validate_completed(folder, reference_sha)
    if done is not None:
        return done
    before = other_compute_pids()
    if before:
        raise RuntimeError(f'Other GPU compute present; defer diagnostic: {before}')
    attempt = folder/'attempts'/str(time.time_ns())
    attempt.mkdir(parents=True)
    collector = None
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        cfg = engine.text.config
        layer_count = len(engine.text.layers)
        heads = int(cfg.num_key_value_heads)
        dim = int(getattr(cfg, 'head_dim', cfg.hidden_size//cfg.num_attention_heads))
        metadata = dict(schema=SCHEMA, item_id=item['item_id'], parent_id=item['parent_id'],
                        image_sha256=item['image_sha256'], phase='bundle', cap=256,
                        reference_payload_sha256=reference_sha, source_decoder_sha256=EXPECTED_DECODER_SHA,
                        source_diagnostic_sha256=sha(__file__), diagnostic_only=True)
        collector = Collector(decoder, layer_count, heads, dim, 256, attempt/'head_steps.jsonl', metadata)
        with torch.inference_mode(), observe_retrieval(decoder, collector):
            actual = execution.run(engine, common.public_item(item), catalog.ARMS['i17_dynamic'], 256, False)
        collector.close()
        write_json(attempt/'actual_prediction.json', actual)
        expected_calls = decode_calls(reference)
        identity = dict(token_ids_equal=actual['token_ids'] == reference['token_ids'],
                        text_equal=actual['text'] == reference['text'],
                        truncated_equal=actual['truncated'] == reference['truncated'],
                        traversal_complete=collector.calls == expected_calls*layer_count,
                        expected_decode_calls=expected_calls, captured_layer_calls=collector.calls,
                        expected_eligible_head_steps=max(0, expected_calls-1)*layer_count*heads,
                        captured_eligible_head_steps=collector.counts['eligible_head_steps'])
        identity['eligible_count_equal'] = identity['expected_eligible_head_steps'] == identity['captured_eligible_head_steps']
        identity['gate_passed'] = all(identity[k] for k in ('token_ids_equal', 'text_equal', 'truncated_equal', 'traversal_complete', 'eligible_count_equal'))
        write_json(attempt/'identity_gate.json', identity)
        after = other_compute_pids()
        resource = dict(process_wall_seconds=time.perf_counter()-start, observer_ms=collector.diag_ms,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(), other_compute_before=before,
                        other_compute_after=after, contaminated=bool(before or after),
                        deployment_timing_eligible=False, natural_eos_forward_included=not reference['truncated'])
        write_json(attempt/'resource.json', resource)
        if not identity['gate_passed']:
            raise AssertionError('Native natural i17_dynamic identity failed; excluded from summary')
        if after:
            raise RuntimeError('Other GPU activity appeared; attempt retained but not accepted')
        artifacts = {str(path.relative_to(folder)): sha(path) for path in attempt.iterdir() if path.is_file()}
        result = dict(item_id=item['item_id'], parent_id=item['parent_id'], reference_payload_sha256=reference_sha,
                      identity_gate_passed=True, diagnostic_only=True, completed_utc=now(),
                      decode_calls=expected_calls, natural_tokens=len(actual['token_ids']),
                      eligible_head_steps=collector.counts['eligible_head_steps'], counts=dict(collector.counts),
                      resource=resource, artifact_sha256=artifacts)
        write_json(folder/'complete.json', result)
        return result
    except Exception:
        if collector is not None:
            collector.close()
        write_json(attempt/'failure.json', dict(time=now(), traceback=traceback.format_exc(),
                   process_wall_seconds=time.perf_counter()-start, reference_payload_sha256=reference_sha,
                   included_in_summary=False, captured_layer_calls=collector.calls if collector else 0,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), diagnostic_only=True))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--execute', action='store_true', help='Opt in to GPU; all parent queues must already be complete')
    args = parser.parse_args()
    original, out = Path(args.original_run).resolve(), Path(args.output).resolve()
    if original == out or original in out.parents and 'audits' not in out.relative_to(original).parts and 'followups' not in out.relative_to(original).parts:
        raise ValueError('Output must be a distinct followups/audits folder or outside the original run')
    if not args.execute:
        print(json.dumps(dict(state='planned_not_executed', schema=SCHEMA, original_run=str(original), output=str(out),
                              gpu_started=False, requires='--execute and completed original supervisor and exclusive GPU')))
        return
    completion = require_original_complete(original)
    from scripts.context_substitution.run import other_compute_pids
    from scripts.paired_pruning import runtime as native
    if other_compute_pids():
        raise RuntimeError('Other GPU compute is present; defer diagnostic')
    protocol = load_or_create_protocol(original, out, completion)
    manifest = json.loads((original/'manifest.json').read_text())
    items = manifest['bundles'][:6]
    activity = out/'activities'/str(time.time_ns())
    activity.mkdir(parents=True)
    process_start = time.perf_counter()
    loaded = None
    rows = []
    write_json(activity/'start.json', dict(pid=os.getpid(), started_utc=now(), state='loading',
               protocol_sha256=sha(out/'protocol.json'), original_completion=completion))
    try:
        engine = native.load_engine()
        loaded = time.perf_counter()
        index = 0
        while index < choose_parent_count(rows):
            require_original_complete(original)
            rows.append(run_item(engine, items[index], original, out, protocol))
            index += 1
            write_json(out/'status.json', dict(state='running', pid=os.getpid(), completed=len(rows),
                       target=choose_parent_count(rows), eligible_head_steps=sum(x['eligible_head_steps'] for x in rows),
                       updated_utc=now(), diagnostic_only=True), replace=True)
        counts = Counter()
        for row in rows:
            counts.update(row['counts'])
        for name, digest in protocol['files'].items():
            if sha(name) != digest:
                raise RuntimeError(f'Frozen source/input changed during diagnostic: {name}')
        write_json(activity/'summary.json', dict(state='complete', parents=rows, counts=dict(counts),
                   expansion_triggered=len(rows) == 6, diagnostic_only=True, uncertainty_unit='parent image',
                   inference='Oracle conditions describe potential only; no deployment speed or quality claim'))
        write_json(out/'status.json', dict(state='complete', pid=os.getpid(), completed=len(rows),
                   eligible_head_steps=sum(x['eligible_head_steps'] for x in rows),
                   latest_summary=str(activity/'summary.json'), diagnostic_only=True, updated_utc=now()), replace=True)
    except Exception:
        write_json(activity/'failure.json', dict(time=now(), traceback=traceback.format_exc(), completed_parents=len(rows)))
        write_json(out/'status.json', dict(state='failed_incomplete', pid=os.getpid(), completed=len(rows),
                   updated_utc=now(), latest_attempt=str(activity)), replace=True)
        raise
    finally:
        write_json(activity/'resource.json', dict(model_load_seconds=None if loaded is None else loaded-process_start,
                   process_wall_seconds=time.perf_counter()-process_start, completed_parents=len(rows),
                   diagnostic_only=True, deployment_timing_eligible=False))


if __name__ == '__main__':
    main()
