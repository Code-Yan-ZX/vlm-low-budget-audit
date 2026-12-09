"""Reserve unseen TAT-DQA reports and check the original numeric intervention on CPU."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from math import prod
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import selective_digit_context_run as digit
from scripts.rres_roi_readout import tatdqa_native_context_label_intake as history
from scripts.rres_roi_readout import tatdqa_numeric_confirmation_intake as original
from scripts.rres_roi_readout.stroke_filter_prepare import pin


ROOT = original.ROOT
PLAN = ROOT / 'cpu_tatdqa_numeric_reserve_prereg_20261203'
OUT = ROOT / 'cpu_tatdqa_numeric_reserve_optics_20261203'
DOC = Path(__file__).resolve().parents[3] / 'docs/rres_roi_tatdqa_numeric_reserve_20261203.md'
PREVIOUS = {
    'cpu_tatdqa_appended_label_band12_intake_20261203/report.json': 'physical_attempts',
    'cpu_tatdqa_appended_label_band12_affine_intake_20261203/report.json': 'results',
    'cpu_tatdqa_connected_native_reserve_intake_20261203_v2/report.json': 'attempts',
}
REPORT_LIMIT, METADATA_LIMIT = 16, 96
PILOT = original.pilot


def rank(value):
    return sha256(f'tatdqa-numeric-reserve-source-attribution-v1/{value}'.encode()).hexdigest()


def inventory():
    _, info, broad, deps, old = history.cohort()
    source = original.OUT / 'source/tatdqa_dataset_train.json'
    if sha(source) != original.QA_SHA256:
        raise ValueError('Original author TRAIN annotations changed')
    rows = read(source)
    uid_to_report = {row['doc']['uid']: original.name(row) for row in rows}
    previous_pdfs = {row['source_document'] for row in read(original.OUT / 'report.json')['physical_attempts']}
    previous_pdfs.update(row['source_document'] for row in read(PILOT.OUTPUT / 'report.json')['physical_candidates'])
    for relative, key in PREVIOUS.items():
        path = ROOT / relative
        deps.add(path)
        for row in read(path)[key]:
            parent = row['parent']
            known_uid = parent.split(':', 1)[-1].split('/', 1)[0]
            if name := row.get('source_document') or uid_to_report.get(known_uid):
                previous_pdfs.add(name)
            if row.get('identity'):
                broad.add(parent, row['identity'], str(path))
    dev = PILOT.source_intake.SOURCE / 'tatdqa_dataset_dev.json'
    if sha(dev) != PILOT.source_intake.FILES[dev.name]:
        raise ValueError('Original author DEV annotations changed')
    dev_names = {original.name(row) for row in read(dev)}
    deps.update((source, dev))
    return rows, dev_names, previous_pdfs, info, broad, deps, old


def distinct_roster(candidates):
    seen, rows = set(), []
    for entry in sorted(candidates):
        if entry[2] in seen:
            continue
        rows.append(entry)
        seen.add(entry[2])
    return rows[:REPORT_LIMIT]


def preregister(plan):
    rows, dev_names, excluded, _, _, deps, old = inventory()
    docs, eligible, clear = original.select_documents(rows, dev_names, excluded, METADATA_LIMIT)
    stats = Counter(author_docs=len(rows), initial_compatible_docs=eligible, after_report_exposure_filter=clear,
                    fixed_ocr_docs=len(docs), excluded_physical_reports=len(excluded))
    print('Metadata-only census', dict(stats), flush=True)
    with TemporaryDirectory(prefix='tatdqa-reserve-metadata-') as tmp:
        archive = original.PartialZip(Path(tmp))
        found = original.geometry_pass(archive, docs, dev_names, stats)
        ranked = [((doc in dev_names, *PILOT.format_rank(*pair), rank(parent)), parent, doc, member, page,
                   frame, words, pair, geometry) for _, parent, doc, member, page, frame, words, pair, geometry in found]
        budget_counts = Counter(prod(row[-1]['context_grid_hw']) + 16 for row in ranked)
        roster = distinct_roster(row for row in ranked if prod(row[-1]['context_grid_hw']) + 16 in (80, 86))
        if not roster:
            raise ValueError('No fixed 80/86-token geometry in the reserved metadata window')
        plan.mkdir(exist_ok=False)
        idx = Path(copy2(archive.index, plan / archive.index.name))
        ann = plan / 'author_ocr'
        ann.mkdir()
        for _, _, _, member, *_ in roster:
            source = Path(member).with_suffix('.json')
            (ann / source.name).write_bytes(archive.cache[source.as_posix()])
        receipts = dict(archive.reads)
    reports = [{'parent': row[1], 'report': row[2], 'in_author_dev_annotations': row[2] in dev_names,
                'original_question_ids': [field['id'] for field in row[7]], 'source_member': row[3]} for row in roster]
    save(plan / 'roster.json', {'counts': dict(stats), 'qualified_metadata_pages_before_unique_and_budget': len(found),
                                'actual_budget_by_metadata_page': dict(budget_counts),
                                'roster': roster, 'reports': reports, 'archive_metadata_receipts': receipts,
                                'repository_history': old, 'excluded_report_names': sorted(excluded),
                                'registered_scope': 'Up to 16 reports, one page per report, no replacement; author train',
                                'source_pdfs_read': 0, 'model_answers_read': 0})
    deps.update((idx, plan / 'roster.json', *ann.glob('*.json'), Path(copy2(__file__, plan / Path(__file__).name)),
                 Path(copy2(DOC, plan / DOC.name))))
    save(plan / 'freeze.json', {'files': [pin(path) for path in sorted(deps)]})
    print('Reserved distinct reports', len(roster), verify_freeze(plan), flush=True)


def optical_pair(entry, renderer, reader):
    parent, _, _, _, payload, _, pair, geometry, _ = entry
    with Image.open(BytesIO(payload)) as image:
        raw = image.convert('RGB')
    canvas, fit, origin, content = history.context_projection(raw.size, geometry, renderer)
    context, found_origin = renderer.canvas(raw, canvas, fit)
    if origin != found_origin:
        raise ValueError('Changed native whole-page registration')
    budget = canvas[0] * canvas[1] // 1024 + 16
    fields = []
    for field in pair:
        reference = field['value']['text']
        _, local, _ = digit.canvas(raw, context, fit, origin, field['layout'], reader, reference, renderer)
        projection = digit.native.project_box(digit.native.box_from_xywh(field['value']['bbox']),
                                                (0, 0, *raw.size), fit, origin)
        context_box = digit.ocr.tight_box(projection, content)
        whole_reading = digit.ocr.witness.transcribe(*reader, context.crop(context_box))
        failed_controls = not any(digit.ocr.exact(reference, result) for result in
                                  (whole_reading, local['ocr']['anchor_low']))
        eligible = local['moved_energy_fraction'] >= .75 and local['true_exact_confident'] and not local['sham_exact']
        fields.append({'original_id': field['id'], 'printed': reference, 'local': local, 'low_whole': whole_reading,
                       'low_whole_box': list(context_box), 'matched_restoration': eligible,
                       'not_exact_in_low_whole_or_local': failed_controls})
    return {'parent': parent, 'actual_visual_tokens': budget, 'fields': fields,
            'eligible': all(field['matched_restoration'] for field in fields),
            'strict': all(field['matched_restoration'] and field['not_exact_in_low_whole_or_local'] for field in fields)}


def optics(plan, out):
    digest = verify_freeze(plan)
    _, _, _, info, broad, deps, _ = inventory()
    roster = read(plan / 'roster.json')['roster']
    renderer = digit.native.frozen_renderer()
    reader_file, reader_deps = digit.ocr.model_files()
    reader = digit.ocr.recognizer(reader_file)
    with TemporaryDirectory(prefix='tatdqa-reserve-physical-') as temp:
        tmp = Path(temp)
        archive = original.PartialZip(tmp)
        if sha(archive.index) != sha(plan / archive.index.name):
            raise ValueError('Official archive index changed after metadata freeze')
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(archive.read, [row[3] for row in roster]))
        # JSON restores lists. Tuple ranks ensure deterministic comparison after the stage boundary.
        checked, attempts = PILOT.shortlist(archive, [tuple(row) for row in roster], info, broad, len(roster) + 1,
                                           tmp, reader)
        results = [optical_pair(row, renderer, reader) for row in checked]
        out.mkdir(exist_ok=False)
        (out / 'raw').mkdir()
        sources = out / 'source'
        sources.mkdir()
        for _, _, member, *_ in checked:
            (sources / Path(member).name).write_bytes(archive.cache[member])
        receipts = dict(archive.reads)
    retained = {row['parent'] for row in results if row['eligible'] and row['actual_visual_tokens'] in (80, 86)}
    rows, pairs, packets = PILOT.materialize(out, [row for row in checked if row[0] in retained])
    save(out / 'manifest.json', {'source_split': original.SPLIT, 'vlm_requests': 0, 'items': rows, 'pairs': pairs,
                                 'review_packets': packets, 'intake_plan_freeze_sha256': digest})
    save(out / 'report.json', {'preregistered_roster': digest, 'planned_reports': len(roster), 'source_readable': len(checked),
                               'matched_optics': len(retained), 'strict_both_low': sum(row['strict'] for row in results
                                                                                      if row['parent'] in retained),
                               'attempts': attempts, 'optical_results': results, 'archive_pdf_receipts': receipts,
                               'model_requests': 0, 'blind_original_semantics': 'pending'})
    deps.update((plan / 'freeze.json', plan / 'roster.json', *reader_deps, digit.native.RENDERER))
    deps.update(path for path in out.rglob('*') if path.is_file())
    save(out / 'freeze.json', {'files': [pin(path) for path in sorted(deps)]})
    print('Matched optics', len(retained), 'strict', sum(row['strict'] for row in results if row['parent'] in retained),
          'freeze', verify_freeze(out), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--plan', type=Path, default=PLAN)
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('mode', choices=('preregister', 'optics'))
    args = cli.parse_args()
    if args.mode == 'preregister':
        preregister(args.plan.resolve())
    else:
        optics(args.plan.resolve(), args.out.resolve())
