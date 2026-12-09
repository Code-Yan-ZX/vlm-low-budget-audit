"""Audit old official DocVQA_VAL numeric question supply without reading model answers."""

from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import md5, sha256
from itertools import combinations
from pathlib import Path
import re
from shutil import copy2
import unicodedata

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.stroke_filter_prepare import pin


HERE = Path(__file__).resolve().parents[2]
EXPERIMENTS = Path('/media/disk2/YZX/research/EADP/Qwen_vl/outputs')
ARCHIVE = EXPERIMENTS / 'student_full'
SOURCE = Path('/media/disk2/YZX/LMUData/DocVQA_VAL.tsv')
WITNESS = EXPERIMENTS / 'student_full_aux/independent_full_audit.json'
OUTPUT = HERE / 'outputs/rres_roi_readout/cpu_docvqa_legacy_val_field_supply_20261203'
VLM_MD5 = 'd5ee77e1926ff10690d469c56b73eabf'
NUMBER = re.compile(r'(?P<currency>[$€£])?\s*(?P<coefficient>[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?P<unit>%|percent|ml|kg|lb|g|mg|km|mi|cm|mm|hz|khz|mhz|mmhg|mph|ppm|degrees?|°[cf]?)?', re.I)
DIRECT = re.compile(r'^(what|which|how many|how much)\b', re.I)
YEAR = re.compile(r'\b(what year|which year|date of|when was|calendar date|what is the date)\b', re.I)
IDENTIFIER = re.compile(r'\b(phone|telephone|fax|zip|postal|serial|invoice|identification|registration|catalog|issue|chapter|page|item|file|account|reference|model|form|lot|document|table|figure)\s+(?:number|no\.?|id|code)\b|\b(ordinal|extension number|area code)\b', re.I)
INFERRED = re.compile(r'\b(sum of|divide[ds]?|times more|difference between|average of|calculate|add the|in alphabetical order|how many times|third largest|highest|lowest|total number of times)\b', re.I)
FINANCE = re.compile(r'\b(cost|price|paid|payable|dollars?|payment|purchase|revenue|budget|tax(es)?|interest rate|invoice|income|salar(y|ies)|stock|financial|fee|charges|billed|balance|credit|profit|earnings|expense|money|gross|net income)\b', re.I)


def source_hashes(path):
    h256, hmd5 = sha256(), md5(usedforsecurity=False)
    with path.open('rb') as f:
        for data in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h256.update(data)
            hmd5.update(data)
    return h256.hexdigest(), hmd5.hexdigest()


def value(answer):
    text = unicodedata.normalize('NFKC', answer).strip().lower().replace('−', '-')
    match = NUMBER.fullmatch(text)
    if not match:
        return None
    currency, coefficients, unit = match.groups()
    number = Decimal(coefficients.replace(',', ''))
    if number == number.to_integral_value() and 1700 <= number <= 2199 and unit is None and currency is None:
        return None
    return number, currency or '', '%' if unit == 'percent' else unit or ''


def candidate(row):
    question = row['question'].strip()
    if not DIRECT.search(question) or YEAR.search(question) or IDENTIFIER.search(question) or INFERRED.search(question):
        return None
    values = set(map(value, row['answers']))
    if len(values) != 1 or None in values:
        return None
    scalar, currency, unit = values.pop()
    return scalar, currency, unit


def summarize(rows):
    by_page = defaultdict(list)
    singles = 0
    for row in rows:
        parsed = candidate(row)
        if parsed is not None:
            by_page[row['parent_id'], row['image_path']].append((row, parsed))
            singles += 1
    all_pairs, nonfinance, same_unit = [], [], []
    for (parent, page), items in by_page.items():
        for (a, v_a), (b, v_b) in combinations(items, 2):
            if v_a[0] == v_b[0] or a['question'].casefold() == b['question'].casefold() or a['image_sha256'] != b['image_sha256']:
                continue
            key = parent, page
            all_pairs.append(key)
            if v_a[1:] == v_b[1:]:
                same_unit.append(key)
            if not (v_a[1] or v_b[1] or FINANCE.search(a['question']) or FINANCE.search(b['question'])):
                nonfinance.append(key)
    counts = {name: {'same_page_question_pairs': len(records), 'pages': len(set(records)),
                     'parents': len({parent for parent, _ in records})}
              for name, records in (('any_metadata_pair', all_pairs), ('same_parse_unit_and_currency', same_unit),
                                    ('no_finance_keyword_or_currency', nonfinance))}
    return {'provisional_single_numeric_questions': singles, **counts}


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    archive_manifest = ARCHIVE / 'docvqa_val_manifest.json'
    archive_data = ARCHIVE / 'docvqa_val_data_audit.json'
    archive_run = ARCHIVE / 'run_freeze.json'
    manifest, data_audit, run, terminal = map(read, (archive_manifest, archive_data, archive_run, WITNESS))
    tsv_sha, tsv_md5 = source_hashes(SOURCE)
    source_manifest_sha = sha(archive_manifest)
    rows = manifest['records']
    distributions = {'questions': len(rows), 'parents': len({row['parent_id'] for row in rows}),
                     'page_names': len({row['image_path'] for row in rows}),
                     'unique_decoded_images': len({row['pixel_sha256_rgb_dimensions'] for row in rows})}
    arm_counts = {key: arm['count'] for key, arm in terminal['arms'].items()}
    if (not manifest['complete'] or not data_audit['complete'] or not terminal['complete']
            or not terminal['checks']['all_arms_exact_rows'] or not terminal['checks']['error_events_zero']
            or not terminal['checks']['same_page_pixel_consistency'] or not terminal['checks']['freeze_gate_db_identity']
            or not terminal['checks']['page_inputs_files_and_manifest']
            or tsv_md5 != VLM_MD5 or tsv_sha != run['original_tsv_sha256'] or tsv_sha != manifest['provenance']['source_tsv_sha256']
            or any(record['manifest_sha256'] != source_manifest_sha for record in (data_audit, run, terminal))
            or terminal['freeze_sha256'] != sha(archive_run) or len(arm_counts) != 7
            or set(arm_counts.values()) != {5349} or sum(arm_counts.values()) != terminal['db_snapshot_rows']
            or distributions != {'questions': 5349, 'parents': 938, 'page_names': 1286, 'unique_decoded_images': 1285}):
        raise ValueError('The source release or exact-row historical full-evaluation audit changed')
    training = {}
    manifests = []
    for name, info in data_audit['student_data_overlap'].items():
        active_path = Path(info['manifest_path'])
        if sha(active_path) != info['manifest_sha256']:
            raise ValueError(f'Archived {name} split input manifest changed')
        manifests.append(active_path)
        training[name] = {'count': info['count'], **{key: len(value) for key, value in info.items() if key.startswith('overlap_')}}
    OUTPUT.mkdir(exist_ok=False)
    script = Path(copy2(__file__, OUTPUT / Path(__file__).name))
    report = OUTPUT / 'report.json'
    save(report, {'scope': 'Old DocVQA_VAL as packaged by VLMEvalKit from the original official release, separate from DocVQA-2026.',
                  'official_split_local_tsv_sha256': tsv_sha, 'vlmevalkit_md5': tsv_md5,
                  'source_distributions': distributions, 'historically_evaluated_rows_by_arm': arm_counts,
                  'fully_evaluated_parents': distributions['parents'], 'recorded_training_split_overlap': training,
                  'training_scope': 'An exact check of the archived fit/val/test/dev input manifests. Additional project training or base-model pretraining exposure is not inferred.',
                  'metadata_numeric_candidates': summarize(rows),
                  'candidate_policy': 'Require original interrogatives with aliases agreeing on a plain numeral with optional unit/currency, remove obvious years, IDs, dates, computations and ranks. Split pages by UCSF parent and image path, require distinct coefficients and question strings. Financial status is a conservative keyword/currency proxy.',
                  'physical_status': 'The packaged TSV and manifest have no author OCR words or boxes. Numeric aliases and question wording alone cannot establish exact printed evidence, direct referent, or unique occurrence. Parent exposure disqualifies every page, so no new image decode, OCR, blind review, or candidate enrollment was attempted.',
                  'unexposed_metadata_parents': 0, 'unexposed_exact_print_candidate_parents': 0, 'approved_roster': [],
                  'image_decodes': 0, 'model_prediction_reads': 0, 'model_requests': 0})
    files = (script, report, archive_manifest, archive_data, archive_run, WITNESS, *manifests,
             HERE / 'scripts/student_full/build_docvqa_manifest.py', HERE / 'VLMEvalKit/vlmeval/dataset/image_vqa.py')
    save(OUTPUT / 'freeze.json', {'files': [pin(path) for path in files] + [{'path': str(SOURCE), 'sha256': tsv_sha}]})
    digest = verify_freeze(OUTPUT)
    print(digest, report, read(report)['metadata_numeric_candidates'], flush=True)


if __name__ == '__main__':
    main()
