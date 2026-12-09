"""Materialize only the frozen primary TextOCR images and check matched digit optics."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from PIL import Image, ImageDraw

from scripts.rres_patch_alignment.worker import rgb_sha
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import infovqa_field_ocr_strata as optics
from scripts.rres_roi_readout import selective_digit_context_run as edit
from scripts.rres_roi_readout import textocr_numeric_slots_intake as metadata
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = metadata.OUT.with_name('cpu_textocr_numeric_slots_optics_20261203')
INPUT_PIN = '4b3936f6b367e994d00837d831f6f22a4f9c3d41d6d748695a345590de2bfe34'


def stage_photo(out, row, payload, renderer, reader, registry):
    uid = row['source_image_id']
    opaque = row['source_rank'][:12]
    raw = payload['image']['bytes']
    if payload['image_id'] != uid or [payload['image_width'], payload['image_height']] != row['source_wh']:
        raise ValueError(f'Frozen original photo pointer differs for {uid}')
    identity = metadata.operational.pilot.visual_identity(raw)
    reason = registry.reason(uid, identity)
    if reason or identity['image_size'] != row['source_wh'] or identity['image_mode'] != 'RGB':
        return {'source_image_id': uid, 'metadata_rank': row['rank'], 'accepted': False,
                'reason': reason or 'different_image_dimensions_or_mode', 'source_identity': identity}, []
    registry.add(uid, identity, row['parent'])
    directory = out / 'photos' / opaque
    directory.mkdir(parents=True, exist_ok=False)
    photo = directory / ('original' + identity['suffix'])
    photo.write_bytes(raw)
    with Image.open(BytesIO(raw)) as source:
        image = source.convert('RGB')
    context = row['context70']
    fitted = tuple(context['fitted_wh'])
    page, origin = renderer.canvas(image, context['canvas_wh'], fitted)
    if list(origin) != context['origin_xy']:
        raise ValueError('Whole image registration changed')
    whole = directory / 'context70.png'
    page.save(whole)
    inputs, guard, artifacts = [], [], [photo, whole]
    review = image.copy()
    drawing = ImageDraw.Draw(review)
    reference, slots = [], []
    for index, word in enumerate(row['words']):
        text = word['value']['text'].strip()
        x, y, w, h = word['value']['bbox']
        drawing.rectangle((x, y, x + w, y + h), outline=('#e08032', '#357cdc')[index], width=max(2, image.width // 400))
        variants, report, edited_rows = edit.canvas(image, page, fitted, origin, word['layout'], reader, text, renderer)
        case = {}
        for arm, source in variants.items():
            path = directory / f'word_{index}_{arm}.png'
            source.save(path)
            case[arm] = {'path': str(path), 'sha256': sha(path), 'rgb_sha256': rgb_sha(source), 'wh': list(source.size)}
            artifacts.append(path)
        accepted = report['true_exact_confident'] and not report['sham_exact'] and report['moved_energy_fraction'] >= .75
        guard.append(accepted)
        inputs.append({'isolation_passed': bool(accepted), 'assay': report, 'patch_rows': edited_rows,
                       'word': word, 'variants': case, 'low_ocr_exact': optics.exact(text, report['ocr']['anchor_low'])})
        reference.append(text)
        slots.append({'word_id': word['id'], 'box': word['value']['bbox'], 'mark': ('orange', 'blue')[index]})
    review_path = out / 'review' / f'{opaque}.png'
    review.save(review_path)
    artifacts.append(review_path)
    return {'id': opaque, 'source_image_id': uid, 'metadata_rank': row['rank'], 'source_identity': identity,
            'raw': {'path': str(photo), 'sha256': sha(photo), 'rgb_sha256': rgb_sha(image), 'wh': list(image.size)},
            'context70': {'path': str(whole), 'sha256': sha(whole), 'rgb_sha256': rgb_sha(page), 'wh': list(page.size), **context},
            'accepted': bool(all(guard)), 'reason': 'optics_only_pass' if all(guard) else 'one_or_both_optical_gates_failed',
            'views': inputs, 'review_file': review_path.name, 'marked_boxes': slots}, artifacts


def main():
    if OUT.exists() or verify_freeze(metadata.OUT) != INPUT_PIN:
        raise ValueError('Requires the immutable 24-parent metadata roster and a new optics path')
    manifest = read(metadata.OUT / 'manifest.json')
    items = [row for row in manifest['items'] if row['metadata_panel'] == 'primary']
    counts = read(metadata.OUT / 'report.json')['metadata_shard_sha256_from_prior_source_contract']
    if len(items) != 16 or any(Path(row['source_locator_only']['source_parquet']).resolve().name !=
                               counts[row['source_locator_only']['source_parquet']] for row in items):
        raise ValueError('A frozen source blob locator differs')
    helpers = metadata.operational.pilot
    questions = helpers.text_candidates(sorted(helpers.TEXT.glob('train-*.parquet')))
    previous = metadata.operational.metadata_paths
    with patch.object(metadata.operational, 'metadata_paths', lambda: [p for p in previous() if not p.is_relative_to(metadata.OUT)]):
        registry, historical = metadata.history.historical_registry(questions)
    model, dependencies = optics.model_files()
    reader = optics.recognizer(model)
    renderer = metadata.frozen_renderer()
    pointers = [row['source_locator_only'] for row in items]
    columns = ['image_id', 'image_width', 'image_height', 'image']
    source = dict(helpers.source_values(pointers, columns))
    if len(source) != 16:
        raise ValueError('One of the distinct frozen source pointers was missing')
    OUT.mkdir(exist_ok=False)
    (OUT / 'review').mkdir()
    paths, results = [], []
    for row in items:
        pointer = row['source_locator_only']
        receipt, assets = stage_photo(OUT, row, source[pointer['source_parquet'], pointer['source_row']],
                                      renderer, reader, registry)
        results.append(receipt)
        paths.extend(assets)
    report = OUT / 'report.json'
    review = OUT / 'review' / 'stimuli.json'
    save(review, {'method': 'Confirm each marked number is genuinely printed and appears once in the full image. Reject if either mark is a separate year, synthetic overlay or a substring of another token. Positions are physical and have no original QA.',
                  'items': [{'blind_id': row['id'], 'image': row['review_file'], 'marks': row['marked_boxes']} for row in results if row['accepted']]})
    tallies = dict(Counter(row['reason'] for row in results))
    save(report, {'scope': 'CPU geometry/PP-OCRv4 on frozen 16 primary photos. No backfill from the eight retained reserve rows. A geometric and optical pass still requires independent whole-photo verification.',
                  'primary_metadata_freeze_sha256': INPUT_PIN, 'original_image_reads': 16,
                  'outcome_reads': 0, 'vlm_requests': 0, 'training': False, 'stage_counts': tallies,
                  'historical_registry': historical, 'rows': results})
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    inputs = (report, review, code, metadata.OUT / 'freeze.json', metadata.OUT / 'manifest.json', *dependencies, *paths)
    save(OUT / 'freeze.json', {'files': [pin(path) for path in inputs]})
    print(verify_freeze(OUT), tallies, flush=True)


if __name__ == '__main__':
    main()
