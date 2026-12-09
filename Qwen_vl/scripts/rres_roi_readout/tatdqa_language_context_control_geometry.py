"""Measure the actual matched-edge context control's registered digit coverage."""

from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_language_source_phase_score as score
from scripts.rres_roi_readout.operational_confirm_prepare import RENDERER, frozen_renderer
from scripts.rres_roi_readout.stroke_filter_prepare import pin


INTAKE = score.RUN.with_name('cpu_tatdqa_numeric_confirmation_intake_20261203')
AUDIT = score.RUN.with_name('cpu_tatdqa_language_mask_layout_20261203')
OUT = score.RUN.with_name('cpu_tatdqa_language_context_control_geometry_20261203')


def intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def projection(box, raw, fitted, offset):
    x, y, w, h = box
    return [x * fitted[i % 2] / raw[i % 2] + offset[i % 2] for i, x in enumerate((x, y, x + w, y + h))]


def main():
    pin_id, _, items, _, _ = score.runner.panel(score.RUN)
    if pin_id != score.RUN_PIN or OUT.exists():
        raise ValueError('Use the exact already registered phase masks')
    by_parent = defaultdict(list)
    for row in read(INTAKE / 'manifest.json')['items']:
        by_parent[row['parent']].append(row)
    source_layout = {row['id']: row for row in read(AUDIT / 'report.json')['rows']}
    one = {}
    renderer = frozen_renderer()
    for row in items:
        if row['mode'] != 'neutral':
            continue
        page = row['parent']
        current = {'shape': row['arms']['fixed']['views'][0]['wh'], 'neutral': row['neutral_keys'],
                   'context_keys': source_layout[row['source_id']]['visual_positions_by_slot'][0]}
        if one.setdefault(page, current) != current:
            raise ValueError('The neutral tokens must refer to the same context cells in both orders')
    rows = []
    for parent, item in one.items():
        pair = by_parent[parent]
        first, second = pair
        if first['raw'] != second['raw'] or first['official_ocr_words'] != second['official_ocr_words']:
            raise ValueError('The admitted questions must share the identical source document and annotation layout')
        context = item['shape']
        raw = first['raw']['wh']
        fitted = renderer.fitted_size(*raw, context)
        origin = [(full - inner) // 2 for full, inner in zip(context, fitted, strict=True)]
        cols = context[0] // 32
        absolute = item['context_keys']
        cell_ids = [absolute.index(key) for key in item['neutral']]
        cells = []
        for idx in cell_ids:
            y, x = divmod(idx, cols)
            cells.append([x * 32, y * 32, (x + 1) * 32, (y + 1) * 32])
        gold_boxes = [projection(q['value']['bbox'], raw, fitted, origin) for q in pair]
        overlap = [sum(intersects(box, cell) for cell in cells) for box in gold_boxes]
        word = [(q['id'], projection(q['bbox'], raw, fitted, origin)) for q in first['official_ocr_words']
                if any(char.isdigit() for char in q['normalized'])]
        numeric_overlap = [index for index, box in word if any(intersects(box, cell) for cell in cells)]
        rows.append({'parent': parent, 'context_budget': len(absolute), 'whole_page_wh': context,
                     'neutral_token_ordinals': cell_ids, 'neutral_context_cell_xyxy': cells,
                     'annotated_values_projected_xyxy': gold_boxes, 'neutral_cells_intersecting_each_value': overlap,
                     'digit_bearing_author_word_ids_intersecting_neutral_cells': numeric_overlap})
    if len(rows) != 12:
        raise ValueError('Expected all parents from the actual neutral-arm controls')
    OUT.mkdir(exist_ok=False)
    report = OUT / 'report.json'
    save(report, {'scope': 'Actual final-eight context cells. A strict raster-cell/bounding-box overlap audit can test geometric intersection with printed numbers but cannot exclude contextual evidence in contextualized patch representations.',
                  'groups': len(rows), 'parents_with_either_registered_target_overlap': sum(any(row['neutral_cells_intersecting_each_value']) for row in rows),
                  'pages_with_digit_bearing_author_word_overlap': sum(bool(row['digit_bearing_author_word_ids_intersecting_neutral_cells']) for row in rows),
                  'overlap_count_histogram': dict(Counter(len(row['digit_bearing_author_word_ids_intersecting_neutral_cells']) for row in rows)),
                  'data_outcome_reads': 0, 'gpu_requests': 0, 'rows': rows})
    code = Path(copy2(__file__, OUT / Path(__file__).name))
    files = (code, report, score.RUN / 'freeze.json', INTAKE / 'freeze.json', INTAKE / 'manifest.json', AUDIT / 'freeze.json', RENDERER)
    save(OUT / 'freeze.json', {'files': [pin(path) for path in files]})
    print(verify_freeze(OUT), {k: v for k, v in read(report).items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    main()
