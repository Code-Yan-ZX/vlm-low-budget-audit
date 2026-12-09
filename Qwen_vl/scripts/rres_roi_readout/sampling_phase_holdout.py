"""Seal the broadened validation window without opening source images or scores."""

from pathlib import Path
from shutil import copy2

from scripts.rres_repair.common import read, save, sha
from scripts.rres_roi_readout.sampling_phase_replay import ROOT, OUTPUT, PARENT, file_entry, freeze


def registered(path, receipt):
    matched = [row for row in read(receipt)['files'] if Path(row['path']) == path]
    if matched != [file_entry(path)]:
        raise ValueError(f'Archived metadata identity differs: {path}')


def main():
    forecast = OUTPUT / 'forecast'
    earlier = forecast / 'holdout_route.json'
    previous = read(earlier)
    previous_protocol = forecast / 'protocol.json'
    archived = ROOT / 'cpu_stroke_stvqa_reserve_20261202'
    reserve = archived / 'report.json'
    archive_receipt = archived / 'freeze.json'
    registered(reserve, archive_receipt)
    intake = ROOT / 'cpu_stvqa_transfer_candidates_20261202'
    manifest = intake / 'manifest.json'
    registered(manifest, archive_receipt)
    archived_rows = read(reserve)['ordered_metadata_reserve']
    source_rows = {row['id']: row for row in read(manifest)['items']}
    excluded = set()
    history = previous['history_metadata_files']
    for row in history:
        path = Path(row['path'])
        if sha(path) != row['sha256']:
            raise ValueError(f'History inventory changed: {path}')
        excluded.update(int(v) for v in PARENT.findall(path.read_bytes()))
    caps = {'h06_09': 24, 'h09_12': 24, 'h12_24': 48}
    counts, queued = {}, {}
    for band, cap in caps.items():
        items = archived_rows[band]
        left = [row for row in items if int(row['parent'].rsplit(':', 1)[-1]) not in excluded]
        counts[band] = {'metadata_roster': len(items), 'archive_id_excluded': len(items) - len(left),
                        'eligible_metadata': len(left), 'queue': min(cap, len(left))}
        if len(left) < cap:
            raise ValueError(f'Insufficient metadata for fixed cap: {band}')
        queued[band] = []
        for rank, row in enumerate(left[:cap], 1):
            meta = source_rows[row['id']]
            if row['parent'] != meta['parent'] or meta['height_band'] != band:
                raise ValueError(f'Source metadata differs for {row["id"]}')
            needed = ('source_file_name', 'source_url', 'source_wh', 'ocr_annotation_id', 'glyph_height_native')
            queued[band].append({**row, **{key: meta[key] for key in needed}, 'new_window_rank': rank})
    parents = [item['parent'] for values in queued.values() for item in values]
    if len(set(parents)) != 96:
        raise ValueError('Need 96 independent parent IDs before physical admission')
    folder = OUTPUT / 'holdout'
    folder.mkdir(exist_ok=False)
    script = folder / Path(__file__).name
    copy2(__file__, script)
    out = folder / 'window.json'
    save(out, {'scope': 'Prospective 96-parent ST-VQA metadata window. Prepared without opening candidate images or reading any QA. Neither physical independence nor roster admission is established.',
               'reason': 'The original ring-layout reserve is unnecessarily narrow for the two-arm optic experiment and fails the planned supply. This selects from the general strict two-arm source reserve, before opening development scores.',
               'protocol': file_entry(previous_protocol), 'metadata_pool': file_entry(reserve),
               'canonical_manifest': file_entry(manifest), 'source_metadata_no_model_outcomes_read': True,
               'roster': queued, 'counts_by_band': counts,
               'required_pre_qa': ['Use exact author-linked COCO original and readable frozen annotation/question identity',
                                   'Check original ID, file SHA, decoded SHA and preregistered near-duplicate screening across all project inventories including new work',
                                   'Apply blind direct and unique referent review and equal-token matching for both renderings independent of the QA arms or optical ranking',
                                   'Report and keep excluded rows; no replacement; bind frozen membership and predictions before QA'],
               'dev_release_gate': read(previous_protocol)['development_decision'], 'vlm_requests': 0, 'image_reads': 0})
    print(freeze(folder, [script, out, previous_protocol, earlier, reserve, archive_receipt, manifest]), counts, flush=True)


if __name__ == '__main__':
    main()
