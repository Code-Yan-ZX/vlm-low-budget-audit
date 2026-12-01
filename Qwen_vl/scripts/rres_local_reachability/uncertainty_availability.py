"""Audit whether existing action-ledger rows contain Qwen uncertainty values.

The fixed question is data availability, not correlation with answer scores.
This reads only completed runs and never opens the live axis confirmation.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / 'outputs/rres_keep_where/run_20261127/requests.sqlite'
MANIFEST = ROOT / 'outputs/rres_conditional_decode/run_20261127/data/manifest.json'
OUTPUT = ROOT / 'outputs/rres_local_reachability/uncertainty_availability_cpu_20261127'
KINDS = ('fit_qa', 'dev_qa', 'oracle_qa', 'heldout_qa')
FIELDS = ('logits', 'first_logits', 'first_logits_sha256', 'logprobs',
          'confidence', 'entropy', 'margin', 'output_token_ids')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    conditional = {x['parent'] for x in json.loads(MANIFEST.read_text())['items']}
    db = sqlite3.connect(f'file:{LEDGER}?mode=ro', uri=True)
    counts, present, parents = Counter(), Counter(), {kind: set() for kind in KINDS}
    for kind, parent, payload in db.execute(
            "select kind,parent,payload_json from records where kind in (?,?,?,?)", KINDS):
        row = json.loads(payload)
        counts[kind] += 1
        parents[kind].add(parent)
        for field in FIELDS:
            if row.get(field) is not None:
                present[kind, field] += 1
    result = {
        'scope': 'completed action ledger and conditional manifest only; no answer scores',
        'ledger_sha256': sha(LEDGER), 'conditional_manifest_sha256': sha(MANIFEST),
        'conditional_parent_count': len(conditional),
        'row_counts': dict(counts),
        'non_null_fields': {kind: {field: present[kind, field] for field in FIELDS}
                            for kind in KINDS},
        'parent_counts': {kind: len(parents[kind]) for kind in KINDS},
        'conditional_parent_intersection': {kind: len(conditional & parents[kind]) for kind in KINDS},
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
