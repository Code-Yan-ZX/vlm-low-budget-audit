"""Count author-annotated same-page numeric DUDE pairs before pixel or label admission."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import md5, sha256
from itertools import combinations
from pathlib import Path
import re
from shutil import copy2
import unicodedata

from scripts.rres_repair.common import save, verify_freeze
from scripts.rres_roi_readout import source_lowfail_infovqa_field_train_supply as supply
from scripts.rres_roi_readout.stroke_filter_prepare import pin


SOURCE_URL = "https://zenodo.org/records/7662385/files/DUDE_gt_release-candidate_trainval.json?download=1"
MD5 = "85e842cc3a769b6cd3890aae484f0050"
OUTPUT = supply.ROOT / "cpu_dude_numeric_pair_supply_20261203"
NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:\s*%)?")
DOCUMENT = re.compile(r"(?<![0-9a-f])[0-9a-f]{24,64}(?![0-9a-f])", re.IGNORECASE)
SKIPPED = {"nan", "ef03364aa27a0987c9870472e312aceb", "5c5a5880e6a73b4be2315d506ab0b15b"}
BOX = ("left", "top", "width", "height", "page")


def anchored_number(row):
    answers = row.get("answers", [])
    if row.get("answer_type") != "extractive" or len(answers) != 1 or not isinstance(answers[0], str):
        return None
    text = unicodedata.normalize("NFKC", answers[0]).strip().replace("−", "-")
    if not NUMBER.fullmatch(text):
        return None
    number = Decimal(text.replace(",", "").removesuffix("%").strip())
    raw = row.get("answers_page_bounding_boxes", [])
    if not isinstance(raw, list) or len(raw) != 1:
        return None
    group = raw[0] if isinstance(raw[0], list) else raw
    if len(group) != 1 or not isinstance(group[0], dict) or not all(type(group[0].get(k)) is int for k in BOX):
        return None
    x, y, width, height, page = (group[0][key] for key in BOX)
    if min(x, y, page) < 0 or min(width, height) <= 0:
        return None
    return number, text.endswith("%"), page, (x, y, x + width, y + height)


def archive_document_matches(document_ids):
    references, matches = [], defaultdict(list)
    for root in (supply.dataset.OLD, supply.dataset.INNOVATION, supply.ROOT.parent):
        for path in sorted(root.rglob("*manifest*.json")):
            if (len(path.relative_to(root).parts) > 6 or path.stat().st_size > 24 * 1024 * 1024
                    or {"analysis", "evaluation", "hf_cache", "research_archive", "source_snapshot"}.intersection(path.parts)):
                continue
            raw = path.read_text()
            found = sorted({value.lower() for value in DOCUMENT.findall(raw)} & document_ids)
            references.append({"path": str(path), "sha256": sha256(raw.encode()).hexdigest(), "matches": found})
            for document in found:
                matches[document].append(str(path))
    return references, matches


def screen(source, output):
    import json

    raw = source.read_bytes()
    if md5(raw, usedforsecurity=False).hexdigest() != MD5:
        raise ValueError("Unexpected PDF-free author metadata release checksum")
    rows = json.loads(raw)
    pockets, seen, numeric_counts = defaultdict(list), set(), Counter()
    for row in rows:
        document, split, qid = (row[key] for key in ("docId", "data_split", "questionId"))
        if document in SKIPPED or split not in ("train", "val") or qid in seen:
            continue
        seen.add(qid)
        if option := anchored_number(row):
            number, percent, page, bounds = option
            pockets[(split, document, page, percent)].append((qid, row["question"], number, bounds))
            numeric_counts[split] += 1
    plausible = []
    for (split, document, page, percent), group in sorted(pockets.items()):
        for (aid, a, av, x), (bid, b, bv, y) in combinations(group, 2):
            disjoint = x[2] <= y[0] or y[2] <= x[0] or x[3] <= y[1] or y[3] <= x[1]
            if a.casefold().strip() != b.casefold().strip() and av != bv and disjoint:
                plausible.append({"split": split, "docId": document, "page": page, "question_ids": [aid, bid],
                                  "answer_boxes_xyxy": [x, y], "percent": percent})
    refs, matches = archive_document_matches({item["docId"] for item in plausible})
    output.mkdir(exist_ok=False)
    source_copy = Path(copy2(source, output / "DUDE_gt_release-candidate_trainval.json"))
    snap = Path(copy2(__file__, output / Path(__file__).name))
    counts = {}
    for split in ("train", "val"):
        all_pairs = [p for p in plausible if p["split"] == split]
        kept = [p for p in all_pairs if p["docId"] not in matches]
        counts[split] = {"official_question_rows": sum(row["data_split"] == split for row in rows),
                         "strict_anchored_numeric_questions": numeric_counts[split], "pairs": len(all_pairs),
                         "pages": len({(p["docId"], p["page"]) for p in all_pairs}),
                         "documents": len({p["docId"] for p in all_pairs}), "archive_name_clear_pairs": len(kept),
                         "archive_name_clear_documents": len({p["docId"] for p in kept})}
    save(output / "report.json", {"source": SOURCE_URL, "version": "1.0.4", "data_sha256": sha256(raw).hexdigest(),
                                  "counts": counts, "pairs": plausible, "archive_document_matches": dict(matches),
                                  "checked_input_manifests": refs, "physical_admission": False, "vlm_requests": 0})
    stable = [row for row in refs if row["matches"]]
    save(output / "freeze.json", {"files": [pin(path) for path in (source_copy, snap, output / "report.json")]
                                  + [pin(Path(row["path"])) for row in stable]})
    print(counts, "matching documents", len(matches), "checked manifests", len(refs), verify_freeze(output))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    options = parser.parse_args()
    screen(options.source.resolve(strict=True), options.out.resolve())
