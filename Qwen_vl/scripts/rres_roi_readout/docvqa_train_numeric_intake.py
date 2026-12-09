"""Freeze numeric original-question supply on exposure-screened SP-DocVQA TRAIN."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha1, sha256
from itertools import combinations
from pathlib import Path
import re
from shutil import copy2

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import docvqa_legacy_val_field_supply as legacy
from scripts.rres_roi_readout.stroke_filter_prepare import pin


OUT = legacy.OUTPUT.with_name("cpu_docvqa_train_numeric_intake_20261203")
REV = "95bfa56a06adffcd4175a15195491ae3c381fde9"
URL = f"https://huggingface.co/datasets/gamusa/docvqa-task1-spdocvqa/resolve/{REV}/annotations"
FILES = {
    "train": (
        11565103,
        "43387cf83475e60577c0081336b410f39d29dfc454320ded0f85e5c93a9e6436",
        39463,
        10194,
        5272,
    ),
    "val": (
        1593659,
        "2bbf447a9b187ef65c76ea8d08d6d941c5a938f2de4bc89da33f9925a8b41a9d",
        5349,
        1286,
        938,
    ),
}
VAL_BLOB = "a4060450a37892dd7270bfdd3ddef7a3b648179a"
OLD_VAL = legacy.ARCHIVE / "docvqa_val_manifest.json"
CONTEXT = legacy.EXPERIMENTS / "context_substitution/run_20261116"
HISTORY = {
    OLD_VAL: "06393009d8aba42ede0e2d55e565e3e9e38785aac9832972a0cdb23d64265b98",
    legacy.OUTPUT
    / "freeze.json": "58dfc1953675b301cefde783289db0c0de6d80d033059339127123e7ab521a59",
    legacy.OUTPUT
    / "report.json": "6e15f656c2839d66fafe342e487c0442133b56436ba80d1f3846f06271f3227b",
    CONTEXT
    / "data/history_registry.json": "1a0d5416730d5135adaa1fc25c67927d40dac2f472a49486acd27d65da3fa2ff",
    CONTEXT
    / "data/doc_history_parent_audit.json": "311ac29a739a8fe44bb6b6b350d0b7f321d5c84928d3712132072e21067ea5b3",
    CONTEXT
    / "manifest.json": "981b18cd6b918a59944f89c51c4f3004fd8d7bc60167e57b0410e176433237e2",
    CONTEXT
    / "status.json": "f0c1f5769e68b9ef8aea7952c8831ffa50f7f8b57bced1cffc9744dbe8efe366",
}
EXTRA_EXCLUSIONS = re.compile(
    r"\b(?:dated|what (?:month|day)|time of day|depart(?:ure)? time|arrival time|"
    r"bates(?: number)?|(?:req(?:uisition)?|schedule|room|route|report|project|employee|social security)"
    r"\s+(?:number|no\.?|id|code)\b|arithmetic|subtract|multipl(?:y|ied)|how many more|"
    r"percentage difference|ratio between)\b",
    re.I,
)
ROSTER_LIMIT = 8
ROSTER_SEED = "sp-docvqa-train-source-native-numeral-20261203"
ID = "ucsf_document_id"


def read_release(source, split):
    name = f"{split}_v1.0_withQT.json"
    path = source / name
    size, expected_sha, count, pages, parents = FILES[split]
    if path.stat().st_size != size or sha(path) != expected_sha:
        raise ValueError(f"Metadata mirror artifact changed: {path}")
    if (
        split == "val"
        and sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest() != VAL_BLOB
    ):
        raise ValueError("VAL Git blob ID differs from the pinned mirror tree")
    d = read(path)
    rows = d["data"]
    if (
        d["dataset_name"] != "SP-DocVQA"
        or d["dataset_version"] != "1.0"
        or d["dataset_split"] != split
        or len(rows) != count
        or len({row["questionId"] for row in rows}) != count
        or len({row["image"] for row in rows}) != pages
        or len({row[ID] for row in rows}) != parents
        or any(row["data_split"] != split for row in rows)
    ):
        raise ValueError(
            f"The author JSON differs from the registered V1.0 {split} inventory"
        )
    return (
        path,
        rows,
        {
            "mirror_url": f"{URL}/{name}",
            "bytes": size,
            "sha256": expected_sha,
            "questions": count,
            "pages": pages,
            "parents": parents,
        },
    )


def history(train, val):
    if any(sha(path) != expected for path, expected in HISTORY.items()):
        raise ValueError("The read-only historical input registries changed")
    old_val = read(OLD_VAL)
    frozen_val = {str(row["questionId"]): row for row in val}
    val_records = old_val["records"]
    pairs = (
        ("question", "question"),
        ("answers", "answers"),
        (ID, "parent_id"),
        ("ucsf_document_page_no", "source_page_number"),
    )
    if (
        set(frozen_val) != {row["index"] for row in val_records}
        or not old_val["complete"]
        or any(
            frozen_val[row["index"]][key] != row[old_key]
            for row in val_records
            for key, old_key in pairs
        )
    ):
        raise ValueError(
            "Mirror VAL fails question, aliases, UCSF document and page matching to historical VAL"
        )
    history_registry = read(CONTEXT / "data/history_registry.json")
    old_ids = set(history_registry["parents"])
    val_ids = {row[ID] for row in val}
    train_ids = {row[ID] for row in train}
    census = read(CONTEXT / "data/doc_history_parent_audit.json")
    if (
        len(train_ids) != census["parents"]
        or len(train_ids & old_ids) != census["banned_all"]
        or len(train_ids - old_ids) != census["remaining_all"]
        or (train_ids & val_ids) - old_ids
    ):
        raise ValueError(
            "The historic conservative registry does not bind to native TRAIN document IDs"
        )
    context = read(CONTEXT / "manifest.json")["datasets"]["DocVQA_TRAIN"]
    status = read(CONTEXT / "status.json")
    contexts = {
        role: {row["parent_id"] for row in records} for role, records in context.items()
    }
    if (
        {role: len(ids) for role, ids in contexts.items()}
        != {"dev": 2, "screen": 40, "confirm": 40}
        or status["stage"] != "complete"
        or status["calls"] != 1920
        or status["confirm"] != "not_promoted; no confirmation inference"
        or len(set.union(*contexts.values())) != 82
        or set.union(*contexts.values()) - (train_ids - old_ids)
    ):
        raise ValueError(
            "Exposure categories cannot be resolved from the recorded context-substitution roster"
        )
    return (
        train_ids & (old_ids | val_ids),
        contexts,
        len(train_ids & val_ids),
        len(val_records),
    )


def browse_pairs(rows):
    pages = defaultdict(list)
    for row in rows:
        parsed = legacy.candidate(row)
        if parsed and not EXTRA_EXCLUSIONS.search(row["question"]):
            pages[row[ID], row["image"]].append((row, parsed))
    types = defaultdict(list)
    for items in pages.values():
        ordered = sorted(items, key=lambda pair: pair[0]["questionId"])
        for (a, x), (b, y) in combinations(ordered, 2):
            if (
                x[0] == y[0]
                or a["question"].strip().casefold() == b["question"].strip().casefold()
            ):
                continue
            types["all_numeric"].append((a, b))
            if x[1:] != y[1:]:
                continue
            types["matched_numeric_format"].append((a, b))
            if not (
                x[1]
                or legacy.FINANCE.search(a["question"])
                or legacy.FINANCE.search(b["question"])
            ):
                types["matched_nonfinance"].append((a, b))
    return {
        "author_questions": len(rows),
        "source_parents": len({row[ID] for row in rows}),
        "source_pages": len({row["image"] for row in rows}),
        "single_numbers": sum(map(len, pages.values())),
        **{
            key: {
                "pairs": len(types[key]),
                "parents": len({a[ID] for a, _ in types[key]}),
                "pages": len({a["image"] for a, _ in types[key]}),
            }
            for key in ("all_numeric", "matched_numeric_format", "matched_nonfinance")
        },
    }, types["matched_nonfinance"]


def choose(pairs):
    def priority(pair):
        a, b = pair
        text = f"{ROSTER_SEED}/{a[ID]}/{a['image']}/{a['questionId']}/{b['questionId']}"
        return sha256(text.encode()).hexdigest()

    result = {}
    for a, b in sorted(pairs, key=priority):
        result.setdefault(a[ID], {"parent": a[ID], "image": a["image"], "rows": [a, b]})
        if len(result) == ROSTER_LIMIT:
            break
    return list(result.values())


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source-dir", type=Path, default=OUT / "source")
    cli.add_argument("--output-dir", type=Path, default=OUT)
    args = cli.parse_args()
    source, output = args.source_dir.resolve(strict=True), args.output_dir.resolve()
    if (output / "freeze.json").exists():
        raise FileExistsError(output)
    train_path, train, train_source = read_release(source, "train")
    val_path, val, val_source = read_release(source, "val")
    prior, contexts, crossing, legacy_rows = history(train, val)
    excluded = prior.union(*contexts.values())
    pools = {
        "all_train": train,
        "post_prior_registry": [r for r in train if r[ID] not in prior],
        "old_ctx_confirm_reserved": [r for r in train if r[ID] in contexts["confirm"]],
        "holdout_outside_all_known_registry_and_ctx_roles": [
            r for r in train if r[ID] not in excluded
        ],
    }
    analyses = {label: browse_pairs(rows) for label, rows in pools.items()}
    last = "holdout_outside_all_known_registry_and_ctx_roles"
    output.mkdir(parents=True, exist_ok=True)
    script = Path(copy2(__file__, output / Path(__file__).name))
    policy = Path(copy2(legacy.__file__, output / Path(legacy.__file__).name))
    evidence, roster = output / "report.json", output / "roster.json"
    save(
        roster,
        {
            "dataset": "SP-DocVQA TRAIN",
            "selection": "At most one eligible pair per UCSF source parent, seeded sha256.",
            "seed": ROSTER_SEED,
            "maximum_parents": ROSTER_LIMIT,
            "items": choose(analyses[last][1]),
            "unselected_question_rows_in_strict_pool": pools[last],
            "admission_requires_optical_and_referent_review": True,
            "model_outcome_reads": 0,
            "image_downloads": 0,
        },
    )
    save(
        evidence,
        {
            "dataset": "SP-DocVQA v1.0",
            "release_origin": "https://site.docvqa.org/datasets",
            "annotation_paper": "https://openaccess.thecvf.com/content/WACV2021/html/Mathew_DocVQA_A_Dataset_for_VQA_on_Document_Images_WACV_2021_paper.html",
            "release_caveat": "Author-style annotation JSON distributed by a third-party mirror. Commit, byte size and "
            "recorded hashes validated. VAL identical by question ID, text, aliases, UCSF ID and page to the "
            "historical challenge split, with no claim of an independently obtained official TRAIN file hash.",
            "metadata": {
                "train": train_source,
                "val": {**val_source, "git_blob_oid": VAL_BLOB},
            },
            "mirror_val_rows_matching_old_archive": legacy_rows,
            "train_val_ucsf_parent_overlap": crossing,
            "prior_registry_parent_exclusions": len(prior),
            "later_registered_context_parents": {
                k: len(v) for k, v in contexts.items()
            },
            "context_confirmation_status": "Reserved and materialized. No confirmation inference; still excluded from prospective intake.",
            "cohorts": {label: report for label, (report, _) in analyses.items()},
            "candidate_policy": "Use exact author text and references. Require one agreed literal scalar, no explicit computation, "
            "dates or likely identifiers. A pair has different coefficients on the same author image. Main "
            "shortlist further requires matched units and currency and excludes finance cues.",
            "exposure_scope": "UCSF parent-level exclusion of the known frozen local history and reserved role manifests. "
            "The conservative registry is not an inference-only count. No claim about base-model pretraining, "
            "unrecorded project access, or image-based duplicates.",
            "image_downloads": 0,
            "image_decodes": 0,
            "ocr_reads": 0,
            "model_outcome_reads": 0,
            "model_requests": 0,
        },
    )
    inputs = (script, policy, evidence, roster, train_path, val_path, *HISTORY)
    save(output / "freeze.json", {"files": [pin(path) for path in inputs]})
    print(verify_freeze(output), analyses[last][0], flush=True)


if __name__ == "__main__":
    main()
