"""Simulate high-resolution page acquisitions using official strict-evidence annotations."""

from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import shutil
import subprocess
import tempfile
from time import perf_counter
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_roi_readout/cpu_doc_session_strict_evidence_cache_upper_20261203"
ARXIV = "https://arxiv.org/src/2610.26401v1/anc/code-and-data.7z"
ARXIV_SHA = "64655544f88254cdf51741ac4f0ac93bdfee1433c9f2e9ed8d5cbe32d88c62a4"
REDUNDANCY = "one-fact-many-places/data/mmlongbench_red.jsonl"
REDUNDANCY_SHA = "3cd76c5c2917e351dff41ade3551dc133ad1c63115754560347ed942e78565af"
SOURCE_REVISION = "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"
SOURCE = f"https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/{SOURCE_REVISION}"
MEMBERS = "one-fact-many-places"
PINNED = {
    "mmlongbench_samples.json": (f"{SOURCE}/data/samples.json", "4ffadad60b18cd7ede864155f3e8a366fe4deec2189b3d0a25691b7df4b839e8"),
    "mmlongbench_license.md": (f"{SOURCE}/LICENSE.md", "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
}
SEEDS = tuple(range(2026120300, 2026120364))
CAPACITIES = (1, 2, 4)
PRIMARY_CAPACITY = 2
GATE = 0.15


def read_pinned(url, digest, limit):
    with urlopen(url, timeout=25) as response:
        data = response.read(limit + 1)
    if len(data) > limit or sha256(data).hexdigest() != digest:
        raise ValueError(f"Invalid scope or digest for author URL {url}")
    return data


def acquire(out, archive_tool):
    source_files = {name: read_pinned(url, digest, 1_000_000)
                    for name, (url, digest) in PINNED.items()}
    archive = read_pinned(ARXIV, ARXIV_SHA, 16_000_000)
    with tempfile.NamedTemporaryFile(suffix=".7z") as wrapper:
        wrapper.write(archive)
        wrapper.flush()
        for output, member in (("mmlongbench_red.jsonl", REDUNDANCY), ("redundancy_license.txt", f"{MEMBERS}/LICENSE-DATA"),
                               ("redundancy_datasheet.md", f"{MEMBERS}/DATASHEET.md")):
            source_files[output] = subprocess.check_output([archive_tool, "-xOf", wrapper.name, member])
    if sha256(source_files["mmlongbench_red.jsonl"]).hexdigest() != REDUNDANCY_SHA:
        raise ValueError("Official ancillary annotation member changed")
    if (b"Attribution-NonCommercial 4.0" not in source_files["redundancy_license.txt"]
            or b"Apache License" not in source_files["mmlongbench_license.md"]):
        raise ValueError("Unexpected author license notices")
    data = out / "source"
    data.mkdir()
    for name, value in source_files.items():
        (data / name).write_bytes(value)
    return {name: sha256(value).hexdigest() for name, value in source_files.items()}


def write_json(path, obj):
    with path.open("x") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def page_bundle(values):
    if isinstance(values, str):
        values = literal_eval(values)
    if values is None:
        return ()
    if not isinstance(values, list) or any(type(page) is not int or page < 0 for page in values):
        raise ValueError(f"Page list does not contain original nonnegative identifiers: {values!r}")
    return tuple(sorted(set(values)))


def verified_turn(row):
    canon = page_bundle(row["gold_pages_verified"])
    if not canon or not row["applicable"] or row["annotation_level"] != "unit" or not row["units"]:
        return None
    units = []
    base = frozenset(canon)
    for unit in row["units"]:
        gold = frozenset(e["page"] for e in unit["evidence"] if e["strict"] and e["role"] == "gold" and e["page"] in base)
        copies = frozenset(e["page"] for e in unit["evidence"] if e["strict"] and e["role"] == "copy" and e["page"] not in base)
        if not gold:
            raise ValueError(f"Canonical pages cannot support an answer unit for {row['qid']}")
        units.append((gold, copies))

    # Keep every canonical page unless it can be exchanged for a selected strict copy.
    # All answer facts must retain a whole sufficient source, including facts with no copies.
    options = {base}
    for fit in product(*(tuple(sorted(gold | copies)) for gold, copies in units)):
        selected = frozenset(fit)
        missing = base - selected
        justified = {page for page in missing
                     if any(page in gold and fit[i] in copies for i, (gold, copies) in enumerate(units))}
        if justified:
            options.add(base.difference(justified) | selected)
    options = sorted(option for option in options if not any(other < option and other != base for other in options))
    options = [option for option in options if option == base or not base <= option]
    if base not in options:
        options.append(base)
    for option in options:
        if not all(option & (gold | copies) for gold, copies in units):
            raise ValueError(f"Option omits an independently required fact for {row['qid']}")
    bundles = (canon, *(tuple(sorted(option)) for option in sorted(options, key=lambda p: (len(p), tuple(sorted(p)))) if option != base))
    return {"id": row["qid"], "doc_id": row["doc_id"], "canonical": canon, "choices": bundles,
            "required_fact_count": len(units), "verified": True}


def intake(source):
    red = [json.loads(line) for line in (source / "mmlongbench_red.jsonl").read_text().splitlines()]
    original = json.loads((source / "mmlongbench_samples.json").read_text())
    verified = {}
    exclusions = Counter()
    for row in red:
        if row["split"] != "test":
            exclusions["development_page_level"] += 1
            continue
        turn = verified_turn(row)
        if turn is None:
            exclusions["test_no_verified_applicable_fact_bundle"] += 1
            continue
        key = (row["doc_id"], row["question"])
        if key in verified:
            raise ValueError("Duplicate verified author question identity")
        verified[key] = turn
    unanswerable_or_no_pages = 0
    joined, expanded = set(), []
    for position, row in enumerate(original):
        key = (row["doc_id"], row["question"])
        if key in verified:
            if key in joined:
                raise ValueError("Duplicate unchanged official-release question")
            joined.add(key)
            expanded.append({**verified[key], "chronology": position})
            continue
        canon = page_bundle(row["evidence_pages"])
        if row["answer_format"] == "None" or not canon:
            unanswerable_or_no_pages += 1
            continue
        expanded.append({"id": f"official:{position}", "doc_id": row["doc_id"], "chronology": position,
                         "canonical": canon, "choices": (canon,), "required_fact_count": None, "verified": False})
    strict = [{**row, "chronology": row["id"]} for row in verified.values()]
    return {"verified_test": strict, "expanded_author_workload": expanded}, {
        "original_release_total": len(original), "redundancy_release_total": len(red),
        "verified_test_joined_to_original": len(joined), "verified_test_unjoined_qids": sorted(
            row["id"] for key, row in verified.items() if key not in joined),
        "source_without_usable_gold_pages": unanswerable_or_no_pages, "redundancy_exclusions": dict(exclusions),
    }


def observe_lru(sequence, capacity, use_alternatives):
    cache = ()
    loaded, raw_pages, chosen_alternatives, hit_substitutions, potential_substitutions = 0, 0, 0, 0, 0
    for turn in sequence:
        canonical, *alternates = turn["choices"]
        warm = frozenset(cache)
        canonical_misses = len(set(canonical) - warm)
        misses = [len(set(bundle) - warm) for bundle in alternates]
        potential_substitutions += int(any(n < canonical_misses for n in misses))
        choice = canonical
        if use_alternatives and misses:
            best = min(zip(misses, alternates, strict=True), key=lambda row: (row[0], len(row[1]), row[1]))
            if best[0] < canonical_misses:
                choice = best[1]
                chosen_alternatives += 1
                hit_substitutions += int(best[0] == 0)
        loaded += len(set(choice) - warm)
        raw_pages += len(choice)
        cache = (*[page for page in cache if page not in choice], *choice)[-capacity:]
    return {"loaded_pages": loaded, "served_pages": raw_pages,
            "strict_alternative_turns": chosen_alternatives, "zero_miss_alternative_turns": hit_substitutions,
            "immediate_opportunities_on_own_cache_state": potential_substitutions}


def optimal_acquisitions(sequence, capacity, use_alternatives):
    # Exact offline optimum. Demand misses count even for a working set larger than
    # the between-turn retention bound. Pages only become available when served.
    groups = [tuple(map(frozenset, turn["choices"] if use_alternatives else (turn["canonical"],)))
              for turn in sequence]
    future = [frozenset() for _ in range(len(groups) + 1)]
    for i in range(len(groups) - 1, -1, -1):
        future[i] = future[i + 1].union(*groups[i])

    @lru_cache(maxsize=None)
    def solve(i, warm):
        if i == len(groups):
            return 0
        best = float("inf")
        for choice in groups[i]:
            loaded = len(choice - warm)
            relevant = (warm | choice) & future[i + 1]
            for retain in combinations(sorted(relevant), min(len(relevant), capacity)):
                best = min(best, loaded + solve(i + 1, frozenset(retain)))
        return best

    return solve(0, frozenset())


def safe_reduction(reference, candidate):
    return {"absolute_page_savings": reference - candidate,
            "relative_page_savings": (reference - candidate) / reference if reference else None}


def evaluate(sessions, seed, capacity):
    rng = Random(seed)
    totals = defaultdict(Counter)
    opportunities = {}
    for doc, chronological in sessions.items():
        sequence = list(chronological)
        if seed is not None:
            rng.shuffle(sequence)
        base = Counter(observe_lru(sequence, capacity, False))
        online = Counter(observe_lru(sequence, capacity, True))
        fixed = optimal_acquisitions(sequence, capacity, False)
        alternative = optimal_acquisitions(sequence, capacity, True)
        if not (alternative <= min(fixed, online["loaded_pages"]) and fixed <= base["loaded_pages"]):
            raise RuntimeError("Exact future-aware optimum violates its achievable bounds")
        totals["fixed_canonical_lru"].update(base)
        totals["strict_hit_oracle_lru"].update(online)
        totals["fixed_canonical_clairvoyant"]["loaded_pages"] += fixed
        totals["strict_alternatives_clairvoyant"]["loaded_pages"] += alternative
        if (base["loaded_pages"] != online["loaded_pages"] or fixed != alternative
                or online["strict_alternative_turns"] or base["immediate_opportunities_on_own_cache_state"]):
            opportunities[doc] = {
                "sequence": [turn["id"] for turn in sequence], "online_alternative_turns": online["strict_alternative_turns"],
                "online_zero_miss_alternative_turns": online["zero_miss_alternative_turns"],
                "fixed_lru_misses": base["loaded_pages"], "online_lexicographic_misses": online["loaded_pages"],
                "fixed_clairvoyant_misses": fixed, "alternative_clairvoyant_misses": alternative,
            }
    return {**totals,
            "online_savings": safe_reduction(totals["fixed_canonical_lru"]["loaded_pages"], totals["strict_hit_oracle_lru"]["loaded_pages"]),
            "clairvoyant_savings": safe_reduction(totals["fixed_canonical_clairvoyant"]["loaded_pages"],
                                                  totals["strict_alternatives_clairvoyant"]["loaded_pages"]),
            "opportunity_documents": opportunities}


def evaluate_cohort(turns):
    sessions = defaultdict(list)
    for turn in sorted(turns, key=lambda row: row["chronology"]):
        sessions[turn["doc_id"]].append(turn)
    return {
        "questions": len(turns), "documents": len(sessions),
        "multi_question_documents": sum(len(sequence) > 1 for sequence in sessions.values()),
        "questions_with_strict_page_substitutions": sum(len(turn["choices"]) > 1 for turn in turns),
        "questions_with_strict_page_substitutions_in_multi_question_documents": sum(
            len(turn["choices"]) > 1 for sequence in sessions.values() if len(sequence) > 1 for turn in sequence
        ),
        "required_multipage_canonical_questions": sum(len(turn["canonical"]) > 1 for turn in turns),
        "canonical_pages_without_reuse": sum(len(turn["canonical"]) for turn in turns),
        "per_capacity": {str(cap): {"registered": evaluate(sessions, None, cap),
                                    "random": {str(seed): evaluate(sessions, seed, cap) for seed in SEEDS}}
                         for cap in CAPACITIES},
    }


def run(out, archive_tool):
    out.mkdir(parents=True, exist_ok=False)
    inputs = acquire(out, archive_tool)
    cohorts, intake_counts = intake(out / "source")
    manifest = out / "workload.json"
    write_json(manifest, {"cohorts": cohorts, "intake": intake_counts})
    protocol = out / "protocol.json"
    write_json(protocol, {
        "scope": "No-model metadata simulation of fresh whole high-resolution page acquisitions and exact per-page vision-feature reuse. No decoder KV, OCR quality, or real latency was tested.",
        "ordered_sessions": "One independent cold-cache session per same-document source. Registered sequence is annotation qid on test alone and source question row order on the expanded workload, both proxies for chronology. Randomized independently per session.",
        "strict_alternatives": "Use only explicit strict role=copy in the unit-level author test file. All independent facts must retain sufficient evidence. Preserve canon pages unless a selected strict copy is linked to a fact on that page. Loose copies and direct_answer_elsewhere outside this rule are ignored.",
        "cohorts": {"verified_test": "All applicable author-confirmed unit-level test turns with verified sufficient canonical evidence.", "expanded_author_workload": "Original GitHub question roster, exact doc/question join to the verified test, all other nonempty available gold turns canonical only. Unaudited alternate evidence and canonical annotation errors may exist."},
        "canonical_reference": "Fixed verified author evidence when available; original gold metadata otherwise. This is a strong fixed-evidence oracle, no retriever run. Same whole-page identity and evidence ordering in both policies.",
        "cost_unit": "One miss on a distinct page required by the selected evidence bundle. Between-turn capacity in whole pages, with transient reads allowed. LRU uses sorted PDF page access within each turn; both clairvoyant policies use exact dynamic programming with optimal retention and no prefetch.",
        "online": "Pick a strict alternative iff it requires fewer missing pages than canonical under the current cache, ties preserve canonical. No future information.",
        "primary_capacity_pages": PRIMARY_CAPACITY, "capacities_pages": CAPACITIES, "shuffle_seeds": SEEDS,
        "screen_threshold_relative_acquisition_reduction": GATE,
        "sources": {"redundancy_version": ARXIV, "redundancy_wrapper_sha256": ARXIV_SHA, "original_version": SOURCE,
                    "source_file_sha256": inputs, "usage": "Local noncommercial research. The redundancy annotation release is CC BY-NC 4.0. Original GitHub repository ships Apache-2.0. Preserve notices; no PDFs, images, or third-party prediction ledgers retained."},
        "entrypoint_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "workload_sha256": sha256(manifest.read_bytes()).hexdigest(),
    })
    print(f"Prepared {[(name, len(rows)) for name, rows in cohorts.items()]} and froze {sha256(protocol.read_bytes()).hexdigest()}", flush=True)
    start = perf_counter()
    result = {name: evaluate_cohort(turns) for name, turns in cohorts.items()}
    write_json(out / "report.json", {"intake": intake_counts, "results": result, "simulation_seconds": perf_counter() - start,
                                    "protocol_sha256": sha256(protocol.read_bytes()).hexdigest()})
    print(f"Completed {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out-dir", type=Path, default=OUT)
    cli.add_argument("--archive-tool", default=shutil.which("bsdtar"), help="Executable for extracting official .7z members")
    args = cli.parse_args()
    if not args.archive_tool:
        cli.error("bsdtar is required to read the pinned official metadata archive")
    run(args.out_dir.resolve(), args.archive_tool)
