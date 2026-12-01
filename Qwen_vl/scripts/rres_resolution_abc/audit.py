"""Independently compare the completed report against the read-only raw journal."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import mean

from PIL import Image

from scripts.hawk_full.analyze_full import official_metrics
from scripts.rres_repair.common import read, save, sha, verify_freeze


ARMS = ("A", "B", "C")
PAIRS = (("B", "A"), ("C", "B"), ("C", "A"))


def consensus(prediction, answers, normalize):
    predicted = normalize(prediction)
    votes = sum(normalize(answer) == predicted for answer in answers)
    return 0.0 if votes == 0 else min(1.0, 0.3 * votes)


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Independent recomputation differs: {actual} versus {expected}")


def expected_rasters(item):
    size_a = (item["A_grid"][2] * 14, item["A_grid"][1] * 14)
    size_c = (item["C_grid"][2] * 14, item["C_grid"][1] * 14)
    with Image.open(item["image_path"]) as original:
        if original.mode not in ("RGB", "L"):
            raise ValueError(f"Unverified image color conversion for {item['id']}")
        rgb = original.convert("RGB")
    sampling = Image.Resampling.BICUBIC
    a = rgb.resize(size_a, resample=sampling)
    images = (a, a.resize(size_c, resample=sampling), rgb.resize(size_c, resample=sampling))
    return tuple(hashlib.sha256(image.tobytes()).hexdigest() for image in images)


def audit(run, analysis_name):
    digest = verify_freeze(run)
    manifest = read(run / "data/manifest.json")
    items = {r["id"]: r for r in manifest["items"]}
    targets = read(run / "data/targets_private.json")["targets"]
    refs = read(run / "data/references.json")
    report_path = run / analysis_name / "report.json"
    report = read(report_path)
    score_path = run / analysis_name / "scores.jsonl"
    published = {r["id"]: r for r in map(json.loads, score_path.read_text(encoding="utf-8").splitlines())}
    journal_path = run / "requests.sqlite"
    if journal_path.with_name(journal_path.name + "-wal").exists() and journal_path.with_name(
            journal_path.name + "-wal").stat().st_size:
        raise ValueError("Expected completed checkpointed journal")
    normalize = official_metrics().namespace["process_answer"]
    numbers = defaultdict(dict)
    latencies = defaultdict(list)
    matched_history = Counter()
    group_answers = defaultdict(dict)
    pairs = {}
    limitations = Counter()
    with closing(sqlite3.connect(journal_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
        if json.loads(db.execute("SELECT value FROM metadata WHERE key='freeze_sha256'").fetchone()[0]) != digest:
            raise ValueError("Journal points to a different freeze")
        counts = dict(db.execute("SELECT kind,COUNT(*) FROM records GROUP BY kind"))
        attempts = dict(db.execute("SELECT status,COUNT(*) FROM attempts GROUP BY status"))
        unmapped = db.execute(
            "SELECT COUNT(*) FROM records r WHERE NOT EXISTS ("
            "SELECT 1 FROM attempts a WHERE (a.kind,a.id,a.arm,a.repeat,a.cap,a.payload_json) = "
            "(r.kind,r.id,r.arm,r.repeat,r.cap,r.payload_json) AND a.status='qualified')"
        ).fetchone()[0]
        if (counts != {"gate": 12, "warmup": 3, "timing": 72, "qa": 849}
                or attempts != report["attempts"] or unmapped or "started" in attempts
                or attempts.get("qualified") != sum(counts.values())):
            raise ValueError("Journal records or provenance are incomplete")
        for kind, uid, arm, repeat, cap, value in db.execute(
                "SELECT kind,id,arm,repeat,cap,payload_json FROM records WHERE kind IN ('qa','timing')"):
            row = json.loads(value)
            item = items[uid]
            native = row["native"]
            grid = item["A_grid"] if arm == "A" else item["C_grid"]
            if native["image_grid_thw"] != [grid] or native["actual_keep_tokens"] != math.prod(grid) // 4:
                raise ValueError(f"Wrong actual grid or token count: {uid}/{arm}")
            pairs.setdefault((kind, uid, repeat), {})[arm] = (
                row["input_delivered_rgb_sha256"], row["input_a_rgb_sha256"],
                native["input_ids_sha256"], native["runtime"]["prefill"]["position_ids"]["sha256"],
                native["runtime"]["rope_deltas"],
            )
            if kind == "timing":
                if (uid not in manifest["timing_ids"] or cap != 16 or native["generated_tokens"] != 16
                        or row["resource"]["resource_competed"] or not native["force_length"]):
                    raise ValueError("Unqualified timing request")
                latencies[arm].append(native["elapsed_ms"])
                continue
            if cap != 2048 or native["force_length"]:
                raise ValueError("Wrong natural generation configuration")
            score = consensus(native["text"], targets[uid]["answers"], normalize)
            close(published[uid]["arms"][arm]["score"], score)
            if published[uid]["arms"][arm]["prediction"] != native["text"]:
                raise ValueError(f"Different raw answer published: {uid}/{arm}")
            numbers[uid][arm] = score
            group_answers[item["group"]][uid] = numbers[uid]
            if not native["text"].strip():
                limitations["empty_answers"] += 1
            if native["truncated"]:
                limitations["truncations"] += 1
            if row["resource"]["resource_competed"]:
                limitations["qa_competition"] += 1
            if arm in ("A", "C"):
                previous = refs[uid][arm]
                for field in ("text", "output_token_ids", "input_ids_sha256"):
                    matched_history[arm, field] += native[field] == previous[field]
    if numbers.keys() != items.keys() or published.keys() != items.keys():
        raise ValueError("Published and expected question IDs differ")
    expected = {uid: expected_rasters(item) for uid, item in items.items()}
    for (kind, uid, repeat), trio in pairs.items():
        a, b, c = (trio[arm] for arm in ARMS)
        if (a[0], b[0], c[0]) != expected[uid] or a[0] != b[1] or b[2:] != c[2:]:
            raise ValueError(f"Mismatched input ancestry or position IDs: {kind}/{uid}/{repeat}")
    for arm in ARMS:
        if len(latencies[arm]) != 24:
            raise ValueError("Missing timing repeats")
        cost = report["timing"]["arms"][arm]["elapsed_ms"]
        close(mean(latencies[arm]), cost["mean"])
    for group, rows in group_answers.items():
        result = report["groups"][group]
        for arm in ARMS:
            close(100 * mean(r[arm] for r in rows.values()), result["mean_scores_pct"][arm])
        for new, old in PAIRS:
            delta = [r[new] - r[old] for r in rows.values()]
            reported = result["contrasts"][f"{new}-{old}"]
            close(100 * mean(delta), reported["delta_pp"])
            if (sum(x > 0 for x in delta), sum(x < 0 for x in delta)) != (reported["gained"], reported["lost"]):
                raise ValueError("Independent question gain or loss counts differ")
    audit_dir = run / "independent_audit"
    output = audit_dir / "completion.json"
    save(output, {
        "passed": True, "freeze_sha256": digest, "journal_sha256": sha(journal_path),
        "report_path": str(report_path), "report_sha256": sha(report_path),
        "per_question_report_sha256": sha(score_path),
        "audit_source_sha256": sha(Path(__file__).resolve()),
        "counts": counts, "attempts": attempts, "official_scores_recomputed": counts["qa"],
        "official_score_disagreements": 0, "paired_interface_checks": len(pairs),
        "independently_reconstructed_raster_matches": 3 * len(pairs),
        "historical_exact_matches": {a: {key: value for (arm, key), value in matched_history.items() if arm == a}
                                     for a in ("A", "C")},
        "qa_observations": {key: limitations[key] for key in ("empty_answers", "truncations", "qa_competition")},
    })
    print(output, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--analysis-name", choices=("analysis", "analysis_v2"), default="analysis")
    args = parser.parse_args()
    audit(args.run.resolve(), args.analysis_name)
