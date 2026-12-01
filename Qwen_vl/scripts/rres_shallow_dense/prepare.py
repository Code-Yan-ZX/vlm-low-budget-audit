"""Prepare the full official roster and freeze the shallow dense-grid run on CPU."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from scripts.rres_repair.common import COUNTS, ROOT, read, save, sha, status, verify_freeze


OUTPUTS = ROOT / "Qwen_vl/outputs"
NIGHT = OUTPUTS / "rres_night_uniform/run_20261120"
HAWK = OUTPUTS / "hawk_full/run_20261118"
SAME_PIXEL = OUTPUTS / "hawk_same_pixel/run_20261123"
DEFAULT_RUN = OUTPUTS / "rres_shallow_dense/run_20261124"
PREREG = ROOT / "docs/rres_shallow_dense_prereg_20261124.md"
FREEZES = {
    NIGHT: "0ff7d2d22e9807a2f738ddabd2828ae997059112d871e7607aa5ac9d6b62a51b",
    SAME_PIXEL: "553bec4254d04886a78719d5b56e0e162f2a37937cc020840324c77438811a75",
}
SCORES_DIGEST = "06cc556b25bd275945a546ef64a8973dcd2754e405546d7bc6c353bc82a71072"
AUDIT_DIGEST = "48937e2d77473a5b147feedb22a9954279873e10fb969d2d746a901cfd557b2d"
STOCK = ("rres20", "uniform106", "uniform112")
ARMS = (*STOCK, "hawk20")


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed frozen input: {path}")


def previous_files():
    result = {}
    for run, digest in FREEZES.items():
        freeze = run / "freeze.json"
        check(freeze, digest)
        result[run] = {Path(row["path"]): row for row in read(freeze)["files"]}
    return result


def panel_for(run, items, prior):
    for domain, count in COUNTS.items():
        expected = {uid for uid, row in items.items() if row["dataset"] == domain}
        roster = prior["main"][domain]
        timed = [items[uid]["parent"] for uid in prior["timing"] if uid in expected]
        if (len(expected) != count or len(roster) != count or set(roster) != expected
                or len(timed) != 24 or len(set(timed)) != 24):
            raise ValueError(f"Invalid full or timing roster for {domain}")
    gates = prior["gates"]
    if len(gates) != 3 or {items[uid]["dataset"] for uid in gates} != COUNTS.keys():
        raise ValueError("Expected the three original domain gates")
    excluded = {items[uid]["parent"] for uid in [*prior["timing"], *gates]}
    representatives = {}
    for uid in sorted(prior["main"]["TextVQA_VAL"]):
        parent = items[uid]["parent"]
        if parent not in excluded:
            representatives.setdefault(parent, uid)
    salt = "rres-shallow-dense-calibration"
    calibration = sorted(representatives.values(),
                         key=lambda uid: hashlib.sha256(f"{salt}/{uid}".encode()).digest())[:12]
    if len(calibration) != 12:
        raise ValueError("Insufficient distinct calibration parents")
    data = run / "data"
    return {"items_manifest": str(data / "manifest.json"), "targets": str(data / "targets_private.json"),
            "historical_scores": str(data / "references.jsonl"), "references": str(data / "references.jsonl"),
            "main": prior["main"], "timing": prior["timing"], "gates": gates,
            "calibration": calibration, "calibration_salt": salt}


def inspect_inputs(items, labels, plans, scores, history, known):
    if set(items) != set(labels) or set(items) != set(plans) or set(items) != set(history):
        raise ValueError("Roster, geometry, history and target IDs disagree")
    images, sizes, seen = {}, {}, set()
    with scores.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            uid = row["id"]
            item, geometry = items[uid], plans[uid]
            if (uid in seen or row["dataset"] != item["dataset"] or row["parent"] != item["parent"]
                    or row["scores"].keys() != set(ARMS) or set(geometry) != set(STOCK)):
                raise ValueError(f"Invalid paired historical scores: {uid}")
            seen.add(uid)
            path = Path(item["image_path"])
            images[path] = item["image_sha256"]
            if known[path]["sha256"] != images[path] or item["parent"] != "pixel_" + item["pixel_sha256"]:
                raise ValueError(f"Source identity mismatch: {uid}")
            sizes[uid] = history[uid]["rres20"]["source_image_size"]
            for arm in ARMS:
                if (not 0 <= row["scores"][arm] <= 1 or not row["output_ids"][arm]
                        or row["truncated"][arm]):
                    raise ValueError(f"Unexpected historical answer: {uid}/{arm}")
                if arm in STOCK:
                    grid = geometry[arm]["grid"]
                    t, h, w = grid
                    if (min(h, w) <= 0 or h % 2 or w % 2 or t != 1 or row["grids"][arm] != [grid]
                            or h*w//4 != geometry[arm]["tokens"] or row["visual_tokens"][arm] != h*w//4):
                        raise ValueError(f"Invalid stock visual geometry: {uid}/{arm}")
                if arm in ("rres20", "hawk20"):
                    ref = history[uid][arm]
                    if (ref["output_token_ids"] != row["output_ids"][arm] or ref["score"] != row["scores"][arm]
                            or ref["prompt"] != item["prompt"] or ref["image_path"] != item["image_path"]
                            or ref["source_image_size"] != sizes[uid]):
                        raise ValueError(f"Baseline request identity differs: {uid}/{arm}")
    if seen != items.keys() or len(images) != 5437:
        raise ValueError("Incomplete reference scores or source-image inventory")
    return images, sizes


def prepare_inputs(run, known):
    data = run / "data"
    copies = {"manifest.json": HAWK / "data/manifest.json", "targets_private.json": HAWK / "data/targets_private.json",
              "geometry.json": NIGHT / "data/geometry.json", "references.jsonl": NIGHT / "analysis/scores.jsonl"}
    inputs = (copies["manifest.json"], copies["targets_private.json"], copies["geometry.json"],
              NIGHT / "panel.json", NIGHT / "data/history.json")
    sources = {path: known[NIGHT][path]["sha256"] for path in inputs}
    sources[copies["references.jsonl"]] = SCORES_DIGEST
    sources[NIGHT / "independent_audit/completion.json"] = AUDIT_DIGEST
    raw = (NIGHT / "requests.sqlite", HAWK / "results.sqlite3")
    sources.update({path: known[SAME_PIXEL][path]["sha256"] for path in raw})
    for path, digest in sources.items():
        check(path, digest)
    if any(path.with_name(path.name + "-wal").stat().st_size for path in raw
           if path.with_name(path.name + "-wal").exists()):
        raise ValueError("Historical SQLite ledger has pending writes")
    prior_audit = read(NIGHT / "independent_audit/completion.json")
    if not prior_audit["complete"] or prior_audit["score_disagreements"] or prior_audit["timing_disagreements"]:
        raise ValueError("Pinned historical results did not pass independent verification")
    manifest = read(copies["manifest.json"])
    items = {row["id"]: row for row in manifest["items"]}
    if (len(items) != len(manifest["items"]) or len(items) != sum(COUNTS.values())
            or manifest["dataset_counts"] != COUNTS):
        raise ValueError("Full three-domain roster identities differ")
    panel = panel_for(run, items, read(NIGHT / "panel.json"))
    images, sizes = inspect_inputs(items, read(copies["targets_private.json"])["targets"],
                                  read(copies["geometry.json"]), copies["references.jsonl"],
                                  read(NIGHT / "data/history.json"), known[NIGHT])
    for path, digest in images.items():
        check(path, digest)
    if data.exists():
        for name, path in copies.items():
            check(data / name, sources[path])
        if read(data / "source_sizes.json") != sizes:
            raise ValueError("Previously prepared source sizes changed")
    else:
        with TemporaryDirectory(prefix=".prepare-", dir=run) as scratch:
            prepared = Path(scratch) / "data"
            prepared.mkdir()
            for name, path in copies.items():
                destination = prepared / name
                shutil.copyfile(path, destination)
                check(destination, sources[path])
            save(prepared / "source_sizes.json", sizes)
            prepared.rename(data)
    records = {str(path): digest for path, digest in sources.items()}
    save(run / "panel.json", panel)
    save(data / "reference_index.json", {
        "baseline_arms": list(ARMS), "sources": records,
        "raw_ledgers": {arm: str(raw[1] if arm in ("rres20", "hawk20") else raw[0]) for arm in ARMS},
        "scores_source": str(copies["references.jsonl"]),
    })
    save(run / "cpu_gates.json", {
        "passed": True, "questions_by_domain": dict(COUNTS), "images_byte_verified": len(images),
        "paired_reference_rows": len(items) * len(ARMS), "timing_distinct_parents_by_domain": 24,
        "calibration_distinct_parents": len(panel["calibration"]),
        "scope": "Full previous official public panels. Answers and historical scores are for evaluation and gates.",
    })
    return sources, images


def snapshot(run, prereg, known, sources, images):
    runtime = ["model/pruner.py", *[f"scripts/hawk_full/{name}.py" for name in
                                   ("engine", "analyze_full", "resources", "storage", "variants")],
               "scripts/rres_repair/common.py", "scripts/rres_repair/telemetry.py",
               "scripts/rres_night_uniform/common.py", "scripts/rres_night_uniform/report.py"]
    package = Path(__file__).resolve().parent
    required = {"prepare.py", "runtime.py", "worker.py", "launch.py", "report.py", "protocol.py"}
    local = sorted(package.glob("*.py"))
    missing = required - {p.name for p in local}
    if missing:
        raise FileNotFoundError(f"New runtime files missing: {sorted(missing)}")
    copies = {Path("Qwen_vl/scripts/rres_shallow_dense") / p.name: p for p in local}
    for name in runtime:
        source = NIGHT / "snapshot/Qwen_vl" / name
        check(source, known[NIGHT][source]["sha256"])
        copies[Path("Qwen_vl") / name] = source
    for doc in (prereg, ROOT / "AGENTS.md", ROOT / "docs/RESEARCH_CURRENT.md"):
        copies[Path("navigation") / doc.relative_to(ROOT)] = doc
    inherited = {path: row for path, row in known[NIGHT].items()
                 if path in images or (row.get("roles") and row["roles"] != ["full_data"])}
    for path, digest in sources.items():
        inherited[path] = {"path": str(path), "size": path.stat().st_size, "sha256": digest}
    for previous, digest in FREEZES.items():
        path = previous / "freeze.json"
        inherited[path] = {"path": str(path), "size": path.stat().st_size, "sha256": digest}
    # Publish the executable snapshot after all copies, so preparation can be retried.
    snapshot_dir = run / "snapshot"
    with TemporaryDirectory(prefix=".snapshot-", dir=run) as scratch:
        staged = Path(scratch) / "snapshot"
        for rel, source in copies.items():
            target = staged / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        staged.rename(snapshot_dir)
    files = [snapshot_dir / rel for rel in copies]
    files.extend((run / "panel.json", run / "cpu_gates.json", *(run / "data").iterdir()))
    for path in files:
        inherited[path] = {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}
    save(run / "freeze.json", {"schema": 1, "files": [inherited[p] for p in sorted(inherited)],
                              "navigation": "snapshot only",
                              "weight_verification": "Prior byte digests, current size and mtime checks"})
    digest = verify_freeze(run)
    status(run, "prepared", freeze_sha256=digest, dependencies=len(inherited))
    return digest


def prepare(run, *, data_only=False, prereg=PREREG):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / "prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if any((run/p).exists() for p in ("freeze.json", "snapshot", "requests.sqlite", "launch.json")):
            raise FileExistsError(f"Preserving previous freeze or execution in {run}")
        known = previous_files()
        sources, images = prepare_inputs(run, known)
        if data_only:
            return f"Prepared {sum(COUNTS.values())} QA rows and {len(images)} verified images"
        return snapshot(run, Path(prereg).resolve(), known, sources, images)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--prereg", type=Path, default=PREREG)
    args = parser.parse_args()
    print(prepare(args.run_dir, data_only=args.data_only, prereg=args.prereg), flush=True)
