"""Select and freeze the paired native/A diagnostic and outcome-blind supplement."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import closing
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

from scripts.hawk_full.analyze_full import official_metrics, target_split
from scripts.rres_night_uniform.report import COLORS
from scripts.rres_repair.common import COUNTS, ROOT, read, save, sha, status, verify_freeze


PRIOR = ROOT / "Qwen_vl/outputs/rres_shallow_dense/run_20261124"
RUN = ROOT / "Qwen_vl/outputs/rres_shallow_supplement/run_20261124"
PREREG = ROOT / "docs/rres_shallow_supplement_prereg_20261124.md"
PRIOR_HASHES = {
    "freeze.json": "596458ff71548de60a102db1f9cf3dc2e04432e8fb1d484d09f52305fa214816",
    "analysis/scores.jsonl": "e9e2201496f57198a5204d4177465c920b259652c4aea8fbdd441bf5ff434c94",
    "requests.sqlite": "8d81b54d75b516d05b4246a3d2c1329a6371aa4e1a015ac062fa845c15f2dc54",
    "status.json": "c6ae2f35263de49cefef0381cf9d8233236d9a82698f56a0753152146f775cac",
}
SALT = "rres-shallow-supplement-20261124"
PRIMARY = {"text_random": ("TextVQA_VAL", 256), "chart_random": ("ChartQA_TEST", 128),
           "real_random": ("RealWorldQA", 96)}


def rank(role, value):
    return hashlib.sha256(f"{SALT}/{role}/{value}".encode()).digest()


def one_per_parent(ids, items, role):
    by_parent = defaultdict(list)
    for uid in ids:
        by_parent[items[uid]["parent"]].append(uid)
    return [min(by_parent[parent], key=lambda uid: rank(role + "/question", uid))
            for parent in sorted(by_parent, key=lambda parent: rank(role + "/parent", parent))]


def require_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen dependency changed: {path}")


def source_data():
    for name, digest in PRIOR_HASHES.items():
        require_hash(PRIOR / name, digest)
    if read(PRIOR / "status.json")["stage"] != "complete":
        raise ValueError("Predecessor A evaluation did not finish")
    known = {Path(row["path"]): row for row in read(PRIOR / "freeze.json")["files"]}
    names = ("panel.json", "data/manifest.json", "data/geometry.json", "data/targets_private.json",
             "data/source_sizes.json", "data/references.jsonl")
    for name in names:
        require_hash(PRIOR / name, known[PRIOR / name]["sha256"])
    manifest = read(PRIOR / "data/manifest.json")
    items = {row["id"]: row for row in manifest["items"]}
    labels = read(PRIOR / "data/targets_private.json")["targets"]
    with (PRIOR / "analysis/scores.jsonl").open(encoding="utf-8") as stream:
        references = {row["id"]: row for row in map(json.loads, stream)}
    if (len(manifest["items"]) != sum(COUNTS.values()) or len(items) != len(manifest["items"])
            or items.keys() != references.keys() or items.keys() != labels.keys()
            or Counter(item["dataset"] for item in items.values()) != COUNTS):
        raise ValueError("Unexpected predecessor QA coverage")
    return items, labels, references, known


def make_panel(items, labels, references, geometry):
    prior_panel = read(PRIOR / "panel.json")
    groups = {name: one_per_parent(prior_panel["main"][domain], items, name)[:n]
              for name, (domain, n) in PRIMARY.items()}
    colors = [uid for uid in prior_panel["main"]["ChartQA_TEST"]
              if target_split(labels[uid]) == "test_human" and COLORS.search(items[uid]["question"])]
    if len(colors) != 232 or {uid for uid, row in references.items() if row.get("chart_human_color")} != set(colors):
        raise ValueError("ChartQA human-color population differs from frozen A results")
    groups["chart_color"] = colors
    primary_parents = {items[uid]["parent"] for ids in groups.values() for uid in ids}
    blocked = set(primary_parents)
    availability = {}
    for domain, prefix in (("TextVQA_VAL", "text"), ("ChartQA_TEST", "chart")):
        for native_score, candidate_score, suffix in ((1., 0., "native_win"), (0., 1., "a_win")):
            group = prefix + "_" + suffix
            eligible = [uid for uid in prior_panel["main"][domain]
                        if references[uid]["scores"]["rres20"] == native_score
                        and references[uid]["scores"]["shallow_dense"] == candidate_score]
            remaining = [uid for uid in eligible if items[uid]["parent"] not in blocked]
            distinct = one_per_parent(remaining, items, group)
            chosen = distinct[:24]
            groups[group] = chosen
            availability[group] = {
                "strict_questions_before_exclusions": len(eligible),
                "strict_parents_before_exclusions": len({items[uid]["parent"] for uid in eligible}),
                "strict_distinct_parents_available": len(distinct), "requested": 24, "selected": len(chosen),
            }
            blocked.update(items[uid]["parent"] for uid in chosen)
    main = list(dict.fromkeys(uid for ids in groups.values() for uid in ids))
    timing = []
    for domain in COUNTS:
        previous = [uid for uid in prior_panel["timing"] if items[uid]["dataset"] == domain]
        if len(previous) != 24 or len({items[uid]["parent"] for uid in previous}) != 24:
            raise ValueError(f"Unexpected timing predecessor: {domain}")
        timing.extend(sorted(previous, key=lambda uid: rank("supplement-timing", items[uid]["parent"]+"/"+uid))[:12])
    max_uid = max(items, key=lambda uid: geometry[uid]["rres20"]["tokens"])
    gates = list(dict.fromkeys([*prior_panel["gates"], max_uid]))
    panel = {"groups": groups, "main": main, "timing": timing, "gates": gates}
    return panel, availability


def verify_reference_requests(ids, items, labels, refs):
    ledger = PRIOR / "requests.sqlite"
    wal = ledger.with_name(ledger.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Prior journal has uncheckpointed rows")
    metrics = official_metrics()
    arms = Counter()
    with closing(sqlite3.connect(ledger.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        for uid in ids:
            ref, item = refs[uid], items[uid]
            if ref["dataset"] != item["dataset"] or ref["parent"] != item["parent"]:
                raise ValueError(f"Source parent or domain changed: {uid}")
            for arm, prediction in ref["predictions"].items():
                if abs(metrics.score(item["dataset"], prediction, labels[uid])["raw_score"] - ref["scores"][arm]) > 1e-9:
                    raise ValueError(f"Historical QA score mismatch: {uid}/{arm}")
            new_arms = ["shallow_dense"] + (["uniform_matched"] if item["dataset"] == "TextVQA_VAL" else [])
            for arm in new_arms:
                rows = db.execute("SELECT dataset,parent,payload_json FROM records WHERE "
                                  "kind='qa' AND id=? AND arm=? AND repeat=0 AND cap=2048", (uid, arm)).fetchall()
                if len(rows) != 1:
                    raise ValueError(f"Missing or duplicate predecessor A request: {uid}/{arm}")
                domain, parent, payload = rows[0]
                raw = json.loads(payload)
                if (domain != item["dataset"] or parent != item["parent"] or raw["status"] != "complete"
                        or raw["prompt"] != item["prompt"] or raw["image_path"] != item["image_path"]
                        or raw["text"] != ref["predictions"][arm] or raw["output_token_ids"] != ref["output_ids"][arm]
                        or raw["actual_keep_tokens"] != ref["visual_tokens"][arm]
                        or raw["image_grid_thw"] != ref["grids"][arm]):
                    raise ValueError(f"Raw predecessor request mismatch: {uid}/{arm}")
                arms[arm] += 1
    return dict(arms)


def prepare_data(run, items, labels, refs, known):
    geometry = read(PRIOR / "data/geometry.json")
    sizes = read(PRIOR / "data/source_sizes.json")
    panel, availability = make_panel(items, labels, refs, geometry)
    ids = sorted(set(panel["main"] + panel["timing"] + panel["gates"]))
    images = {Path(items[uid]["image_path"]): items[uid]["image_sha256"] for uid in ids}
    for path, digest in images.items():
        if known[path]["sha256"] != digest:
            raise ValueError(f"Manifest image differs from prior freeze: {path}")
        require_hash(path, digest)
    raw_checks = verify_reference_requests(ids, items, labels, refs)
    data = run / "data"
    panel.update(items_manifest=str(data/"manifest.json"), targets=str(data/"targets_private.json"),
                 references=str(data/"references.jsonl"))
    with TemporaryDirectory(prefix=".prepare-", dir=run) as scratch:
        staged = Path(scratch) / "data"
        save(staged/"manifest.json", {"items": [items[uid] for uid in ids]})
        save(staged/"geometry.json", {uid: geometry[uid] for uid in ids})
        save(staged/"source_sizes.json", {uid: sizes[uid] for uid in ids})
        save(staged/"targets_private.json", {"targets": {uid: labels[uid] for uid in ids}})
        with (staged/"references.jsonl").open("x", encoding="utf-8") as out:
            for uid in ids:
                out.write(json.dumps(refs[uid], ensure_ascii=False, allow_nan=False)+"\n")
        if data.exists():
            for path in staged.iterdir():
                require_hash(data/path.name, sha(path))
        else:
            staged.rename(data)
    save(run/"panel.json", panel)
    save(run/"cpu_gates.json", {
        "passed": True, "main_questions": len(panel["main"]), "unique_images_all_roles": len(images),
        "all_role_questions": len(ids), "group_counts": {k: len(v) for k,v in panel["groups"].items()},
        "chart_random_color_question_overlap": len(set(panel["groups"]["chart_random"]) & set(panel["groups"]["chart_color"])),
        "diagnostic_availability": availability, "timing_questions": len(panel["timing"]),
        "raw_prior_replays_verified": raw_checks,
        "source_eligible_populations": dict(COUNTS), "sampling_salt": SALT,
    })
    return images


def freeze(run, images, known):
    package = Path(__file__).resolve().parent
    required = {"prepare.py", "runtime.py", "worker.py", "report.py", "protocol.py"}
    current = {p.name: p for p in package.glob("*.py")}
    if missing := required - current.keys():
        raise FileNotFoundError(f"Incomplete supplement source: {sorted(missing)}")
    copies = {Path("Qwen_vl/scripts/rres_shallow_supplement")/k: p for k,p in current.items()}
    old_code = PRIOR / "snapshot/Qwen_vl"
    for path in known:
        if not path.is_relative_to(old_code):
            continue
        relative = path.relative_to(old_code)
        if relative.parent == Path("scripts/rres_shallow_dense") and path.name not in ("runtime.py", "report.py", "protocol.py"):
            continue
        require_hash(path, known[path]["sha256"])
        copies[Path("Qwen_vl")/relative] = path
    for path in (PREREG, ROOT/"AGENTS.md", ROOT/"docs/RESEARCH_CURRENT.md"):
        copies[Path("navigation")/path.relative_to(ROOT)] = path
    entries = {p: row for p,row in known.items() if p in images or
               (row.get("roles") and row["roles"] != ["full_data"])}
    paths = [PRIOR/name for name in PRIOR_HASHES] + [run/"panel.json", run/"cpu_gates.json", *(run/"data").iterdir()]
    with TemporaryDirectory(prefix=".snapshot-", dir=run) as scratch:
        staged = Path(scratch) / "snapshot"
        for rel, source in copies.items():
            dst = staged / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dst)
        staged.rename(run/"snapshot")
    paths.extend(run/"snapshot"/rel for rel in copies)
    for path in paths:
        entries[path] = {"path": str(path), "size": path.stat().st_size, "sha256": sha(path)}
    save(run/"freeze.json", {"schema": 1, "files": [entries[key] for key in sorted(entries)],
                            "navigation": "snapshot only", "predecessor": PRIOR_HASHES})
    digest = verify_freeze(run)
    status(run, "prepared", freeze_sha256=digest, dependencies=len(entries))
    return digest


def prepare(run, data_only=False):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run/"prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if any((run/name).exists() for name in ("freeze.json", "snapshot", "requests.sqlite", "launch.json")):
            raise FileExistsError("Preserving an existing frozen supplement or run")
        items, labels, refs, known = source_data()
        images = prepare_data(run, items, labels, refs, known)
        return read(run/"cpu_gates.json") if data_only else freeze(run, images, known)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--data-only", action="store_true")
    args = parser.parse_args()
    print(prepare(args.run_dir, args.data_only), flush=True)
