"""Freeze label-free geometry, exact request rosters and the pinned native runtime."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import shutil

from scripts.rres_repair.common import ROOT, read, save, sha, status

from .cpu_gate import check
from .protocol import (
    ARMS, COUNTS, DOC, HARD_SECONDS, POST_LOAD_SECONDS, PRIOR, PRIOR_FREEZE, ROLES, RUN, TIMING_REPEATS, ordered,
)


def take_distinct(ids, items, used, maximum):
    chosen = []
    for uid in ids:
        parent = items[uid]["parent"]
        if parent not in used:
            chosen.append(uid)
            used.add(parent)
        if len(chosen) == maximum:
            break
    return chosen


def make_panel(items, plans):
    groups, main, crop_gates = {}, [], []
    for domain, role in ROLES.items():
        ids = [uid for uid, item in items.items() if item["dataset"] == domain]
        main.extend(ordered(ids, f"main-{role}"))
        used = set()
        groups[role] = take_distinct(ordered(ids, f"timing-{role}"), items, used, 12)
        if len(groups[role]) != 12:
            raise ValueError(f"Insufficient representative timing parents: {role}")
        eligible = [uid for uid in ids if any(plans[uid]["actions"][arm]["trim_applied"]
                                              for arm in ("trim106", "trim85"))]
        groups[f"cropped_{role}"] = take_distinct(ordered(eligible, f"timing-cropped-{role}"), items, used, 12)
        for arm in ("trim106", "trim85"):
            candidates = [uid for uid in ordered(eligible, f"gate-{role}-{arm}")
                          if plans[uid]["actions"][arm]["trim_applied"]]
            if candidates:
                crop_gates.append([candidates[0], arm])
    if {arm for _, arm in crop_gates} != {"trim106", "trim85"}:
        raise ValueError("Both crop arms need real-image native interface gates")
    timing = [uid for group in groups.values() for uid in group]
    historical = read(PRIOR/"panel.json")["gates"]
    expected = {
        "qa": len(main) + sum(plans[uid]["actions"][arm]["trim_applied"] for uid in main
                              for arm in ("trim106", "trim85")),
        "timing": len(timing) * len(ARMS) * TIMING_REPEATS,
        "warmup": len(ARMS), "gate": 2 * (len(historical) + len(crop_gates)),
    }
    return {"main": main, "timing": timing, "timing_groups": groups, "expected": expected,
            "crop_gates": crop_gates, "historical_gates": historical, "warmup": crop_gates[0][0],
            "post_load_seconds": POST_LOAD_SECONDS, "hard_seconds": HARD_SECONDS}


def snapshot(run, lineage):
    prior_freeze = PRIOR/"freeze.json"
    if sha(prior_freeze) != PRIOR_FREEZE or read(PRIOR/"status.json")["stage"] != "complete":
        raise ValueError("Pinned runtime or prior completed experiment changed")
    previous_snapshot = PRIOR/"snapshot"
    inherited = {row["path"]: row for row in read(prior_freeze)["files"]}
    entries = {name: row for name, row in inherited.items() if not Path(name).is_relative_to(PRIOR)}
    runtime = [previous_snapshot/"Qwen_vl/model/pruner.py"]
    for module, filenames in (
        ("hawk_full", ("engine.py", "resources.py", "storage.py", "variants.py", "analyze_full.py")),
        ("rres_repair", ("common.py", "telemetry.py")),
    ):
        runtime.extend(previous_snapshot/"Qwen_vl/scripts"/module/name for name in filenames)
    for path in runtime:
        if sha(path) != inherited[str(path)]["sha256"]:
            raise ValueError(f"Pinned executable source changed: {path}")
    live = ROOT/"Qwen_vl/scripts/rres_blank_trim"
    sources = {path: path.relative_to(ROOT) for path in sorted(live.glob("*.py"))}
    sources.update({path: path.relative_to(previous_snapshot) for path in runtime})
    for source in (DOC, ROOT/"docs/RESEARCH_CURRENT.md", ROOT/"AGENTS.md"):
        sources[source] = Path("navigation")/source.relative_to(ROOT)
    for source, rel in sources.items():
        target = run/"snapshot"/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        entries[str(target)] = {"path": str(target), "sha256": sha(target), "size": target.stat().st_size}
    for path in sorted([run/"panel.json", run/"cpu_gates.json", *list((run/"data").glob("*.json"))]):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    for row in lineage["sources"]:
        entries[row["path"]] = row
    save(run/"freeze.json", {"schema": 1, "files": [entries[key] for key in sorted(entries)],
                             "navigation": "snapshot only", "prior_frozen_runtime": PRIOR_FREEZE})
    return len(entries), sha(run/"freeze.json")


def prepare(run):
    if any((run/name).exists() for name in ("freeze.json", "launch.json", "requests.sqlite", "snapshot")):
        raise FileExistsError("Preserving an existing frozen run or launch attempt")
    status(run, "cpu_preflight")
    data = run/"data"
    lineage = read(data/"lineage.json")
    for name, digest in lineage["files"].items():
        if sha(data/name) != digest:
            raise ValueError(f"Verified prepared input changed: {name}")
    items = {row["id"]: row for row in read(data/"manifest.json")}
    coverage = read(data/"geometry_coverage.json")
    if (sha(data/"plans.json") != coverage["plans_sha256"] or
            sha(Path(__file__).with_name("geometry.py")) != coverage["blank_geometry_source"]["sha256"]):
        raise ValueError("Geometry source or frozen plan differs from CPU coverage audit")
    plans = read(data/"plans.json")
    if Counter(item["dataset"] for item in items.values()) != COUNTS or items.keys() != plans.keys():
        raise ValueError("Full official roster or CPU geometry is incomplete")
    panel = make_panel(items, plans)
    gates = check(run, items, plans, panel["crop_gates"])
    save(run/"panel.json", panel)
    save(run/"cpu_gates.json", gates)
    count, digest = snapshot(run, lineage)
    status(run, "prepared", freeze_sha256=digest, dependencies=count,
           expected=panel["expected"], geometry_coverage=coverage)
    print(f"Frozen {count} dependencies, SHA-256 {digest}; expected {panel['expected']}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    prepare(parser.parse_args().run.resolve())
