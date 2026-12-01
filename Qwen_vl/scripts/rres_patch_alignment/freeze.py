"""Freeze new source and registered rasters for the bounded reading experiment."""

import argparse
from pathlib import Path
import shutil

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, verify_freeze

from .report import EDITED_COHORT, PHASES
from .worker import NATURAL_CAP, Panel, RUN


SOURCE = ROOT / "Qwen_vl"
REFERENCE = SOURCE / "outputs/rres_evidence_full/run_20261126/baselines/freeze.json"
PACKAGES = ("rres_patch_alignment", "hawk_full", "rres_repair")
DATA_HELPERS = ("rres_auto_roi/data.py", "rres_field_distill/data.py", "rres_keep_where/data.py",
                "rres_foveated_canvas/data.py", "student_transfer/data.py")
DOCUMENTS = ("rres_patch_alignment_prereg_20261127.md", "RESEARCH_CURRENT.md")


def stage_for(manifest):
    items = {item["id"]: item for item in manifest["items"]}
    all_arms = {arm for item in items.values() for arm in item["views"]}
    timing_arms = [arm for arm in PHASES if any(arm in items[uid]["views"] for uid in manifest["timing"])]
    timing_repeats = 2
    counts = dict(qa=sum(len(item["views"]) for item in items.values()),
                  gate=sum(len(items[uid]["views"]) + 1 for uid in manifest["gates"]))
    if manifest["timing"]:
        counts.update(warmup=len(timing_arms), timing=timing_repeats * sum(
            arm in items[uid]["views"] for uid in manifest["timing"] for arm in timing_arms))
    return dict(seconds=3000, natural_cap=NATURAL_CAP, timing_arms=timing_arms, timing_repeats=timing_repeats,
                higher_budget_arms=sorted(all_arms & {"upsample", "question_uniform118"}),
                expected_counts=counts)


def freeze(run):
    if any((run / filename).exists() for filename in ("snapshot", "status.json", "freeze.json")):
        raise FileExistsError(f"Execution with these paths already exists: {run}")
    manifest = read(run / "data/manifest.json")
    targets = read(run / "data/targets_private.json")["targets"]
    if set(targets) != {item["id"] for item in manifest["items"]}:
        raise ValueError("The answer panel does not cover the frozen question roster")
    edited = [item for item in manifest["items"] if item["cohort"] == EDITED_COHORT]
    natural = [item for item in manifest["items"] if item["cohort"] == "natural"]
    if (len(edited) != 256 or len({item["parent"] for item in edited}) != 128
            or len(natural) != 64 or len({item["parent"] for item in natural}) != 64
            or {item["parent"] for item in edited} & {item["parent"] for item in natural}
            or len(manifest["timing"]) != 16 or len(manifest["gates"]) != 5):
        raise ValueError("The number of independent families, questions, or gates differs from the protocol")
    save(run / "stage.json", stage_for(manifest))
    panel = Panel(run)
    preflight = panel.preflight()
    save(run / "freeze_preflight.json", preflight)
    paths = {run / "stage.json", run / "freeze_preflight.json"}
    paths.update(path for path in (run / "data").glob("*") if path.is_file() and path.suffix in {".json", ".png"})
    for item in panel.items.values():
        paths.update(Path(view["image_path"]) for view in item["views"].values())
        source = Path(item["source_image_path"])
        if sha(source) != item["source_image_sha256"]:
            raise ValueError(f"Original source photo changed for {item['id']}")
        paths.add(source)
        if item.get("stock_reference"):
            paths.add(Path(item["stock_reference"]["image_path"]))

    snapshot = run / "snapshot/Qwen_vl"
    snapshot.mkdir(parents=True, exist_ok=False)
    sources = [path for name in PACKAGES for path in sorted((SOURCE / "scripts" / name).glob("*.py"))]
    sources.extend(SOURCE / "scripts" / path for path in DATA_HELPERS)
    sources.append(SOURCE / "model/pruner.py")
    for path in sources:
        target = snapshot / path.relative_to(SOURCE)
        target.parent.mkdir(parents=True, exist_ok=True)
        paths.add(Path(shutil.copy2(path, target)))
    navigation = snapshot.parent / "navigation"
    navigation.mkdir()
    for name in DOCUMENTS:
        paths.add(Path(shutil.copy2(ROOT / "docs" / name, navigation)))

    upstream = read(REFERENCE)["files"]
    entries = {entry["path"]: entry for entry in upstream
               if Path(entry["path"]).is_relative_to(MODEL) or Path(entry["path"]).is_relative_to(UPSTREAM)
               or "/site-packages/" in entry["path"]}
    for path in sorted(paths):
        entries[str(path)] = {"path": str(path), "sha256": sha(path), "size": path.stat().st_size}
    save(run / "freeze.json", {"files": list(entries.values()), "reference_freeze": str(REFERENCE),
                               "reference_freeze_sha256": sha(REFERENCE)})
    return verify_freeze(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    print(freeze(parser.parse_args().run_dir.resolve()), flush=True)
