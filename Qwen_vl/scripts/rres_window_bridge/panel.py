"""Lock an exposed geometry-only mechanism panel and the fresh exclusion registry."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.rres_axis_confirm.data import RUN as AXIS_CONFIRM
from scripts.rres_axis_confirm.data import checked_roster, historical_registry
from scripts.rres_axis_sampling.data import extend_registry
from scripts.rres_repair.common import ROOT, read, save, sha

from .bridge import HIGH, STOCK, candidate, partition
from .development import BOXED, RUN as OLD_DEVELOPMENT, crossed


RUN = ROOT / "Qwen_vl/outputs/rres_window_bridge/mechanism_plan_20261127"
SALT = "rres-window-bridge-mechanism-20261127"
ARMS = ("question_uniform118", "window_identity", "window_horizontal", "window_vertical")
ARM_ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
STRATA = {"join": 11, "split": 13, "neutral": 16}
TIMING_COUNT, TIMING_REPEATS = 16, 2


def read_bound(path, freeze):
    digest = sha(path)
    if not any(entry["path"] == str(path) and entry.get("sha256") == digest
               for entry in read(freeze)["files"]):
        raise ValueError(f"Source changed since the exposed roster was frozen: {path}")
    return read(path), digest


def natural_exclusions():
    """Consume only source identities of all 2,048 reserved axis confirmation images."""
    registry, witness = historical_registry()
    before = registry.snapshot_counts()
    confirmation, source = checked_roster(AXIS_CONFIRM, 2048)
    extend_registry(registry, confirmation, source["manifest"])
    after = registry.snapshot_counts()
    if after["parents"] - before["parents"] != 2048:
        raise ValueError("The previously audited axis confirmation no longer has 2,048 independent source IDs")
    return registry, witness | {"axis_confirmation": source, "pre_confirmation": before,
                                "after_confirmation": after,
                                "axis_confirmation_votes_or_predictions_accessed": False}


def rank(purpose, key):
    return sha256(f"{SALT}/{purpose}/{key}".encode()).digest(), key


def geometry(item):
    return {arm: {"grid": item[f"{prefix}_grid"], "pixels": item[f"{prefix}_pixels"],
                  "tokens": item[f"{prefix}_tokens"]}
            for arm, prefix in ((STOCK, "A"), (HIGH, "C"))}


def target_stratum(item):
    if candidate({"question": item["question"], "geometry": geometry(item)})[1] is None:
        return None
    box, grid = item["known_roi"], item["C_grid"]
    y, x = (side // 2 % 4 for side in grid[1:])
    if crossed(box, grid, "y") or crossed(box, grid, "y", phase=28 * y):
        return None
    before, after = crossed(box, grid, "x"), crossed(box, grid, "x", phase=28 * x)
    if before and after:
        return None
    return "join" if before else "split" if after else "neutral"


def cell_edges(layout):
    offset, edges = 0, set()
    for size in layout.lengths:
        cells = layout.cells[offset:offset + size // 4]
        offset += size // 4
        edges.update((a, b) for a in cells for b in cells if a < b)
    return edges


def dose_readout(item):
    height, width = (side // 2 for side in item["C_grid"][1:])
    y, x = height % 4, width % 4
    stock = cell_edges(partition(height, width))
    x_edges = cell_edges(partition(height, width, phase_x=x))
    y_edges = cell_edges(partition(height, width, phase_y=y))
    if len(stock) != len(x_edges) or len(stock) != len(y_edges):
        raise ValueError("The planned geometry changed the count of admissible cell edges")
    short_x, short_y = min(x, 4 - x), min(y, 4 - y)
    return {"horizontal_phase_cells": x, "vertical_phase_cells": y,
            "horizontal_shortest_phase_cells": short_x, "vertical_shortest_phase_cells": short_y,
            "same_shortest_phase_dose": short_x == short_y,
            "horizontal_new_edge_share": len(x_edges - stock) / len(stock),
            "vertical_new_edge_share": len(y_edges - stock) / len(stock),
            "native_local_edges": len(stock)}


def input_item(old, role):
    fields = ("id", "parent", "dataset", "source_image_id", "source_row", "source_parquet", "source_wh",
              "image_path", "image_sha256", "pixel_sha256", "qwen_rgb_pixel_sha256", "question", "prompt")
    return {key: old[key] for key in fields} | {"role": role, "geometry": geometry(old)}


def arm_orders(ids, shift=0):
    return {uid: [ARMS[arm] for arm in ARM_ORDER[(index + shift) % len(ARM_ORDER)]]
            for index, uid in enumerate(ids)}


def literal_targets(labels, ids):
    exact = {uid: labels["targets"][uid]["gold_text"] for uid in ids}
    if any(not isinstance(value, str) or not value.strip() for value in exact.values()):
        raise ValueError("Expected original literal TextOCR annotations for the locked mechanism IDs")
    return {"targets": exact}


def build(run):
    data = run / "data"
    if data.exists():
        raise FileExistsError(f"Preserving the existing mechanism roster: {data}")
    frozen = BOXED / "freeze.json"
    manifest, manifest_hash = read_bound(BOXED / "manifest.json", frozen)
    original = {item["id"]: item for item in manifest["items"] if item["role"] == "fresh"}
    if len(original) != len({item["parent"] for item in original.values()}) or len(original) != 256:
        raise ValueError("The historical 256 exposed text-field parent inventory changed")
    old_audit_path = OLD_DEVELOPMENT / "historical_development_v2.json"
    old_audit = read(old_audit_path)["projected_groups_with_orthogonal_foil_containment"]["x"]
    eligible = {group: [] for group in STRATA}
    for uid, item in original.items():
        group = target_stratum(item)
        if group is not None:
            eligible[group].append(uid)
    if (set(eligible["join"]) != set(old_audit["join"]["ids"])
            or set(eligible["split"]) != set(old_audit["split"]["ids"])
            or not set(eligible["neutral"]) <= set(old_audit["unchanged"]["ids"])):
        raise ValueError("Independent geometry-only roster disagrees with earlier rectangle audit")
    picked = {group: sorted(ids, key=lambda uid: rank(group, original[uid]["parent"]))[:STRATA[group]]
              for group, ids in eligible.items()}
    if any(len(picked[group]) != size for group, size in STRATA.items()):
        raise ValueError("The frozen join/split/fully-contained neutral counts did not qualify")
    groups = {uid: group for group, ids in picked.items() for uid in ids}
    qa = sorted(groups, key=lambda uid: rank("qa", original[uid]["parent"]))
    timing = sorted(qa, key=lambda uid: rank("timing", original[uid]["parent"]))[:TIMING_COUNT]
    unused_active = [uid for uid, item in original.items()
                     if uid not in groups and candidate(input_item(item, "gate"))[1] is not None]
    ordered_gates = sorted(unused_active, key=lambda uid: rank("gate", original[uid]["parent"]))
    gate_by_grid = {}
    for uid in ordered_gates:
        gate_by_grid.setdefault(tuple(original[uid]["C_grid"]), uid)
    gates = list(gate_by_grid.values())[:4]
    if len(gates) != 4 or len(timing) != TIMING_COUNT:
        raise ValueError("Missing distinct real-image gate grids or planned timing IDs")
    roster = qa + gates
    for uid in roster:
        if sha(original[uid]["image_path"]) != original[uid]["image_sha256"]:
            raise ValueError(f"Exposed source image changed: {uid}")
    registry, exposure = natural_exclusions()
    if any(item["source_image_id"] not in registry.parents for item in original.values()):
        raise ValueError("Previously exposed source images were missed in the future natural exclusion inventory")
    labels_path = BOXED / "targets_private.json"
    labels, labels_hash = read_bound(labels_path, frozen)
    private = {}
    for uid in qa:
        item, target = original[uid], labels["targets"][uid]
        if len(target["answers"]) != 10 or target["known_roi"] != item["known_roi"]:
            raise ValueError(f"Unexpected frozen ten-vote or target evidence identity: {uid}")
        private[uid] = {"answers": target["answers"], "target_box_xyxy_normalized": item["known_roi"],
                        "geometry_stratum": groups[uid], "dose": dose_readout(item)}

    items = [input_item(original[uid], "mechanism" if uid in groups else "gate") for uid in roster]
    save(data / "manifest.json", {"items": items, "counts": {"mechanism": len(qa), "gate": len(gates)},
                                  "gates": gates, "timing": timing})
    save(data / "mechanism_targets_private.json", {"targets": private})
    save(data / "mechanism_literal_private.json", literal_targets(labels, qa))
    save(data / "schedule.json", {"qa_ids": qa, "qa_arms": arm_orders(qa), "gate_ids": gates,
                                  "gate_arms": list(ARMS), "timing_ids": timing,
                                  "timing_arms_by_repeat": [arm_orders(timing, repeat) for repeat in range(TIMING_REPEATS)],
                                  "planned_request_counts": {"gate": len(gates)*len(ARMS), "qa": len(qa)*len(ARMS),
                                                             "timing": len(timing)*len(ARMS)*TIMING_REPEATS}})
    audit = {"scope": "mechanism only on historically exposed source images",
             "inclusion_salt": SALT, "source_freeze_sha256": sha(frozen),
             "source_manifest_sha256": manifest_hash, "source_boxes_and_votes_sha256": labels_hash,
             "historical_geometry_audit_sha256": sha(old_audit_path), "old_pool_parents": len(original),
             "qualified_geometry_count": {group: len(ids) for group, ids in eligible.items()},
             "mechanism_count": dict(Counter(groups.values())), "inclusion_order_by_stratum": picked,
             "by_stratum_dose": {group: {"same_shortest_phase_dose": sum(private[uid]["dose"]["same_shortest_phase_dose"]
                                                                 for uid in ids), "n": len(ids)} for group, ids in picked.items()},
             "votes_read_after_roster_locked": True, "old_qa_scores_used_for_membership": False,
             "future_natural_exclusions": exposure, "future_natural_roster_materialized": False}
    save(data / "exposure_and_selection.json", audit)
    return audit


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    audit = build(parser.parse_args().run_dir.resolve())
    print(json.dumps({key: audit[key] for key in ("old_pool_parents", "qualified_geometry_count",
                                                 "mechanism_count", "by_stratum_dose")}, indent=2))
