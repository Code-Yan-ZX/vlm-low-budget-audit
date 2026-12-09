"""Freeze an independent native GLM replication of the InfoVQA original-question pilot."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from shutil import copy2
import subprocess
from unittest.mock import patch

from PIL import Image

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_natural_readout.launch import local_sources
from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout import tatdqa_selective_digit_glm_run as native
from scripts.rres_roi_readout.stroke_filter_prepare import pin, rgb_sha


ROOT = native.ROOT
OPTICS = ROOT / "cpu_infovqa_author_percentage_glm_optics86_20261203"
OPTICS_PIN = "dd36d0c92c7b766975fdebd622d4aec865c100a52341d097ccf3826f0f6734a7"
RUN = ROOT / "infovqa_author_percentage_glm_independent_low_20261203"
QWEN_PROTOCOL = ROOT / "cpu_infovqa_author_percentage_joint_score_20261203" / "protocol.json"
QWEN_RUNS = {
    "first_four": ROOT / "infovqa_unasked_percentage_author_dose_qwen3_20261203",
    "followup_nine": ROOT / "infovqa_unasked_percentage_followup24_author_dose_qwen3_20261203",
}
MODULE = f"scripts.rres_roi_readout.{Path(__file__).stem}"
STUDY = "infovqa_native_glm_original_question_low_target"
ARMS, ORDERS = native.ARMS, tuple(native.ORDERS)
SCORE_PYTHON = Path("/home/dell/miniconda3/envs/qwen3vl_clean/bin/python")
PARENTS = 12
CENSUS = {"probe": PARENTS * len(ORDERS) * len(ARMS), "gate": 4}
CAP = 2048


def command(run, action):
    python = SCORE_PYTHON if action == "report" else native.glm.PYTHON
    return [str(python), "-B", "-u", "-m", MODULE, "--run-dir", str(run), f"--{action}"]


def source_rows():
    if verify_freeze(OPTICS) != OPTICS_PIN:
        raise ValueError("The independent native optics freeze changed")
    verify_freeze(QWEN_PROTOCOL.parent)
    parents = read(QWEN_PROTOCOL)["registered_parents"]
    digests = {cohort: verify_freeze(run) for cohort, run in QWEN_RUNS.items()}
    proof = read(OPTICS / "report.json")
    if proof["registered_input_freezes"] != digests or proof["model_outcome_reads"] or proof["gpu_requests"]:
        raise ValueError("Source enrollment must come from the pre-outcome CPU optics")
    eligible = {row["parent"]: row for row in proof["parents"] if row["passes_both_optical_gates"]}
    both_models = {parent for parent, row in eligible.items()
                   if row["target"]["low_exact"] and row["rival"]["low_exact"]
                   and parents[parent]["low_local_ocr_stratum"] == "both_locally_exact_at_low"}
    rows = []
    for cohort, run in QWEN_RUNS.items():
        for item in read(run / "manifest.json")["items"]:
            parent = item["parent"]
            if item["dose_eighths"] != 0 or parent not in eligible:
                continue
            row = eligible[parent]
            if (
                row["cohort"] != cohort
                or parents[parent]["original_question_id"] != item["original_question_id"]
                or any(item[label] != row[role]["value"]
                       for label, role in (("expected", "target"), ("competitor", "rival")))
            ):
                raise ValueError("The native optics and original question refer to different fields")
            receipt, = [r for r in row["cpu_native_packet_proofs"]
                        if r["dose_eighths"] == 0 and r["image_order"] == item["image_order"]]
            rows.append((item, receipt["arms"], cohort, parent in both_models, row["rival"]["guard_xyxy"]))
    census = Counter((item["parent"], item["image_order"]) for item, *_ in rows)
    if len(eligible) != PARENTS or len(both_models) != 4 or census != {key: 1 for key in product(eligible, ORDERS)}:
        raise ValueError("The independent native optics census changed")
    return rows


def view_spec(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
        w, h = image.size
        return {"path": str(path), "sha256": sha(path), "rgb_sha256": rgb_sha(image),
                "wh": [w, h], "grid": [1, h // native.PATCH, w // native.PATCH]}


def prepare(runtime):
    items, cases = [], {}
    torch = runtime[2]
    for original, reference, cohort, both_exact, guard in source_rows():
        parent = original["parent"]
        uid = original["id"] + "/glm"
        folder = OPTICS / original["id"].split("/", 1)[0]
        context, target = (view_spec(folder / name) for name in ("context.png", "target_0.png"))
        arms = {}
        for arm in ARMS:
            rival = view_spec(folder / f"rival_{arm}.png")
            local = [target, rival] if original["image_order"] == ORDERS[0] else [rival, target]
            arms[arm] = [context, *local]
        item = {**original, "id": uid, "qwen_author_id": original["id"], "cohort": cohort,
                "arms": arms, "actual_visual_k": 86, "height_band": "unstratified",
                "both_models_low_digit_ocr_exact": both_exact}
        batches = {arm: native.pack(item, arm, runtime) for arm in ARMS}
        witnessed = {arm: proof for arm, (_, proof) in batches.items()}
        if witnessed != reference:
            raise ValueError(f"The frozen native optics did not replay at {uid}")
        rival_slot = 2 if original["image_order"] == ORDERS[0] else 1
        w, h = arms[ARMS[0]][rival_slot]["wh"]
        patch_size = native.PATCH
        start = 4 * 70 + 32 * (rival_slot - 1)
        allowed = {start + i for i, (_, _, box) in enumerate(
            native.digit.block_rows(h // patch_size, w // patch_size, patch_size, 2))
                   if native.digit.intersects(box, guard)}
        protected = sorted(set(range(4 * 86)) - allowed)
        pixels = [batch.pixel_values.bfloat16() for batch, _ in batches.values()]
        if not allowed or any(not torch.equal(pixels[0][protected], other[protected]) for other in pixels[1:]):
            raise ValueError(f"The native rival edit changed protected rows at {uid}")
        seed = int.from_bytes(sha256(f"{STUDY}/{parent}".encode()).digest()[:4], "big")
        items.append(item)
        cases[uid] = {"seed": seed, "arms": witnessed, "rival_guard_bf16_rows": sorted(allowed)}
    return items, cases


def panel(run):
    digest = verify_freeze(run)
    m, p, s = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    manifest, proof, stage = map(read, (m, p, s))
    items = manifest["items"]
    parents = {row["parent"] for row in items}
    census = Counter((row["parent"], row["image_order"]) for row in items)
    if (
        manifest["study_kind"] != STUDY or manifest["optics_sha256"] != OPTICS_PIN
        or manifest["training"] or manifest["model_outcomes_read_for_selection"]
        or len(parents) != PARENTS or census != {key: 1 for key in product(parents, ORDERS)}
        or sum(row["both_models_low_digit_ocr_exact"] for row in items) != 4 * len(ORDERS)
        or any(row["dose_eighths"] != 0 or row["actual_visual_k"] != 86 for row in items)
        or stage["counts"] != CENSUS or stage["decode"] != native.stock.DECODE or stage["max_new_tokens"] != CAP
        or tuple(stage["arms"]) != ARMS or stage["gates"] != native.fixtures(items)
        or sha(m) != proof["manifest_sha256"] or sha(m) != stage["manifest_sha256"]
        or sha(p) != stage["processor_sha256"] or {row["id"] for row in items} != proof["cases"].keys()
        or proof["gpu_requests"] or proof["model_weights_loaded"]
    ):
        raise ValueError("The frozen native GLM original-question panel changed")
    return digest, stage, items, proof


def freeze(run):
    runtime = native.stock.make_processor(native.stock.MODEL)
    runtime[2].set_num_threads(2)
    runtime_identity = native.glm.author_config(runtime)
    items, cases = prepare(runtime)
    if runtime[2].cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized CUDA")
    run.mkdir(exist_ok=False)
    m, p, s = (run / name for name in ("manifest.json", "processor.json", "stage.json"))
    save(m, {"study_kind": STUDY, "optics_sha256": OPTICS_PIN, "training": False,
             "model_outcomes_read_for_selection": 0,
             "scope": "All 12 native GLM optics-qualified independent parents, each in two crop orders."
                      " Four form the both-models low-dose OCR-exact stratum.",
             "primary": "Literal percentage. Two controls correct and real rival arm gives the registered rival.",
             "secondary": "Accept an escaped percent symbol or a bare percentage, reported separately.",
             "items": items})
    save(p, {"runtime": runtime_identity, "cases": cases, "manifest_sha256": sha(m),
             "gpu_requests": 0, "model_weights_loaded": False})
    save(s, {"counts": CENSUS, "decode": native.stock.DECODE, "max_new_tokens": CAP,
             "seconds": 60 * sum(CENSUS.values()), "arms": ARMS, "gates": native.fixtures(items),
             "manifest_sha256": sha(m), "processor_sha256": sha(p)})
    snapshot = run / "snapshot/Qwen_vl"
    source_root = Path(__file__).resolve().parents[2]
    files = {m, p, s, OPTICS / "freeze.json", OPTICS / "report.json", QWEN_PROTOCOL,
             QWEN_PROTOCOL.parent / "freeze.json"}
    files.update(run / name for run in QWEN_RUNS.values() for name in ("freeze.json", "manifest.json"))
    for source in local_sources([Path(__file__).resolve()]):
        target = snapshot / source.relative_to(source_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        files.add(Path(copy2(source, target)))
    for item in items:
        files.update(Path(view["path"]) for views in item["arms"].values() for view in views)
    model_files, shards = native.glm.receipt.verify_checkpoint_receipt(native.glm.receipt.ARCHIVE)
    files.update(Path(entry["path"]) for entry in model_files)
    save(run / "freeze.json", {"files": [pin(path) for path in sorted(files)] + shards})
    subprocess.run(command(run, "cpu-entrance"), cwd=snapshot,
                   env=dict(environment(snapshot), CUDA_VISIBLE_DEVICES=""), check=True)
    print(verify_freeze(run), flush=True)


def report(run):
    from scripts.rres_roi_readout import infovqa_unasked_percentage_author_dose_qwen3_run as original

    digest, stage, items, proof = panel(run)
    status = read(run / "status.json")
    ledger = run / "requests.jsonl"
    records = [json.loads(line) for line in ledger.read_text().splitlines()]
    if (status["stage"] != "complete" or status["freeze_sha256"] != digest or status["counts"] != CENSUS
            or [(r["kind"], r["id"], r["arm"], r["repeat"]) for r in records] != list(native.schedule(stage, items))):
        raise ValueError("The final GLM ledger does not match the frozen schedule")
    outputs = defaultdict(dict)
    for record in records:
        case = proof["cases"][record["id"]]
        arm = case["arms"][record["arm"]]
        if (not all(record["runtime_integrity"].values()) or record["seed"] != case["seed"]
                or record["rgb_sha256"] != arm["rgb_sha256"] or record["grids"] != arm["grid_thw"]
                or any(record["actual_layout"][key] != arm[key]
                       for key in (*native.stock.LAYOUT_FIELDS, "roi_bf16_sha256"))):
            raise ValueError("The runtime GLM inputs differ from the frozen visual and prefill receipts")
        if record["kind"] == "probe":
            outputs[record["id"]][record["arm"]] = record
    clean = [{key: value for key, value in item.items() if key != "arms"} for item in items]
    escaped = {uid: {arm: {**row, "answer": row["answer"].replace(r"\%", "%")}
                     for arm, row in arms.items()} for uid, arms in outputs.items()}
    primary, rows = original.score(clean, outputs, optional_symbol=False)
    native_format, format_rows = original.score(clean, escaped, optional_symbol=False)
    bare, bare_rows = original.score(clean, escaped, optional_symbol=True)
    both = [item for item in clean if item["both_models_low_digit_ocr_exact"]]
    both_primary, _ = original.score(both, outputs, optional_symbol=False)
    save(run / "analysis/report.json", {"ledger_sha256": sha(ledger), "literal_percent": primary["0"],
         "both_models_low_digit_ocr_exact": both_primary["0"],
         "escaped_percent_sensitivity": native_format["0"], "bare_percent_sensitivity": bare["0"],
         "rows": [{**row, "escaped_classification": form["classification"], "bare_classification": numeric["classification"]}
                  for row, form, numeric in zip(rows, format_rows, bare_rows, strict=True)]})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    flags = parser.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.report:
        report(run)
    elif args.cpu_entrance or args.worker:
        with patch.multiple(native, panel=panel, CAP=CAP, STUDY=STUDY):
            (native.entrance if args.cpu_entrance else native.execute)(run)
    else:
        digest, stage, *_ = panel(run)
        execute_bound(run, digest, command(run, "worker"), command(run, "report"),
                      "GLM independent InfoVQA original questions", post_load_seconds=stage["seconds"])


if __name__ == "__main__":
    main()
