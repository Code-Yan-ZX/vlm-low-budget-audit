"""Prepare ordered two-number GLM readout on the exact three strict connected QA pages."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copy2, copytree
import subprocess
import time
import traceback

from scripts.rres_merger_crossover.launch import execute_bound
from scripts.rres_merger_readout.launch import environment
from scripts.rres_repair.common import append, read, save, sha, status, verify_freeze
from scripts.rres_roi_readout import tatdqa_connected_fields_glm_run as qa
from scripts.rres_roi_readout.operational_report import load_rows
from scripts.rres_roi_readout.stroke_filter_prepare import pin


native, glm, stock = qa.native, qa.glm, qa.stock
OUT = native.ROOT / "tatdqa_native_connected_fields_transcribe_glm_20261203"
SOURCE_SHA = "fbd4fb8bd0912e299a1ca634fdd7ea0df08e96213a5e4041e864886fb4b7c50c"
MODULE = "scripts.rres_roi_readout.tatdqa_connected_fields_glm_ordinal"
STUDY = "glm_connected_native_ordinal_readout_three_strict_98k"
ARMS = qa.ARMS
COUNTS = {"qa": 18, "gate": 4}
SECONDS = 60 * sum(COUNTS.values())
PROMPT = ("The first image is the whole page. Read the main printed numeral from the second image and then the main "
          "printed numeral from the third image. Return only those two numerals in that order, with a vertical bar between them.")
VISUAL = ("grid_thw", "visual_k", "packed_vision_rows", "image_slots", "rgb_sha256",
          "context_bf16_sha256", "roi_bf16_sha256")


def inputs():
    digest, _, items, source = qa.panel(qa.OUT)
    if digest != SOURCE_SHA:
        raise ValueError("Original three-strict GLM QA source changed")
    roster, proofs = defaultdict(list), source["cases"]
    for item in items:
        if item["optical_stratum"] == qa.CLASSES[0]:
            roster[item["parent"], item["image_order"]].append(item)
    if len(roster) != 6 or len({key[0] for key in roster}) != 3 or {len(group) for group in roster.values()} != {2}:
        raise ValueError("Must include both original crop orders for all three originally strict GLM pages")
    proc = glm.initialize(source)
    torch = proc[2]
    torch.set_num_threads(2)
    ordinal, cases = [], {}
    for (parent, order), pair in roster.items():
        first, second = pair
        ids = first["armed_field_order"]
        original = {item["original_id"]: item for item in pair}
        if (first["arms"] != second["arms"] or ids != second["armed_field_order"] or set(ids) != set(original)
                or first["printed_number"] != second["other_printed"] or second["printed_number"] != first["other_printed"]):
            raise ValueError("The authentic question pair did not share the exact original images and competing values")
        row = {key: first[key] for key in ("parent", "image_order", "arms", "height_band", "optical_stratum")}
        row.update(id=f"{parent}/{order}/glm-connected-ordinal", prompt=PROMPT, original_qa_ids=[item["id"] for item in pair],
                   ordered_printed_values=[original[key]["printed_number"] for key in ids])
        arms, chunks = {}, {}
        for arm in ARMS:
            matrix, receipt = native.pack(row, arm, proc)
            hashes = [glm.tensor_digest(chunk, torch) for chunk in matrix.split((280, 56, 56))]
            for item in pair:
                ref = proofs[item["id"]]
                if (any(receipt[key] != ref["arms"][arm][key] for key in VISUAL) or hashes != ref["chunk_bf16_sha256"][arm]
                        or ref["seed"] != proofs[first["id"]]["seed"] or not ref["outside_label_cpu_bf16_exact"]):
                    raise ValueError("The field-free ordinal prompt changed a source visual buffer, K or input route")
            arms[arm], chunks[arm] = receipt, hashes
        if any(arms[arm][key] != arms[qa.LOW][key] for arm in ARMS for key in native.FIXED):
            raise ValueError("Label arms must keep GLM native ordinal prompt positions exactly fixed")
        cases[row["id"]] = {"arms": arms, "chunk_bf16_sha256": chunks, "seed": proofs[first["id"]]["seed"]}
        ordinal.append(row)
    if torch.cuda.is_initialized():
        raise ValueError("Ordinal preparation unexpectedly initialized CUDA")
    return ordinal, cases, source["runtime"]


def fixtures(items):
    return [[items[0]["id"], qa.LOW], [items[-1]["id"], qa.REAL]]


def schedule(items):
    for uid, arm in fixtures(items):
        yield from (("gate", uid, arm, repeat) for repeat in range(2))
    yield from (("qa", item["id"], arm, None) for item in items for arm in ARMS)


def panel(run):
    digest = verify_freeze(run)
    mp, pp, sp = (run / key for key in ("manifest.json", "processor.json", "stage.json"))
    manifest, cpu, stage = map(read, (mp, pp, sp))
    items = manifest["items"]
    if (manifest["study_kind"] != STUDY or stage["study_kind"] != STUDY or manifest["training"]
            or manifest["outcomes_used_for_admission"] or manifest["exact_qa_freeze_sha256"] != SOURCE_SHA
            or tuple(stage["arms"]) != ARMS or stage["counts"] != COUNTS or stage["gate_fixtures"] != fixtures(items)
            or stage["manifest_sha256"] != sha(mp) or stage["processor_sha256"] != sha(pp)
            or stage["decode"] != stock.DECODE or stage["cap"] != qa.CAP or cpu["cpu_packs"] != COUNTS["qa"]
            or len(items) != 6 or cpu["gpu_requests"] or cpu["model_weights_loaded"]
            or {row["id"] for row in items} != set(cpu["cases"]) or any(row["prompt"] != PROMPT for row in items)):
        raise ValueError("Frozen strict GLM ordinal scope or stock processor receipt changed")
    return digest, stage, items, cpu


def entrance(run):
    _, _, items, cpu = panel(run)
    rtl = glm.initialize(cpu)
    rtl[2].set_num_threads(2)
    for row in items:
        for arm in ARMS:
            if native.pack_batch(row, arm, rtl)[1] != cpu["cases"][row["id"]]["arms"][arm]:
                raise ValueError("Snapshot stock GLM processor diverged on the exact ordinal prompt")
    if rtl[2].cuda.is_initialized():
        raise ValueError("CPU ingress initialized CUDA")
    print("Replayed 18 exact GLM visual packets on CPU", flush=True)


def command(run, arg):
    return [str(glm.PYTHON), "-B", "-u", "-m", MODULE, "--run-dir", str(run), arg]


def freeze(run):
    items, cases, runtime = inputs()
    run.mkdir(exist_ok=False)
    mp, pp, sp = (run / key for key in ("manifest.json", "processor.json", "stage.json"))
    save(mp, {"study_kind": STUDY, "training": False, "exact_qa_freeze_sha256": SOURCE_SHA, "outcomes_used_for_admission": False,
              "actual_visual_k": 98, "items": items, "scope": "Three predeclared strict exposed pages, both actual local slot orders."})
    save(pp, {"cases": cases, "runtime": runtime, "gpu_requests": 0, "model_weights_loaded": False, "cpu_packs": COUNTS["qa"]})
    save(sp, {"study_kind": STUDY, "arms": ARMS, "counts": COUNTS, "gate_fixtures": fixtures(items), "decode": stock.DECODE,
              "cap": qa.CAP, "manifest_sha256": sha(mp), "processor_sha256": sha(pp), "deadline_seconds": SECONDS})
    snap, entry = run / "snapshot", Path(__file__).resolve()
    copytree(qa.OUT / "snapshot", snap)
    copy2(entry, snap / "Qwen_vl" / entry.relative_to(entry.parents[2]))
    pins = {row["path"]: row for row in read(qa.OUT / "freeze.json")["files"] if not Path(row["path"]).is_relative_to(qa.OUT / "snapshot")}
    paths = (mp, pp, sp, qa.OUT / "freeze.json", *(path for path in snap.rglob("*") if path.is_file()))
    pins.update({str(path): pin(path) for path in paths})
    save(run / "freeze.json", {"files": [pins[key] for key in sorted(pins)]})
    digest, *_ = panel(run)
    subprocess.run(command(run, "--cpu-entrance"), cwd=snap / "Qwen_vl",
                   env=dict(environment(snap / "Qwen_vl"), CUDA_VISIBLE_DEVICES=""), check=True)
    print("Frozen GLM strict ordinal", COUNTS, digest, flush=True)


def execute(run):
    from transformers import Glm4vForConditionalGeneration

    digest, stage, items, cpu = panel(run)
    if (run / "requests.jsonl").exists() or (run / "status.json").exists():
        raise FileExistsError("Preserving an earlier execution attempt")
    rtl = glm.initialize(cpu)
    proc, _, torch, _ = rtl
    lookup = {item["id"]: item for item in items}
    base = {"study_kind": STUDY, "training": False, "freeze_sha256": digest, "expected_counts": COUNTS}
    counts, gates = Counter(), {}
    status(run, "loading", **base, counts={})
    try:
        model, info = Glm4vForConditionalGeneration.from_pretrained(
            stock.MODEL, torch_dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            trust_remote_code=False, local_files_only=True, output_loading_info=True)
        model.eval().requires_grad_(False)
        if (any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))
                or any(getattr(model.generation_config, key) != value for key, value in stage["decode"].items())):
            raise ValueError("Stock checkpoint or decode policy changed")
        torch.cuda.synchronize(model.device)
        save(run / "runtime.json", {**cpu["runtime"], "native_decode": stage["decode"], "max_new_tokens": stage["cap"], "training": False})
        deadline = time.perf_counter() + SECONDS
        for kind, uid, arm, repeat in schedule(items):
            item, receipt = lookup[uid], cpu["cases"][uid]
            batch, pack = native.pack_batch(item, arm, rtl)
            if pack != receipt["arms"][arm]:
                raise ValueError("Live GLM processor moved native packed inputs")
            row = stock.generate(model, proc, torch, item, arm, batch, pack, receipt["seed"], deadline, max_new_tokens=qa.CAP)
            append(run / "requests.jsonl", {**row, "kind": kind, "repeat": repeat})
            if row["status"] != "complete" or not all(row["runtime_integrity"].values()):
                raise ValueError("Incomplete generation route or exhausted registered wall clock")
            if kind == "gate":
                first = gates.setdefault((uid, arm), row)
                if any(first[key] != row[key] for key in glm.REPLAY_KEYS):
                    raise ValueError("Frozen ordinal replay changed")
            counts[kind] += 1
            status(run, "running", **base, counts=dict(counts))
        if dict(counts) != COUNTS:
            raise ValueError("The exact frozen roster was incomplete")
        status(run, "complete", **base, counts=dict(counts))
    except BaseException as error:
        status(run, "failed", **base, counts=dict(counts), error=repr(error), traceback=traceback.format_exc())
        raise


def classify(item, row):
    if row["truncated"] or row["answer_absent"] or not row["answer"].strip():
        return "incomplete"
    text = row["answer"].strip()
    parts = text.split("|") if "|" in text else text.splitlines()
    actual = [glm.canonical(part.strip()) for part in parts]
    expected = list(map(glm.canonical, item["ordered_printed_values"]))
    if len(actual) != 2:
        return "unparsed"
    if actual == expected:
        return "both_exact_in_order"
    if actual == expected[::-1]:
        return "both_exact_reversed"
    if actual[0] == actual[1] and actual[0] in expected:
        return "one_exact_value_repeated"
    return "different_pair"


def report(run):
    digest, stage, items, cpu = panel(run)
    seal, runtime = (read(run / key) for key in ("status.json", "runtime.json"))
    ledger = run / "requests.jsonl"
    raw = load_rows(ledger)
    if (seal["stage"] != "complete" or seal["counts"] != COUNTS or seal["freeze_sha256"] != digest
            or list(raw) != list(schedule(items)) or runtime["native_decode"] != stage["decode"]
            or any(runtime[key] != value for key, value in cpu["runtime"].items()) or runtime["max_new_tokens"] != qa.CAP):
        raise ValueError("Ordinal GLM schedule did not complete")
    for (_, uid, arm, _), result in raw.items():
        receipt = cpu["cases"][uid]
        pack = receipt["arms"][arm]
        if (result["rgb_sha256"] != pack["rgb_sha256"] or not all(result["runtime_integrity"].values())
                or result["seed"] != receipt["seed"] or result["grids"] != pack["grid_thw"] or result["visual_k"] != pack["visual_k"]
                or any(result["actual_layout"][key] != pack[key] for key in (*stock.LAYOUT_FIELDS, "roi_bf16_sha256"))):
            raise ValueError("Actual ordinal input route differs from the frozen GLM QA visual buffer")
    for uid, arm in fixtures(items):
        variants = [raw[kind, uid, arm, repeat] for kind, repeat in (("gate", 0), ("gate", 1), ("qa", None))]
        if any(row[key] != variants[0][key] for row in variants[1:] for key in glm.REPLAY_KEYS):
            raise ValueError("Ordinal gate repeats differ from main inference")
    results = []
    for item in items:
        family = {arm: raw["qa", item["id"], arm, None] for arm in ARMS}
        results.append({"id": item["id"], "parent": item["parent"], "image_order": item["image_order"],
                        "ordered_printed_values": item["ordered_printed_values"],
                        "classes": {arm: classify(item, row) for arm, row in family.items()},
                        "responses": {arm: {key: row[key] for key in ("answer", "raw_generation_text", "truncated", "answer_absent")}
                                      for arm, row in family.items()}})
    target = run / "analysis/report.json"
    if target.exists():
        raise FileExistsError(target)
    save(target, {"study_kind": STUDY, "ledger_sha256": sha(ledger), "independent_pages": 3, "rows": results,
                  "by_arm": {arm: dict(Counter(row["classes"][arm] for row in results)) for arm in ARMS}})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, default=OUT)
    flags = cli.add_mutually_exclusive_group(required=True)
    for flag in ("freeze-only", "cpu-entrance", "start-frozen", "worker", "report"):
        flags.add_argument(f"--{flag}", action="store_true")
    args = cli.parse_args()
    run = args.run_dir.resolve()
    if args.freeze_only:
        freeze(run)
    elif args.cpu_entrance:
        entrance(run)
    elif args.worker:
        execute(run)
    elif args.report:
        report(run)
    else:
        digest, *_ = panel(run)
        execute_bound(run, digest, command(run, "--worker"), command(run, "--report"),
                      "GLM-4.1V strict connected ordinal", post_load_seconds=SECONDS)
