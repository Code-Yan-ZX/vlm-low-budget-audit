"""Freeze physically single-page TAT-DQA DEV sessions without model inference."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from statistics import median
import sys
from zipfile import ZipFile

import fitz
from PIL import Image

from scripts.rres_auto_roi import locator
from scripts.rres_keep_where import runner
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rres_budget_replay/cpu_tatdqa_six_question_sessions_20261203"
ROI = ROOT / "outputs/rres_roi_readout"
DEV = ROI / "cpu_tatdqa_selective_digit_source_20261203"
TRAIN = ROI / "cpu_tatdqa_numeric_confirmation_intake_20261203/source/tatdqa_dataset_train.json"
TRAIN_SHA = "3025b4ca9c3c87f5ecd2c504371e1ee92929ef1f31d8a3ac38bc3a5376582fab"
PUBLISHER = "https://huggingface.co/datasets/next-tat/TAT-DQA/tree/bc46208b22f0bfe47152c98fd0938d238ce868c2"
SOURCE_PINS = {"tatdqa_dataset_dev.json": "07395642f317754ed22bd8330525af7c1e15b7189efdf046cd0a257fc3178fcb",
               "tatdqa_docs_dev.zip": "0e463045f3f89dcfd0e7238480fc931bd5f301883d9a022d4bd54d3f9c3ee080"}
DEV_HISTORY = ("tatdqa_selective_digit_context_qwen3_20261203_v2", "tatdqa_slidevqa_page_crop_binding_cue_qwen3_20261203")
TRAIN_HISTORY = ("cpu_tatdqa_numeric_confirmation_intake_20261203", "cpu_tatdqa_appended_label_band12_intake_20261203",
                 "cpu_tatdqa_appended_label_band12_affine_intake_20261203", "cpu_tatdqa_connected_native_reserve_intake_20261203_v2",
                 "cpu_tatdqa_numeric_reserve_optics_20261203", "cpu_tatdqa_appended_label_band_intake_20261203")
SALT = "rres-tatdqa-six-question-session-20261203-v1"
NATIVE, HIGH = "rres20", "uniform118"
DPI = 96
SUFFIX = "\nAnswer the question using a single word or phrase."
PDF_SCOPE = "Original publisher PDF subset, rendered exactly once at 96dpi RGB per materialized asset."


def rank(role, key):
    return sha256(f"{SALT}/{role}/{key}".encode()).hexdigest(), key


def history(dev, train):
    train_reports = {item["doc"]["uid"]: item["doc"]["source"] for item in train}
    dev_reports = {item["doc"]["uid"]: item["doc"]["source"] for item in dev}
    train_seen, dev_seen, pins = set(), set(), set()
    for name in DEV_HISTORY:
        folder = ROI / name
        verify_freeze(folder)
        if read(folder / "status.json")["stage"] != "complete":
            raise ValueError(f"Historical manifest is not terminal: {folder}")
        for item in read(folder / "manifest.json")["items"]:
            parent = item["parent"]
            if parent.startswith("TATDQA_DEV:"):
                dev_seen.add(parent.removeprefix("TATDQA_DEV:").split("/")[0])
        pins.update(folder / name for name in ("freeze.json", "manifest.json", "status.json"))
    for name in TRAIN_HISTORY:
        folder = ROI / name
        verify_freeze(folder)
        recorded = {Path(entry["path"]).resolve() for entry in read(folder / "freeze.json")["files"]}
        for pdf in (folder / "source").glob("*.pdf"):
            if pdf.resolve() not in recorded or pdf.stem not in train_reports:
                raise ValueError(f"Local publisher TRAIN source is outside its frozen input: {pdf}")
            train_seen.add(pdf.stem)
            pins.add(pdf)
        pins.add(folder / "freeze.json")
    if len(dev_seen) != 6 or len(train_seen) != 19:
        raise ValueError(f"Prior source census changed: dev={len(dev_seen)}, train={len(train_seen)}")
    seen_reports = {dev_reports[uid] for uid in dev_seen} | {train_reports[uid] for uid in train_seen}
    return seen_reports, sorted(dev_seen), sorted(train_seen), pins


def rgb_digest(image):
    return sha256(f"{image.width}x{image.height} RGB\0".encode() + image.tobytes()).hexdigest()


def render(pdf):
    with fitz.open(stream=pdf, filetype="pdf") as doc:
        if len(doc) != 1:
            return len(doc), None
        pix = doc[0].get_pixmap(dpi=DPI, colorspace=fitz.csRGB, alpha=False)
        return 1, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def identify(dev, archive):
    members = {Path(name).stem: name for name in archive.namelist() if name.endswith(".pdf")}
    if set(members) != {record["doc"]["uid"] for record in dev} or len(members) != 274:
        raise ValueError("The complete author archive no longer matches the DEV annotation IDs")
    rows, counts, pixel_groups, pdf_groups = [], Counter(), defaultdict(list), defaultdict(list)
    for record in dev:
        reference = record["doc"]
        uid = reference["uid"]
        member = members[uid]
        raw = archive.read(member)
        physical_count, image = render(raw)
        counts[physical_count] += 1
        if image is None:
            continue
        pixel, pdf = rgb_digest(image), sha256(raw).hexdigest()
        pixel_groups[pixel].append(uid)
        pdf_groups[pdf].append(uid)
        row = {"id": uid, "source_report": reference["source"], "zip_member": member, "pdf_sha256": pdf,
               "source_rgb_dimensions_sha256": pixel, "source_wh": [image.width, image.height],
               "metadata_page_field": reference["page"], "physical_pages": 1}
        rows.append(row)
    if counts != {1: 241, 2: 33} or len(pixel_groups) != 239 or sorted(map(sorted, pixel_groups.values())) != sorted(map(sorted, pdf_groups.values())):
        raise ValueError("Physical PDF membership or canonical RGB groups changed")
    groups = {uid: sorted(ids) for ids in pixel_groups.values() for uid in ids}
    return [row | {"exact_image_aliases": groups[row["id"]]} for row in rows if row["id"] == groups[row["id"]][0]], counts


def intake(rows, questions, seen, train_sources, resize):
    eligible = []
    for row in rows:
        if row["source_report"] in seen:
            continue
        qs = questions[row["id"]]
        if len(qs) != 6 or len({q["uid"] for q in qs}) != 6:
            raise ValueError(f"Expected six independently identified author records at {row['id']}")
        records = []
        for q in qs:
            text = q["question"]
            action = HIGH if locator.question_hints(text)["text_readout"] else NATIVE
            records.append({"id": f"TATDQA_DEV:{q['uid']}", "question": text, "prompt": text + SUFFIX,
                            "stock_action": action, "author_answer_type": q["answer_type"]})
        k = sum(q["stock_action"] == HIGH for q in records)
        geo = runner.geometry(row["source_wh"], resize)
        distinct = geo[NATIVE]["grid"] != geo[HIGH]["grid"]
        stratum = "mixed" if 0 < k < 6 and distinct else "mixed_grid_alias" if 0 < k < 6 else "all_native" if k == 0 else "all_high"
        eligible.append(row | {"questions": records, "triggered": k, "geometry": geo, "distinct_grids": distinct,
                                "distinct_question_strings": len({q["question"] for q in records}),
                                "stratum": stratum, "source_report_appears_in_public_train": row["source_report"] in train_sources})
    if len(eligible) != 201 or Counter(row["triggered"] for row in eligible) != {0: 81, 1: 55, 2: 28, 3: 14, 4: 11, 5: 4, 6: 8}:
        raise ValueError("Project-history-excluded author workload has changed")
    return eligible


def select(rows):
    used_reports = set()
    reserve = []
    pilot = []
    role_counts = (("confirmation", "all_high", 2), ("pilot", "all_high", 4),
                   ("pilot", "all_native", 4), ("pilot", "mixed", 16),
                   ("confirmation", "all_native", 4), ("confirmation", "mixed", 32))
    for role, stratum, quota in role_counts:
        eligible = sorted((r for r in rows if r["stratum"] == stratum and r["distinct_question_strings"] == 6),
                          key=lambda r: rank(f"{role}/{stratum}", r["id"]))
        picked = []
        for row in eligible:
            if row["source_report"] not in used_reports:
                used_reports.add(row["source_report"])
                picked.append(row | {"role": role, "rank_sha256": rank(f"{role}/{stratum}", row["id"])[0]})
                if len(picked) == quota:
                    break
        if len(picked) != quota:
            raise ValueError(f"Insufficient distinct reports for {role}/{stratum}: {len(picked)} of {quota}")
        (pilot if role == "pilot" else reserve).extend(picked)
    return pilot, reserve


def chronology(questions, uid, mode):
    ranked = sorted(questions, key=lambda q: rank(f"arrival/{uid}", q["id"]))
    if mode == "hash":
        return ranked
    first = HIGH if mode == "high_first" else NATIVE
    for index, question in enumerate(ranked):
        if question["stock_action"] == first:
            return [question, *ranked[:index], *ranked[index + 1:]]
    raise ValueError(f"Cannot realize the preregistered chronology: {uid}/{mode}")


def cases(row):
    modes = ("native_first", "high_first") if row["stratum"] == "mixed" else ("hash",)
    return {mode: chronology(row["questions"], row["id"], mode) for mode in modes}


def write_panel(out, archive, pilot, reserved, questions):
    cases_out, targets = {}, {}
    reserve = []
    for row in pilot:
        uid = row["id"]
        raw = archive.read(row["zip_member"])
        count, image = render(raw)
        path = out / "images" / f"{uid}.png"
        path.parent.mkdir(exist_ok=True)
        image.save(path)
        with Image.open(path) as restored:
            if (count, sha256(raw).hexdigest(), rgb_digest(restored.convert("RGB"))) != (1, row["pdf_sha256"], row["source_rgb_dimensions_sha256"]):
                raise ValueError(f"The materialized assets do not match the source identities: {uid}")
        for name, qs in cases(row).items():
            events = []
            case_id = f"{uid}/{name}"
            for offset, question in enumerate(qs):
                path2 = out / "events" / case_id / f"{offset + 1}.json"
                save(path2, {key: value for key, value in question.items() if key != "author_answer_type"})
                events.append({"path": str(path2.relative_to(out)), "sha256": sha(path2)})
            cases_out[case_id] = {key: value for key, value in row.items() if key != "questions"} | {
                "id": case_id, "parent": uid, "chronology": name, "image_path": str(path), "image_sha256": sha(path), "events": events}
        for q in questions[uid]:
            targets[f"TATDQA_DEV:{q['uid']}"] = {key: q[key] for key in ("answer", "scale", "answer_type")}
    for row in reserved:
        reserve.append(row | {"chronologies": {name: [q["id"] for q in qs] for name, qs in cases(row).items()}})
    save(out / "manifest.json", {"items": cases_out, "pilot_parents": sorted(row["id"] for row in pilot), "pilot_policy": "Use only delivered event; do not inspect future events."})
    save(out / "targets_private.json", targets)
    save(out / "confirmation_reserve.json", {"true_input_pixels_saved": False, "qa_results_read": False, "items": reserve})
    return cases_out


def geometry_census(rows):
    differences = [r["geometry"][HIGH]["tokens"] - r["geometry"][NATIVE]["tokens"] for r in rows]
    return {"strata": dict(Counter(r["stratum"] for r in rows)), "sessions": len(rows), "source_reports": len({r["source_report"] for r in rows}),
            "trigger_histogram": dict(sorted(Counter(r["triggered"] for r in rows).items())), "fixed_native_high_grid_pairs": len({tuple(r["geometry"][NATIVE]["grid"] + r["geometry"][HIGH]["grid"]) for r in rows}),
            "actual_native_tokens": dict(sorted(Counter(r["geometry"][NATIVE]["tokens"] for r in rows).items())),
            "actual_high_tokens": dict(sorted(Counter(r["geometry"][HIGH]["tokens"] for r in rows).items())),
            "actual_delta_tokens_min_median_max": [min(differences), median(differences), max(differences)],
            "same_grid_aliases": sum(not r["distinct_grids"] for r in rows),
            "repeated_question_strings": sum(r["distinct_question_strings"] != 6 for r in rows),
            "public_train_report_overlap": sum(r["source_report_appears_in_public_train"] for r in rows)}


def cpu_preflight(out, cases_out):
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    cls = read(MODEL / "config.json")["image_token_id"]
    roster = {row["parent"]: row for row in cases_out.values()}
    proofs = {}
    for uid, row in roster.items():
        question = read(out / row["events"][0]["path"])
        arms = {}
        for name, geo in row["geometry"].items():
            messages = [[{"role": "user", "content": [
                {"type": "image", "image": "file://" + row["image_path"], "min_pixels": geo["pixels"], "max_pixels": geo["pixels"]},
                {"type": "text", "text": question["prompt"]},
            ]}]]
            images, videos = process_vision_info(messages)
            if not images or len(images) != 1 or videos:
                raise ValueError(f"Expected only one stock document image: {uid}")
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            packet = processor(text=text, images=images, videos=videos, padding=True, return_tensors="pt")
            grid, slots = packet.image_grid_thw.tolist(), int(packet.input_ids.eq(cls).sum())
            pixels = packet.pixel_values
            if grid != [geo["grid"]] or slots != geo["tokens"] or pixels.shape[0] != 4 * slots:
                raise ValueError(f"Stock CPU processor violated physical input geometry: {uid}/{name}")
            arms[name] = {"grid": grid[0], "tokens": slots, "rgb_sha256": rgb_digest(images[0]),
                          "packed_sha256": runner.tensor_sha(pixels, torch), "text_sha256": sha256(question["prompt"].encode()).hexdigest()}
        proofs[uid] = arms
    if torch.cuda.is_initialized():
        raise RuntimeError("A CPU prerender unexpectedly initialized CUDA")
    save(out / "cpu_preflight.json", {"cpu_packets": 2 * len(proofs), "models_loaded": False,
         "cuda_initialized": False, "stock_processor": type(processor).__name__, "torch": torch.__version__, "inputs": proofs})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out.resolve()
    if out.exists():
        raise FileExistsError(out)
    receipt = read(DEV / "release_receipt.json")
    if receipt != {"url": PUBLISHER, "files": SOURCE_PINS} or any(sha(DEV / name) != digest for name, digest in SOURCE_PINS.items()) or sha(TRAIN) != TRAIN_SHA:
        raise ValueError("A publisher release or its exact local bytes have changed")
    utility_root = UPSTREAM / ".runtime/python"
    sys.path.insert(0, str(utility_root))
    from qwen_vl_utils import smart_resize
    from qwen_vl_utils import vision_process
    if not Path(vision_process.__file__).resolve().is_relative_to(utility_root):
        raise ValueError("Expected the existing stock shared-grid resize implementation")
    dev, train = read(DEV / "tatdqa_dataset_dev.json"), read(TRAIN)
    metadata = {r["doc"]["uid"]: r["questions"] for r in dev}
    seen, seen_dev, seen_train, inputs = history(dev, train)
    with ZipFile(DEV / "tatdqa_docs_dev.zip") as archive:
        onepage, counts = identify(dev, archive)
        rows = intake(onepage, metadata, seen, {r["doc"]["source"] for r in train}, smart_resize)
        pilot, reserve = select(rows)
        out.mkdir(parents=True)
        cases_out = write_panel(out, archive, pilot, reserve, metadata)
    cpu_preflight(out, cases_out)
    write_report(out, receipt, seen, seen_dev, seen_train, rows, counts, pilot, reserve, cases_out, inputs, vision_process)


def write_report(out, receipt, seen, seen_dev, seen_train, rows, counts, pilot, reserve, cases_out, inputs, vision_process):
    save(out / "feasibility.json", {"scope": PDF_SCOPE, "training": False, "gpu_requests": 0, "model_outcomes_read": False,
         "selection_without_answers": True, "publisher": receipt, "full_pdf_page_count_distribution": dict(counts),
         "exact_one_page_rgb_groups_all": 239, "physical_render_dpi": DPI, "pymupdf": fitz.VersionBind,
         "project_history_scope": "Report-name exclusion from the two known DEV GPU manifests and six frozen local publisher TRAIN intake directories. No claim about checkpoint pretraining or unrecorded exposure.",
         "exposed_dev_documents": seen_dev, "exposed_train_documents": seen_train, "exposed_original_reports": sorted(seen),
         "eligible": geometry_census(rows), "pilot": geometry_census(pilot), "confirmation_reserve": geometry_census(reserve),
         "pilot_chronology_sessions": len(cases_out), "synthetic_arrival_note": "Online event order is simulated by a fixed seeded order with separate first-action guards; no real timestamps.",
         "ranking_salt": SALT, "pilot_confirmation_source_report_disjoint": True,
         "eligible_items": [{key: value for key, value in row.items() if key != "questions"} | {"author_question_ids": [q["id"] for q in row["questions"]],
                             "author_answer_types": dict(Counter(q["author_answer_type"] for q in row["questions"]))} for row in rows]})
    snapshot = out / "snapshot"
    snapshot.mkdir()
    paths = {Path(copy2(source, snapshot / Path(source).name)) for source in (__file__, locator.__file__, runner.__file__, vision_process.__file__)}
    paths.add(Path(copy2(ROOT.parent / "docs/RESEARCH_CURRENT.md", snapshot / "RESEARCH_CURRENT.md")))
    paths.update(p for p in out.rglob("*") if p.is_file())
    paths.update({TRAIN, DEV / "release_receipt.json", *(DEV / p for p in SOURCE_PINS), *inputs})
    paths.update(path.resolve() for path in MODEL.iterdir() if path.suffix == ".json" and path.is_file())
    save(out / "freeze.json", {"files": [{"path": str(path), "sha256": sha(path), "size": path.stat().st_size} for path in sorted(paths)]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    main()
