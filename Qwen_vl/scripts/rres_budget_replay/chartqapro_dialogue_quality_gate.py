"""Prepare an eight-chart CPU-only online dialogue quality gate."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from pathlib import Path
from shutil import copy2
import sys
from urllib.request import urlopen

from PIL import Image
import pyarrow.parquet as pq

from scripts.rres_auto_roi import locator
from scripts.rres_budget_replay import chartqapro_ordered_session_screen as screen
from scripts.rres_keep_where import runner
from scripts.rres_repair.common import MODEL, UPSTREAM, read, save, sha, verify_freeze


OUT = screen.OUT.parent / "cpu_chartqapro_dialogue_quality_gate_20261203"
SCREEN_PIN = "ef9b86efc70d878fc94bb0ed923bd134eafd70433e66fc85dcb74dc91161a74d"
OPTICS = screen.source.OUT.parent / "cpu_chartqapro_oneway_original_optics_20261203"
KIT = Path(__file__).resolve().parents[2] / "VLMEvalKit/vlmeval/dataset/utils/chartqapro.py"
KIT_PIN = "4a95e0d12bfbe6cdbaf4b52df6bb38db6a83978e86f59253def593e3b48cbaf5"
PUBLISHER_COMMIT = "f0c861b695adce63ffc76e247a49919d2dcaed8b"
PUBLISHER = f"https://raw.githubusercontent.com/vis-nlp/ChartQAPro/{PUBLISHER_COMMIT}"
PUBLISHER_METRIC_PIN = "fe21d33f076a394765935b6231c2b918c321d4d197d618374ab2ab6b2cc96a71"
ANLS_URL = ("https://files.pythonhosted.org/packages/16/6f/bd3b85c757a57c38955ae0c705357aac1ec282f5281cff7679d00620440c/"
            "anls-0.0.2-py3-none-any.whl")
ANLS_PIN = "f6273fc31188784cd3f6ac083412f70be095ab531847580a88245ee836abe811"
NATIVE, HIGH = screen.NATIVE, screen.HIGH
BYTE_BUDGET = 4 * 1024**2
SEED = "rres-chartqapro-online-quality-development-20261203-v1"


def load_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prompt_for(formatter, past, question):
    """Past contains only the current arm's completed (author question, model answer) pairs."""
    questions, answers = map(list, zip(*past)) if past else ([], [])
    return formatter(questions + [question], answers + [None], "Conversational", "Direct")


def publisher_row(answer, year, response):
    return {"Answer": [answer], "Year": [year], "Question Type": "Conversational", "prediction": response}


def score_turn(evaluate, answer, year, response, capped=False):
    if capped or not response or not response.strip():
        return 0.0
    return evaluate([publisher_row(answer, year, response)])["Conversational"]


def rank(row):
    return sha256(f"{SEED}/{row['encoded_sha256']}/{row['publisher_row']}".encode()).hexdigest()


def choose(census, excluded, misaligned, bytes_per_token):
    groups = {"high_first_actionable": [], "native_first_guard": []}
    for row in census:
        actions, geo = row["requested_in_author_order"], row["geometry"]
        if (row["encoded_sha256"] in excluded or row["publisher_row"] in misaligned
                or row["prefix_paragraph_present"] or len(actions) != 4
                or set(actions) != {NATIVE, HIGH} or geo[NATIVE]["grid"] == geo[HIGH]["grid"]
                or sum(g["tokens"] for g in geo.values()) * bytes_per_token > BYTE_BUDGET):
            continue
        group = "high_first_actionable" if row["substitutions"] else "native_first_guard"
        if (actions[0] == HIGH) != (group == "high_first_actionable"):
            raise ValueError("Distinct mixed grids imply an actionable first-high miss")
        groups[group].append(row)

    roster, used = [], set()
    for action in sorted(groups["high_first_actionable"], key=rank):
        if action["encoded_sha256"] in used:
            continue
        used.add(action["encoded_sha256"])
        guard = min((r for r in groups["native_first_guard"] if r["encoded_sha256"] not in used), key=lambda r: (
            abs(r["requested_in_author_order"].count(NATIVE) - action["requested_in_author_order"].count(NATIVE)),
            sum(abs(r["geometry"][k]["tokens"] - action["geometry"][k]["tokens"]) for k in (NATIVE, HIGH)), rank(r)))
        used.add(guard["encoded_sha256"])
        roster.append((action, guard))
        if len(roster) == 4:
            break
    if len(roster) != 4 or len(used) != 8:
        raise ValueError("Eight distinct encoded charts are required")
    return roster, {g: {"dialogues": len(rows), "encoded_charts": len({r["encoded_sha256"] for r in rows})}
                    for g, rows in groups.items()}


def source_rows(parquet, chosen):
    offset, retained = 0, {}
    columns = [*screen.source.METADATA, "image"]
    for group in range(parquet.num_row_groups):
        size = parquet.metadata.row_group(group).num_rows
        selected = [i for i in chosen if offset <= i < offset + size]
        if selected:
            frame = parquet.read_row_group(group, columns=columns)
            for i in selected:
                retained[i] = frame.slice(i - offset, 1).to_pylist()[0]
        offset += size
    return retained


def acquire(destination, url, digest=None):
    with urlopen(url, timeout=20) as response:
        data = response.read()
    if digest is not None and sha256(data).hexdigest() != digest:
        raise ValueError(f"Download digest mismatch at {url}")
    destination.write_bytes(data)
    return destination


def evaluator_smoke(publisher_module, kit, refs):
    publisher = publisher_module.evaluate_predictions_chartqapro
    fixtures = [
        ("numeric_tolerance", "100", "NO", "104", 1),
        ("outside_tolerance", "100", "NO", "106", 0),
        ("year_exact", "2020", "YES", "2021", 0),
        ("text_anls", "Coca Cola", "NO", "CocaCola", 8 / 9),
        ("ordered_list_partial", "['Tea', 'Coffee']", "NO", "['Tea']", .5),
        ("unquoted_publisher_list", "[Tea, Coffee]", "NO", "['Tea', 'Coffee']", 1),
        ("zero", "0", "NO", "0.001", 0),
        ("unanswerable", "unanswerable", "NO", "unanswerable", 1),
    ]
    checks = []
    for name, answer, year, pred, expected in fixtures:
        observed = score_turn(publisher, answer, year, pred)
        if abs(observed - expected) > 1e-12 or observed != score_turn(kit, answer, year, pred):
            raise ValueError(f"Publisher versus one-turn port mismatch at {name}: {observed}")
        checks.append({"name": name, "score": observed})
    if score_turn(publisher, "100", "NO", "104", capped=True) or score_turn(publisher, "100", "NO", "  "):
        raise ValueError("Capped and empty responses belong in denominators as zeros")
    canonical_list_checks = 0
    for turns in refs.values():
        for ref in turns:
            answer, year = ref["answer"], ref["year"]
            stripped = answer.strip(".").strip("\n")
            canonical = publisher_module.parse_to_list(str(publisher_module.fix_list_format(stripped)))
            prediction = repr(canonical) if canonical else answer
            canonical_list_checks += bool(canonical and publisher_module.parse_to_list(stripped) is None)
            if score_turn(publisher, answer, year, prediction) != 1 or score_turn(kit, answer, year, prediction) != 1:
                raise ValueError("An enrolled formatted reference does not self-score")
        last = turns[-1]
        full = {"Answer": [r["answer"] for r in turns], "Year": [r["year"] for r in turns],
                "Question Type": "Conversational", "prediction": last["answer"] + "x"}
        if publisher([full])["Conversational"] != score_turn(publisher, last["answer"], last["year"], full["prediction"]):
            raise ValueError("The final question must match the publisher multi-turn row input")
    return {"fixtures": checks, "answer_self_score_checks": sum(map(len, refs.values())),
            "publisher_unquoted_list_needing_direct_format_in_selftest": canonical_list_checks,
            "final_turn_projection_checks": len(refs), "checks_on_model_outputs": 0}


def prepare(out):
    if out.exists():
        raise FileExistsError(out)
    if verify_freeze(screen.OUT) != SCREEN_PIN or sha(KIT) != KIT_PIN:
        raise ValueError("The screen or recommended direct prompt changed")
    contract, config = read(screen.source.CONTRACT), read(MODEL / "config.json")
    if sha(screen.source.SOURCE) != contract["sha256"]:
        raise ValueError("The ChartQAPro release changed")
    bytes_per_token = config["vision_config"]["out_hidden_size"] * 2
    old_supply = read(screen.source.OUT / "report.json")["roster"]
    old_optics = read(OPTICS / "protocol_and_roster.json")["items"]
    excluded = {row["encoded_raster_sha256"] for row in old_supply} | {row["id"] for row in old_optics}
    census = read(screen.OUT / "report.json")["rows"]
    parquet = pq.ParquetFile(screen.source.SOURCE)
    metadata = parquet.read(columns=["Year"]).to_pylist()
    misaligned = {r["publisher_row"] for r in census
                  if len(metadata[r["publisher_row"]]["Year"]) != len(r["requested_in_author_order"])}
    roster, pools = choose(census, excluded, misaligned, bytes_per_token)
    selected = [r["publisher_row"] for pair in roster for r in pair]
    source = source_rows(parquet, selected)

    runtime, evidence = out / "runtime", out / "reference"
    runtime.mkdir(parents=True)
    evidence.mkdir()
    metric = acquire(evidence / "publisher_evaluate_predictions.py", PUBLISHER + "/evaluate_predictions.py", PUBLISHER_METRIC_PIN)
    license_path = acquire(evidence / "publisher_LICENSE", PUBLISHER + "/LICENSE")
    anls = acquire(evidence / "anls-0.0.2-py3-none-any.whl", ANLS_URL, ANLS_PIN)
    prompt_code = Path(copy2(KIT, runtime / "vlmevalkit_chartqapro.py"))
    sys.path.insert(0, str(anls))
    publisher = load_module(metric, "chartqapro_publisher")
    kit = load_module(prompt_code, "chartqapro_recommended_kit")
    sys.path.insert(0, str(UPSTREAM / ".runtime/python"))
    import torch
    from qwen_vl_utils import process_vision_info, smart_resize, vision_process
    from transformers import AutoProcessor

    torch.set_num_threads(2)
    processor = AutoProcessor.from_pretrained(str(MODEL), local_files_only=True)
    parents, audit, references, runtime_paths = {}, [], {}, []
    rgb_hashes = set()
    for pair_index, pair in enumerate(roster, 1):
        for group, row in zip(("high_first_actionable", "native_first_guard"), pair, strict=True):
            index, encoded = row["publisher_row"], row["encoded_sha256"]
            original = source[index]
            raw = original["image"]
            if sha256(raw).hexdigest() != encoded or original["Question Type"] != "Conversational" or (original["Paragraph"] or "").strip():
                raise ValueError(f"Original author chart identity changed at {index}")
            questions, answers, years = (original[name] for name in ("Question", "Answer", "Year"))
            if not len(questions) == len(answers) == len(years) == 4 or any(y.upper() not in ("YES", "NO") for y in years):
                raise ValueError(f"Invalid publisher turn or year labels at {index}")
            with Image.open(BytesIO(raw)) as opened:
                rgb = vision_process.to_rgb(opened)
                fmt, dimensions = opened.format, opened.size
                original_rgb = sha256(f"{rgb.width}x{rgb.height} RGB\0".encode() + rgb.tobytes()).hexdigest()
            if original_rgb in rgb_hashes:
                raise ValueError("Two distinct encodings decode to an already selected RGB chart")
            rgb_hashes.add(original_rgb)
            suffix = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[fmt]
            chart = runtime / f"chart_{index}.{suffix}"
            chart.write_bytes(raw)
            with Image.open(chart) as opened:
                local_rgb = vision_process.to_rgb(opened)
                local_hash = sha256(f"{local_rgb.width}x{local_rgb.height} RGB\0".encode() + local_rgb.tobytes()).hexdigest()
            geo = runner.geometry(dimensions, smart_resize)
            requested = [HIGH if locator.question_hints(q)["text_readout"] else NATIVE for q in questions]
            if sha(chart) != encoded or local_hash != original_rgb or geo != row["geometry"] or requested != row["requested_in_author_order"]:
                raise ValueError(f"Raster, physical renderer or current question routing drift at {index}")
            proofs = {}
            prompt = prompt_for(kit.prompt_context, [], questions[0])
            for arm, shape in geo.items():
                messages = [[{"role": "user", "content": [
                    {"type": "image", "image": chart.as_uri(), "min_pixels": shape["pixels"], "max_pixels": shape["pixels"]},
                    {"type": "text", "text": prompt},
                ]}]]
                images, videos = process_vision_info(messages)
                rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                packet = processor(text=rendered, images=images, videos=videos, return_tensors="pt")
                if len(images) != 1 or videos or packet.image_grid_thw.tolist() != [shape["grid"]] or int(packet.input_ids.eq(config["image_token_id"]).sum()) != shape["tokens"]:
                    raise ValueError(f"Actual postprocessor image grid or visual token count differs at {index}/{arm}")
                proofs[arm] = {"grid": shape["grid"], "tokens": shape["tokens"], "rgb_sha256": runner.rgb_sha(images[0]),
                               "packed_sha256": runner.tensor_sha(packet.pixel_values, torch), "cached_visual_bytes": shape["tokens"] * bytes_per_token}
            if sum(proof["cached_visual_bytes"] for proof in proofs.values()) > BYTE_BUDGET:
                raise ValueError("Actual grid pair violates the shared byte budget")
            turns = []
            for turn, question in enumerate(questions, 1):
                event_id = f"chartqapro:{index}:{turn:02}"
                event = runtime / f"chart_{index}_turn_{turn:02}.json"
                save(event, {"id": event_id, "author_turn": turn, "question": question})
                turns.append({"id": event_id, "path": event.name, "sha256": sha(event)})
                runtime_paths.append(event)
            uid = f"chartqapro:{index}"
            references[uid] = [{"id": turn["id"], "answer": a, "year": y} for turn, a, y in zip(turns, answers, years, strict=True)]
            parents[uid] = {"parent": encoded, "group": group, "matched_pair": pair_index, "chart": chart.name, "encoded_sha256": encoded,
                            "rgb_sha256": original_rgb, "source_wh": list(dimensions), "geometry": geo, "events": turns}
            runtime_paths.append(chart)
            audit.append({"id": uid, "publisher_row": index, "rank_sha256": rank(row), "group": group, "matched_pair": pair_index,
                          "requests_in_author_order": requested, "processor_receipts": proofs, **screen.replay(requested, geo)})

    if torch.cuda.is_initialized():
        raise ValueError("Chart visual processor replay must stay on CPU")
    test_prompt = prompt_for(kit.prompt_context, [("previous author question", "PAST_MODEL_SENTINEL")], "current author question")
    if "['previous author question', 'PAST_MODEL_SENTINEL']" not in test_prompt or not test_prompt.rstrip().endswith("current author question"):
        raise ValueError("The authorized direct prompt must interpolate operational history and keep the current question verbatim")
    checks = evaluator_smoke(publisher, kit.evaluate_predictions_chartqapro, references)
    target_file, manifest_file = evidence / "targets_private.json", runtime / "manifest.json"
    save(target_file, references)
    save(manifest_file, {"dataset": "ChartQAPro TEST", "dialogues": 8, "turns_per_dialogue": 4, "parents": parents,
                         "read_policy": "Load the current event at arrival after the previous answer. Build history in memory only from that arm's prior requests and returned answers."})
    save(runtime / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in (manifest_file, prompt_code, *runtime_paths)]})
    protocol = out / "protocol.json"
    save(protocol, {"scope": "Eight-chart model-quality development gate with author-original four-turn order and no extra paragraph.",
         "prior_exposure": "All conversational row questions and image dimensions were screened for geometry. These 8 exact encoded charts were excluded from the previously selected numeric pairs and one-way optics rosters. One-way scope is exact identity only. Public data and possible near duplicate or pretraining exposure remain. No performance-based selection or outcome reads.",
         "source": {"dataset_revision": contract["revision"], "screen_freeze_sha256": SCREEN_PIN,
                    "paper": "https://aclanthology.org/2025.findings-acl.978/", "publisher_commit": PUBLISHER_COMMIT,
                    "annotation": "The authors report human seed creation, VLM-assisted expansion and annotator review. The original publisher task order is preserved."},
         "selection": {"seed": SEED, "exclusions_known_encoded_charts": len(excluded), "eligible": pools,
                       "census_rows_with_misaligned_year_flags": sorted(misaligned),
                       "rule": "Exactly four unchanged author turns with one publisher Year flag each, mixed distinct resolutions, no provided paragraph, 4 MiB combined visual cache, and no known exact prior shortlisted charts. Select ascending seeded SHA in actionable group. Match a chart with the same turn count, closest native-request count and total absolute stock-token distance, then seeded SHA in the native-first group. Chart identities used at most once."},
         "arms": ["per_question_same_grid_cache", "reuse_existing_high"],
         "prompt": "Use the recommended VLMEvalKit Direct conversational formatter. Each arm independently supplies prior original questions paired with its own raw completed answers. Release the current question only after prior answer receipt. No extra paragraph, gold answer, evaluator result, or future question in a device prompt.",
         "past_response": "Carry delivered raw text, including any partial text on cap or empty text on empty generation. Record cap, empty and terminal failures. Terminal engine failures invalidate execution before scoring. Keep their original turn IDs.",
         "metric": "For each turn use the publisher evaluator unchanged on a single-turn Conversational row with that original answer and Year flag. This retains the publisher relaxed numeric, text ANLS, exact year and ordered-list semantics. Cap and empty return zero in all denominators. Both per-chart equal means and the last-turn-only slice are reported, led by the online per-chart mean. Report actual substitutions separately and compare guard text/score identity. Released benchmark compares the last turn with ground-truth history. The chronological generated-history experiment changes that protocol. No gold-history model diagnostic is registered.",
         "decision": "Use the exact-grid baseline chart-weighted score of at least 0.50 overall and 0.30 on changed-to-high turns as developmental floor checks before expanding. Report counts and paired estimates with all cases retained. Scores on eight development charts cannot establish noninferiority or benchmark accuracy.",
         "seal": {"runtime_freeze_sha256": sha(runtime / "freeze.json"), "processor_packets": 16,
                  "original_encoded_charts": 8, "original_rgb_charts": len(rgb_hashes), "model_outputs_read": 0,
                  "training": False, "gpu_requests": 0},
         "count": dict(Counter(row["group"] for row in audit)), "geometry_audit": audit, "evaluator_cpu_smoke": checks})
    snapshot = Path(copy2(__file__, out / Path(__file__).name))
    frozen = (protocol, runtime / "freeze.json", target_file, metric, license_path, anls, snapshot,
              screen.OUT / "freeze.json", screen.source.OUT / "report.json", OPTICS / "protocol_and_roster.json",
              Path(vision_process.__file__), MODEL / "config.json")
    save(out / "freeze.json", {"files": [{"path": str(p), "sha256": sha(p)} for p in frozen]})
    print(verify_freeze(out), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    prepare(parser.parse_args().out.resolve())
