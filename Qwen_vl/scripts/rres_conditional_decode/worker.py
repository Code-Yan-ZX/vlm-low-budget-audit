"""Execute the frozen one-encode, next-token grounding diagnostic."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time
import traceback

from scripts.hawk_full.engine import Engine
from scripts.hawk_full.resources import GPU, wait_clear
from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, append, read, save, sha, status, verify_freeze
from scripts.rres_repair.telemetry import Monitor

from .diagnostic import Config, Diagnostic, HISTORICAL_COUNT, ROUTE, RUN, STOCK, parent_rank, question_hints


LOCK = ROOT / "Qwen_vl/outputs/rres_evidence_full/execution.lock"


def order_key(salt, item):
    return sha256(f"rres-conditional-decode/{salt}/{item['parent']}".encode()).digest(), item["parent"]


def plans(manifest):
    panel = manifest["items"]
    gates = sorted(panel, key=lambda item: order_key("gate", item))[:4]
    main = sorted(panel, key=lambda item: order_key("probe", item))
    return {"gate": [item["id"] for item in gates], "probe": [item["id"] for item in main]}


class Panel:
    def __init__(self, run):
        self.stage = read(run / "stage.json")
        self.config = Config(**self.stage["diagnostic"])
        self.manifest = read(run / "data/manifest.json")
        entries = self.manifest["items"]
        self.items = {item["id"]: item for item in entries}
        self.schedule = plans(self.manifest)
        refs = read(run / "data/references_exposed.json")
        self.references = refs["items"]
        if (len(entries) != HISTORICAL_COUNT or len(self.items) != HISTORICAL_COUNT
                or len({item["parent"] for item in entries}) != HISTORICAL_COUNT
                or self.items.keys() != self.references.keys()
                or self.manifest["panel_role"] != "exposed_development_only"
                or entries != sorted(entries, key=parent_rank)
                or refs["roster_sha256"] != sha(run / "data/manifest.json")
                or self.schedule != self.stage["schedule"]
                or self.stage["expected_counts"] != {name: len(ids) for name, ids in self.schedule.items()}
                or not isinstance(self.stage["seconds"], int) or not 0 < self.stage["seconds"] <= 5400
                or not isinstance(self.stage["wait_seconds"], int) or not 0 < self.stage["wait_seconds"] <= 14400):
            raise ValueError("Frozen readout sample, route references or bounded diagnostic schedule changed")

    def preflight(self):
        from PIL import Image

        encoded = set()
        for uid, item in self.items.items():
            if (not question_hints(item["question"])["text_readout"] or item["variant"] != "base"
                    or item["native_kind"] != "stock" or item["role"] != "test_natural"
                    or item["image_path"] != item["source_image_path"] or item["image_sha256"] in encoded
                    or item["image_sha256"] != item["source_image_sha256"]
                    or sha(item["image_path"]) != item["image_sha256"]
                    or self.references[uid].keys() != {STOCK, ROUTE}):
                raise ValueError(f"Unregistered, changed, or repeated original historical source: {uid}")
            with Image.open(item["image_path"]) as image:
                if list(image.size) != item["source_wh"] or image.mode != "RGB":
                    raise ValueError(f"Historical source did not preserve its original stock RGB frame: {uid}")
            for arm, action in ((STOCK, STOCK), (ROUTE, "uniform118")):
                row = self.references[uid][arm]
                geometry = item["geometry"][action]
                if (row["action"] != action or row["image_grid_thw"] != [geometry["grid"]]
                        or row["actual_keep_tokens"] != geometry["tokens"] or not row["output_token_ids"]):
                    raise ValueError(f"Missing registered native or strong route answer witness: {uid}/{arm}")
            encoded.add(item["image_sha256"])
        return {"history": len(encoded), "counts": self.stage["expected_counts"],
                "stock_replay_gate_roster": self.schedule["gate"], "scope": "exposed_only"}


def wait_predecessor(run, preceding, deadline):
    if preceding is None:
        return
    status(run, "waiting_predecessor", predecessor=preceding)
    while time.time() < deadline:
        source = Path(preceding)
        if source.exists():
            phase = read(source)["stage"]
            if phase == "inference_complete":
                return
            if phase == "failed":
                raise RuntimeError(f"The preceding registered experiment reported failure: {source}")
        time.sleep(5)
    raise TimeoutError(f"Predecessor did not complete within the registered waiting budget: {preceding}")


def take_lock(handle, deadline):
    while time.time() < deadline:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(2)
    raise TimeoutError("The shared A40 workload did not release the lock in the registered wait")


def qualified_rows(run, panel, frozen):
    path = run / "requests.jsonl"
    if not path.exists():
        return {}
    rows = {}
    sequence = [(kind, uid) for kind, ids in panel.schedule.items() for uid in ids]
    with path.open() as stream:
        for index, line in enumerate(stream):
            row = json.loads(line)
            key = (row["kind"], row["id"])
            if (index >= len(sequence) or sequence[index] != key or row["freeze_sha256"] != frozen
                    or row["vision_calls_total"] != 1 or row["resource"]["resource_competed"]):
                raise ValueError(f"Resumption does not match durable qualified request prefix: {key}")
            rows[key] = row
    return rows


def gate_receipt(rows):
    receipt = {}
    for (kind, uid), row in rows.items():
        if kind != "gate":
            continue
        branch = row["one_token"]
        receipt[uid] = {"exact_historical_natural_answer_and_rgb": True, "visual_calls": row["vision_calls_total"],
                        "position": branch["position"] if branch else None,
                        "exact_native_prefix_replayed": bool(branch and branch["qualified_stock_decoder_replay"]),
                        "identity_top2_bf16_equal": bool(branch and branch["native_top2_bf16_sha256"] == branch["stock_replay_top2_bf16_sha256"]),
                        "alpha_zero_matches_actual_native_next_token": bool(
                            branch and branch["same_context_zero_alpha_next_token_id"] == branch["history_next_token_id"]),
                        "null_changed_actual_visual_embeddings": bool(branch and branch["mean_embedding_changes_visual_rows"])}
    available = [item for item in receipt.values() if item["position"] is not None]
    passed = len(receipt) == 4 and len(available) >= 2 and all(
        item["exact_native_prefix_replayed"] and item["alpha_zero_matches_actual_native_next_token"]
        and item["null_changed_actual_visual_embeddings"] and item["visual_calls"] == 1 for item in available
    )
    return {"passed": passed, "exact_historical_answers": len(receipt), "eligible_gate_prefixes": len(available),
            "items": receipt}


def probe_one(run, panel, diagnostic, monitor, gpu, frozen, deadline, kind, uid):
    for attempt in range(1, 4):
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            raise TimeoutError("Offline token probe exceeded the registered post-load budget")
        before = monitor.sample()
        if GPU.external(before, os.getpid()):
            wait_clear(gpu, owner=os.getpid(), deadline=time.time() + remaining, allow_ollama_unload=False)
            before = monitor.sample()
        try:
            result = diagnostic.probe(panel.items[uid], deadline=deadline,
                                      historical_reference=panel.references[uid][ROUTE], identity_probe=kind == "gate")
            after = monitor.sample()
            evidence = monitor.competition(before["unix"], after["unix"])
        except Exception as error:
            append(run / "attempts.jsonl", {"kind":kind,"id":uid,"attempt":attempt,"status":"exception",
                                            "freeze_sha256":frozen,"error":repr(error),"traceback":traceback.format_exc()})
            raise
        recorded = result | {"kind": kind, "freeze_sha256": frozen, "attempt": attempt, "resource": evidence,
                             "measured_issue_unix": before["unix"], "measured_return_unix": after["unix"]}
        if evidence["resource_competed"]:
            append(run / "attempts.jsonl", {"kind":kind,"id":uid,"attempt":attempt,"status":"external_competition",
                                            "freeze_sha256":frozen,"request":recorded})
            continue
        append(run / "requests.jsonl", recorded)
        return recorded
    raise RuntimeError(f"No uncontended diagnostic replay passed: {uid}/{kind}")


def run_worker(run):
    if (run / "status.json").exists() and read(run / "status.json")["stage"] == "inference_complete":
        return
    monitor = None
    rows = {}
    try:
        frozen = verify_freeze(run)
        panel = Panel(run)
        save(run / "cpu_preflight.json", panel.preflight())
        rows = qualified_rows(run, panel, frozen)
        wait_deadline = time.time() + panel.stage["wait_seconds"]
        wait_predecessor(run, panel.stage["predecessor_status"], wait_deadline)
        status(run, "waiting_shared_a40_lock")
        with LOCK.open("a") as gate:
            take_lock(gate, wait_deadline)
            gpu = GPU()
            status(run, "waiting_gpu")
            wait_clear(gpu, owner=-1, deadline=wait_deadline, allow_ollama_unload=False)
            monitor = Monitor(gpu, run / "resource.jsonl", os.getpid())
            monitor.thread.start()
            try:
                status(run, "model_loading")
                engine = Engine(MODEL, upstream_path=UPSTREAM)
                save(run / "runtime.json", engine.metadata)
                begun, wall = time.perf_counter(), time.time()
                contract_path = run / "runtime_contract.json"
                if contract_path.exists():
                    contract = read(contract_path)
                    if contract["freeze_sha256"] != frozen:
                        raise ValueError("Interrupted previous execution was attached to a different token probe")
                else:
                    contract = {"deadline_unix": wall+panel.stage["seconds"], "freeze_sha256": frozen}
                    save(contract_path, contract)
                if not math.isfinite(contract["deadline_unix"]):
                    raise ValueError("Missing bounded diagnostic natural and decoder work deadline")
                deadline = begun + contract["deadline_unix"] - wall
                diagnostic = Diagnostic(engine, panel.config)
                for kind, ids in panel.schedule.items():
                    for index, uid in enumerate(ids, 1):
                        key = (kind, uid)
                        if key not in rows:
                            rows[key] = probe_one(run,panel,diagnostic,monitor,gpu,frozen,deadline,kind,uid)
                        if index % 8 == 0 or index == len(ids):
                            status(run, kind, done=index, expected=len(ids),
                                   counts=dict(Counter(row["kind"] for row in rows.values())))
                    if kind == "gate":
                        proof = gate_receipt(rows)
                        save(run / "gpu_gates.json", proof)
                        if not proof["passed"]:
                            raise RuntimeError("Native stock replay, physical layout or neutral branch GPU gate failed")
                counts = dict(Counter(row["kind"] for row in rows.values()))
                if counts != panel.stage["expected_counts"]:
                    raise ValueError("Diagnostic request roster ended with missing rows")
                status(run, "inference_complete", counts=counts,
                       elapsed_post_load_s=time.perf_counter()-begun, freeze_sha256=frozen)
            finally:
                monitor.close()
    except BaseException as error:
        status(run, "failed", error=repr(error), traceback=traceback.format_exc(),
               counts=dict(Counter(row["kind"] for row in rows.values())))
        raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--preflight", action="store_true")
    options = parser.parse_args()
    run = options.run_dir.resolve()
    if options.preflight:
        print(json.dumps(Panel(run).preflight()), flush=True)
    else:
        run_worker(run)


if __name__ == "__main__":
    main()
