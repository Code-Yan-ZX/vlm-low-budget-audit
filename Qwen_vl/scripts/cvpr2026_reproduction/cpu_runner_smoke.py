"""CPU orchestration smoke for the frozen HAWK runner, without importing torch.

All synthetic request files live in TemporaryDirectory and are removed. The
only durable output is a new immutable smoke JSON. This tests bookkeeping and
qualification branches, not numerical model or CUDA/Transformers behavior.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace


ROOT = Path(__file__).resolve().parents[3]
RUNNER = Path(__file__).with_name("run_hawk_v2.py")
REPORT = ROOT / "Qwen_vl/outputs/cvpr2026_reproduction/run_20261118/hawk_setup/cpu_runner_smoke.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk(value, function):
    return [walk(x, function) for x in value] if isinstance(value, list) else function(value)


def flatten(value):
    if isinstance(value, list):
        return [item for x in value for item in flatten(x)]
    return [value]


class Tensor:
    def __init__(self, values):
        self.values = values

    def float(self):
        return self

    def __sub__(self, other):
        def subtract(a, b):
            return [subtract(x, y) for x, y in zip(a, b)] if isinstance(a, list) else a - b
        return Tensor(subtract(self.values, other.values))

    def __eq__(self, other):
        return Tensor(walk(self.values, lambda x: x == other))

    def all(self):
        return all(flatten(self.values))

    def abs(self):
        return Tensor(walk(self.values, abs))

    def max(self):
        return max(flatten(self.values))

    def index_select(self, dim, indices):
        assert dim == -1

        def select_last(value):
            if value and isinstance(value[0], list):
                return [select_last(x) for x in value]
            return [value[i] for i in indices.values]
        return Tensor(select_last(self.values))


class FakeTorch:
    @staticmethod
    def tensor(values):
        return Tensor(values)

    @staticmethod
    def equal(left, right):
        return left.values == right.values

    @staticmethod
    def isfinite(tensor):
        return Tensor(walk(tensor.values, math.isfinite))

    @staticmethod
    def save(tensor, path):
        Path(path).write_text(json.dumps(tensor.values))


def prefix(variant):
    return [151644, 151655, 42] if variant == "rres20" else [151644, 151655, 151655, 151655, 151655, 42]


def input_sha(variant):
    return hashlib.sha256(json.dumps(prefix(variant)).encode()).hexdigest()


def tensor_record(values):
    return {"values": values, "sha256": hashlib.sha256(json.dumps(values).encode()).hexdigest()}


def fixture(directory):
    data = directory / "data"
    data.mkdir(parents=True)
    items, geometry = [], []
    for dataset in ("TextVQA_VAL", "ChartQA_TEST", "RealWorldQA"):
        for index in range(32):
            item_id = f"{dataset}_{index:02d}"
            image = data / f"{item_id}.fake"
            image.write_bytes(item_id.encode())
            items.append({"id": item_id, "dataset": dataset, "parent": item_id,
                          "image_path": str(image), "image_sha256": sha(image), "prompt": item_id})
            variants = {}
            for name, n, grid in (("native", 4, [[1, 4, 4]]), ("rres20", 1, [[1, 2, 2]])):
                variants[name] = {"visual_tokens": n, "grid": grid,
                                  "input_ids_sha256": input_sha(name)}
            geometry.append({"id": item_id, "native_visual_tokens": 4, **variants})
    (data / "manifest.json").write_text(json.dumps({"items": items}))
    (data / "geometry.json").write_text(json.dumps({"items": geometry}))


def engine_class(mode):
    class FakeEngine:
        torch = FakeTorch
        instances = []

        def __init__(self, model_path):
            del model_path
            self.metadata = {"synthetic": True, "GPU_calls": 0}
            self.calls = []
            self.__class__.instances.append(self)

        def answer(self, image_path, prompt, **kwargs):
            del image_path
            arm = "rres20" if kwargs.get("downsample_ratio") else (
                "hawk20" if kwargs["keep_ratio"] == .2 else "full")
            variant = "rres20" if arm == "rres20" else "native"
            original = prefix(variant)
            keep = [0, 2, 5] if arm == "hawk20" else list(range(len(original)))
            compact = [original[i] for i in keep]
            kept = len(compact)
            output = list(range(100, 100 + kwargs["max_new_tokens"])) if kwargs["force_length"] else [9, 151645]
            positions = [[[i for i in keep]] for _ in range(3)]
            delta = max(keep) + 1 - kept
            record = {
                "text": "synthetic", "status": "complete", "output_token_ids": output,
                "raw_generated_ids": compact + output, "generated_tokens": len(output),
                "original_prompt_tokens": len(original), "kept_prompt_tokens": kept,
                "input_ids_sha256": input_sha(variant),
                "image_grid_thw": [[1, 2, 2]] if variant == "rres20" else [[1, 4, 4]],
                "initial_visual_tokens": 1 if variant == "rres20" else 4,
                "actual_keep_tokens": 1 if arm != "full" else 4,
                "keep_indices": keep if kwargs["hawk_enabled"] else None,
                "budget_interrupted": False, "deadline_exceeded_on_return": False,
                "runtime": {
                    "prefill_cache_length": kept, "cache_sequence_length": kept + len(output) - 1,
                    "rope_deltas": tensor_record([[delta]]),
                    "prefill": {"position_ids": tensor_record(positions),
                                "cache_position": tensor_record(list(range(kept)))},
                    "decode": [{"cache_position": tensor_record([kept + i]),
                                "cache_length_before": kept + i,
                                "position_ids": tensor_record([[[kept + i + delta]]] * 3)}
                               for i in range(len(output) - 1)],
                },
            }
            ordinal = len(self.calls)
            self.calls.append({"id": prompt, "arm": arm, "cap": kwargs["max_new_tokens"],
                               "force": kwargs["force_length"], "enabled": kwargs["hawk_enabled"]})
            if kwargs["return_first_logits"]:
                record["first_logits_cpu"] = Tensor([1., 2., 3.])
            if mode == "identity_failure" and ordinal == 1:
                record["first_logits_cpu"] = Tensor([1., 2., 4.])
            if mode == "geometry_failure" and ordinal == 2:
                record["input_ids_sha256"] = "wrong-frozen-input"
            if mode == "cache_failure" and ordinal == 2:
                record["runtime"]["cache_sequence_length"] += 1
            if mode == "position_failure" and ordinal == 2:
                record["runtime"]["prefill"]["position_ids"]["values"][0][0][1] += 1
            if mode == "forced_length_failure" and ordinal == 8:
                record["generated_tokens"] += 1
            if mode == "budget_interruption" and ordinal == 0:
                record["budget_interrupted"] = True
            return record
    return FakeEngine


def load_runner(fake_engine):
    fake_module = ModuleType("hawk_engine")
    fake_module.Engine = fake_engine
    previous = sys.modules.get("hawk_engine")
    sys.modules["hawk_engine"] = fake_module
    module = ModuleType("hawk_cpu_runner_under_test")
    module.__file__ = str(RUNNER)
    try:
        # exec(compile) deliberately avoids writing the runner's __pycache__.
        exec(compile(RUNNER.read_text(), str(RUNNER), "exec"), module.__dict__)
    finally:
        if previous is None:
            del sys.modules["hawk_engine"]
        else:
            sys.modules["hawk_engine"] = previous
    return module


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_case(mode, gates_only=False):
    fake_engine = engine_class(mode)
    module = load_runner(fake_engine)
    with tempfile.TemporaryDirectory(prefix="hawk-cpu-runner-") as temp:
        directory = Path(temp)
        fixture(directory)
        module.ROOT = directory
        module.RUN = directory
        module.MODEL = directory / "never-loaded-model"
        module.verify_freeze = lambda: {"mock": "CPU orchestration only"}
        clock = SimpleNamespace(now=1000.)
        module.time = SimpleNamespace(perf_counter=lambda: clock.now, time=lambda: 1800000000. + clock.now)
        original_append = module.append
        if mode == "deadline_after_persistence":
            def append_and_expire(path, record):
                original_append(path, record)
                if path.name == "gate.jsonl" and record["ordinal"] == 0:
                    clock.now += 3601.
            module.append = append_and_expire
        previous_argv = sys.argv
        sys.argv = [str(RUNNER)] + (["--gates-only"] if gates_only else [])
        caught = None
        try:
            try:
                module.main()
            except BaseException as exc:
                caught = {"type": type(exc).__name__, "message": str(exc)}
            out = directory / "hawk_attempt1"
            status = json.loads((out / "status.json").read_text())
            records = {name: read_records(out / f"{name}.jsonl") for name in ("gate", "warmup", "timing", "qa")}
            events = read_records(out / "events.jsonl")
            generated = len(fake_engine.instances[0].calls)
            durable = sum(len(rows) for rows in records.values())
            assert generated == durable, (mode, generated, durable)
            assert all(len(records[name]) == status["count"][name] for name in records)
            assert all([r["ordinal"] for r in rows] == list(range(len(rows))) for rows in records.values())
            if mode == "success":
                expected = {"gate": 14, "warmup": 0 if gates_only else 3,
                            "timing": 0 if gates_only else 216, "qa": 0 if gates_only else 288}
                assert status["count"] == expected
                assert caught is None and not events and (out / "GATES_PASS.json").exists()
                assert status["stage"] == ("gates_complete" if gates_only else "complete")
                assert len({(x["id"], x["arm"]) for x in records["qa"]}) == expected["qa"]
                assert len({(x["id"], x["arm"], x["cap"], x["repeat"]) for x in records["timing"]}) == expected["timing"]
                if not gates_only:
                    assert all(x["cap"] == 2048 for x in records["qa"])
                    assert all(x["cap"] in (1, 16) for x in records["timing"])
                try:
                    module.main()
                except FileExistsError:
                    pass
                else:
                    raise AssertionError("Attempt owner did not reject a rerun")
                assert len(fake_engine.instances) == 1
                assert generated == len(fake_engine.instances[0].calls)
            else:
                assert status["stage"] == "failed" and caught is not None and len(events) == 1
                assert not (out / "GATES_PASS.json").exists()
                assert all(not records[name] for name in ("warmup", "timing", "qa"))
            return {"case": mode, "gates_only": gates_only, "pass": True,
                    "generated": generated, "durable_request_records": durable,
                    "count": status["count"], "stage": status["stage"],
                    "caught": caught, "failure_events": len(events),
                    "all_returned_request_records_preserved": generated == durable,
                    "owner_rerun_rejected_without_loading": mode == "success"}
        finally:
            sys.argv = previous_argv


def main():
    if REPORT.exists():
        raise FileExistsError("Preserve the existing smoke report; use a new version")
    torch_before = {name for name in sys.modules if name == "torch" or name.startswith("torch.")}
    cases = [run_case("success"), run_case("success", gates_only=True)]
    cases += [run_case(mode) for mode in ("identity_failure", "geometry_failure", "cache_failure",
                                         "position_failure", "forced_length_failure", "budget_interruption",
                                         "deadline_after_persistence")]
    torch_after = {name for name in sys.modules if name == "torch" or name.startswith("torch.")}
    assert torch_after == torch_before
    report = {
        "kind": "Pure CPU fake-Engine runner orchestration smoke", "status": "PASS",
        "runner": str(RUNNER), "runner_sha256": sha(RUNNER),
        "smoke_script": str(Path(__file__).resolve()), "smoke_script_sha256": sha(Path(__file__)),
        "GPU_calls": 0, "model_loads": 0, "torch_modules_imported": sorted(torch_after - torch_before),
        "cases": cases,
        "boundaries": ["Synthetic N4/K1 inputs, not evidence about real model output or backend equivalence",
                       "Real delta shape/cache formulas remain execution qualification gates; no tolerance or automatic repair",
                       "Returned synthetic answers are checked for durable recording; an Engine exception without an answer cannot supply raw output"],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "cases": len(cases), "report": str(REPORT)}))


if __name__ == "__main__":
    main()
