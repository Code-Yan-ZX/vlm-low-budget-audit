"""CPU contracts for identity probes and the fail-closed pair launcher."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from scripts.rres_repair.common import read
from . import pair_launch, pair_worker
from .shared_cache import answer_pair
from .test_shared_cache import TinyEngine


class PairWorkerTest(unittest.TestCase):
    def test_gate_observes_true_cache_hits_in_the_pinned_tiny_qwen(self):
        torch.set_num_threads(1)
        torch.manual_seed(329)
        engine = TinyEngine()
        engine.torch = torch
        with TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (84, 84), "steelblue").save(path)
            with pair_worker.inspect_gate(engine, steps=4) as traces:
                result = answer_pair(engine, lambda: [
                    {"image_path": path, "prompt": prompt, "options": {"size": (84, 84)}, "keep_for_next": index == 0}
                    for index, prompt in enumerate(("short", "longer actual question"))
                ])
            self.assertEqual(result["vision_encoder_calls"], 1)
            self.assertEqual([trace["vision_body_calls"] for trace in traces], [1, 0])
            for trace in traces:
                self.assertTrue(trace["embedding_finite"])
                self.assertEqual(trace["embedding_dtype"], "torch.bfloat16")
                self.assertEqual(len(trace["logits_steps_sha256"]), 4)
                self.assertEqual(len(trace["final_kv_sha256"]), 64)
            for field in ("rgb_sha256", "packed_sha256", "embedding_sha256"):
                self.assertEqual(traces[0][field], traces[1][field])

    def test_a_failed_identity_gate_never_reaches_qa_or_timing(self):
        with TemporaryDirectory() as directory:
            subject = object.__new__(pair_worker.Study)
            subject.run = Path(directory)
            subject.panel = SimpleNamespace(gates=["pair"])
            core = SimpleNamespace(get_image_features=lambda: None)
            subject.engine = SimpleNamespace(model=SimpleNamespace(model=core), process_vision_info=lambda: None)
            phases, calls = [], []
            subject.phase = lambda name: phases.append(name)

            def request(uid, arm, kind):
                calls.append(kind)
                fields = dict.fromkeys(pair_worker.GATE_FIELDS, "shared")
                if arm == pair_worker.SHARED:
                    fields["first_logits_sha256"] = "not_equal"
                record = {"question_id": "uid", "action": pair_worker.HIGH, "request": fields, "gate": {}}
                return {"references": [record]} if kind == "gate_reference" else {
                    "requests": [record], "vision_encoder_calls": 1}

            subject.request = request
            with self.assertRaisesRegex(RuntimeError, "Strict independent-language"):
                subject.execute()
            self.assertEqual(phases, ["gpu_gates"])
            self.assertEqual(calls, ["gate", "gate", "gate_reference"])
            self.assertFalse(read(subject.run / "gpu_gates.json")["passed"])

    def test_incomplete_prerequisite_never_spawns_or_queues(self):
        with TemporaryDirectory() as directory, patch.object(pair_launch, "predecessors_complete", return_value=False), \
                patch.object(pair_launch.subprocess, "Popen") as launch:
            with self.assertRaisesRegex(RuntimeError, "have not both reached"):
                pair_launch.start(Path(directory))
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
