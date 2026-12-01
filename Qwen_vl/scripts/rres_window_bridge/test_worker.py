"""Check that failed gates end the mechanism before any formal measurements."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.rres_repair.common import read
from . import launch, worker


class FailedGateTest(unittest.TestCase):
    def test_bf16_identity_failure_preserves_proof_and_stops_the_study(self):
        with TemporaryDirectory() as directory:
            subject = object.__new__(worker.Study)
            subject.run = Path(directory)
            subject.panel = SimpleNamespace(gates=["image"])
            subject.gate_tensors = {}
            phases, kinds = [], []
            subject.phase = lambda name: phases.append(name)
            layout = {idx: {"attention_offsets": [0, 16]} for idx in (1, 7, 15, 23, 31)}

            def request(uid, arm, kind):
                kinds.append(kind)
                row = dict.fromkeys(worker.IDENTITY_FIELDS, "identical")
                row.update(visual_layout=layout, actual_keep_tokens=4, embeddings_sha256=arm,
                           bridge={"window_count": 1, "window_lengths_multiset": [16], "query_key_pairs": 256,
                                   "exact_physical_rope": True})
                subject.gate_tensors[kind, uid, arm] = (torch.zeros(1), torch.zeros(1))
                return row

            subject.request = request
            with self.assertRaisesRegex(RuntimeError, "Strict BF16"):
                subject.execute()
            self.assertEqual(phases, ["gpu_gates"])
            self.assertEqual(kinds, ["gate"] * 4 + ["restoration"])
            proof = read(subject.run / "gpu_gates.json")
            self.assertFalse(proof["passed"])
            self.assertFalse(proof["items"]["image"]["checks"]["identity_embeddings_logits_and_output_exact"])

    def test_active_predecessor_prevents_worker_spawn(self):
        with TemporaryDirectory() as directory, patch.object(launch, "predecessor_complete", return_value=False), \
                patch.object(launch.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "has not finished"):
                launch.start(Path(directory))
            spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
