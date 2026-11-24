"""Repeat paper-derived pruning gates and transfer the author's top-20 VRH IDs."""
from __future__ import annotations

import argparse
from pathlib import Path
import traceback

from scripts.rres_repair.common import save

from . import worker
from .vrh import VRH_ARMS, VRH_IDENTITY, vrh_context

FULL = "full_stock"
FULL_VRH = {f"full_{arm}": arm for arm in VRH_ARMS}
ARMS = ("rres20", "uniform118", "hawk20", FULL, *VRH_ARMS, *FULL_VRH, *worker.SF_ARMS)
IDENTITIES = (VRH_IDENTITY, f"full_{VRH_IDENTITY}")


class Addendum(worker.Study):
    def context(self, arm, gate):
        stripped = arm.removeprefix("full_")
        if stripped in (*VRH_ARMS, VRH_IDENTITY):
            return vrh_context(self.engine, stripped, gate=gate)
        return super().context(arm, gate)

    def request_options(self, arm, item):
        if arm.startswith("full_"):
            return {"variant": "full"}
        return super().request_options(arm, item)

    def gates(self):
        stock = {(uid, arm): self.call(uid, arm, "gate")
                 for uid in self.panel["gates"] for arm in ("rres20", FULL, "hawk20", "uniform118")}
        scopes = {"rres20", FULL}
        qualified = ["rres20", "uniform118", "hawk20", FULL]
        checks = {}
        for arm in (*IDENTITIES, *VRH_ARMS, *FULL_VRH, *worker.SF_ARMS):
            base = FULL if arm.startswith("full_") else ("hawk20" if arm in worker.SF_ARMS else "rres20")
            try:
                observations = {}
                for uid in self.panel["gates"]:
                    row, ref = self.call(uid, arm, "gate"), stock[uid, base]
                    if base in scopes and worker.interface(row) != worker.interface(ref):
                        raise ValueError("VRH intervention changed sequence geometry or cache length")
                    if arm in IDENTITIES and (row["first_logits_sha256"], row["raw_generated_ids"]) != (
                        ref["first_logits_sha256"], ref["raw_generated_ids"]
                    ):
                        raise ValueError("VRH identity gate changed stock output")
                    if base == "hawk20" and (row["actual_keep_tokens"], row["input_ids_sha256"]) != (
                        ref["actual_keep_tokens"], ref["input_ids_sha256"]
                    ):
                        raise ValueError("SFPruner comparator did not use same image and K")
                    observations[uid] = {"operator": row["arm_operator"], "grid": row["image_grid_thw"],
                                         "keep": row["actual_keep_tokens"],
                                         "same_first_logits": row["first_logits_sha256"] == ref["first_logits_sha256"]}
                checks[arm] = {"passed": True, "items": observations}
                if arm not in IDENTITIES:
                    qualified.append(arm)
            except worker.ARM_ERRORS as error:
                checks[arm] = {"passed": False, "error": repr(error), "traceback": traceback.format_exc()}
                self.engine.torch.cuda.empty_cache()
            save(self.run / "gpu_gates.json", checks)
        disabled = set()
        if not checks[VRH_IDENTITY]["passed"]:
            disabled.update(VRH_ARMS)
        if not checks[f"full_{VRH_IDENTITY}"]["passed"]:
            disabled.update(FULL_VRH)
        return [arm for arm in qualified if arm not in disabled]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    worker.execute(parser.parse_args().run.resolve(), study_class=Addendum)
