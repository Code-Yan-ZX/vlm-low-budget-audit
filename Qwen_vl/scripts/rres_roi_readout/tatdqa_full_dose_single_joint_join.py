"""Match single-crop questions and ordered joint reads on the full-dose rasters."""

from collections import Counter
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

from scripts.rres_repair.common import read, save, verify_freeze
from scripts.rres_roi_readout import tatdqa_joint_digit_transcribe_run as joint
from scripts.rres_roi_readout import tatdqa_target_digit_dose_qwen3_run as dose
from scripts.rres_roi_readout.stroke_filter_prepare import pin, read_rgb


OUT = dose.RUN.with_name("cpu_tatdqa_full_dose_single_joint_join_20261203")
SOURCE_AUDIT = dose.RUN.with_name("cpu_tatdqa_full_dose_order_audit_20261203")
SINGLE = dose.source.original
WORKER = dose.WORKER
VISUAL = (*SINGLE.VISUAL, *SINGLE.STREAMS)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    verify_freeze(SOURCE_AUDIT)
    single_report = read(SOURCE_AUDIT / "report.json")
    if (
        single_report["different_vision_not_scored"]
        or len(single_report["groups"]) != 24
    ):
        raise ValueError("Single-prompt audit must include all 24 page-orders")
    with patch.object(WORKER.qwen3, "CAP", dose.CAP):
        items, replies, _, _, single_receipt = SINGLE.auditor.audit(
            dose.RUN,
            panel_loader=dose.panel,
            require_untruncated=False,
            layout_reference_arm=dose.source.LOW,
        )
    items = {row["id"]: row for row in items}
    joints, joint_replies, _, _, joint_receipt = joint.standard.audit(
        joint.RUN,
        panel_loader=joint.panel,
        require_untruncated=False,
        layout_reference_arm=joint.ARM,
    )
    joints = {(row["parent"], row["order"]): row for row in joints}
    *cfg, _ = WORKER.initialize(read(dose.RUN / "processor.json"))
    cfg[-1].set_num_threads(4)
    report = []
    classes = {key: Counter() for key in ("80", "86")}
    for group in single_report["groups"]:
        joint_item = joints[group["parent"], group["order"]]
        truth = group["ordered_gold"]
        joint_reply = joint_replies[joint_item["id"]][joint.ARM]
        joint_images = [
            read_rgb(view) for view in joint_item["arms"][joint.ARM]["views"]
        ]
        joint_pack, joint_proof = WORKER.stock_pack_images(
            joint_images, joint_item["prompt"], *cfg, local_visual_k=SINGLE.LOCAL
        )
        joint_layout = SINGLE.visual_positions(joint_pack, joint_proof, cfg)
        answer = joint_reply["answer"]
        parsed = joint.parse(answer) if not joint_reply["truncated"] else None
        exact = parsed == [joint.score.numeric(numeral, "") for numeral in truth]
        for slot, uid in enumerate(group["request_ids"], start=2):
            item = items[uid]
            arm = dose.source.TRUE
            reply = replies[uid][arm]
            if (
                any(reply[key] != joint_reply[key] for key in VISUAL)
                or item["asked_image_slot"] != slot
                or item["dose_eighths"] != 8
                or item["ordered_printed_values"]
                != joint_item["ordered_printed_values"]
                or item["ordered_printed_values"] != truth
                or reply["answer"] != group["slot_answers"][slot - 2]
            ):
                raise ValueError(
                    f"Single and joint inputs or source binding differ for {uid}"
                )
            images = [read_rgb(view) for view in item["arms"][arm]["views"]]
            packet, proof = WORKER.stock_pack_images(
                images, item["prompt"], *cfg, local_visual_k=SINGLE.LOCAL
            )
            if SINGLE.visual_positions(packet, proof, cfg) != joint_layout:
                raise ValueError(
                    f"Single and joint visual-position coordinates differ for {uid}"
                )
        strata = classes[str(group["actual_visual_k"])]
        strata[
            f"{group['pattern']}/{'joint_order_correct' if exact else 'joint_order_incorrect'}"
        ] += 1
        report.append(
            {
                **group,
                "joint_id": joint_item["id"],
                "joint_response": answer,
                "joint_order_correct": exact,
                "matched_absolute_visual_mrope_sha256": joint_layout[0],
                "matched_per_image_bf16_sha256": joint_layout[1],
            }
        )
    if cfg[-1].cuda.is_initialized():
        raise RuntimeError("Join unexpectedly initialized CUDA")
    OUT.mkdir(exist_ok=False)
    target = OUT / "report.json"
    save(
        target,
        {
            "scope": "After-result same-visual panel comparison of isolated versus ordered joint transcription. "
            "Question wording, response format and total text positions differ.",
            "single_ledger_audit": single_receipt,
            "joint_ledger_audit": joint_receipt,
            "matched_single_requests": 2 * len(report),
            "matched_joint_requests": len(report),
            "cpu_gpu_requests": 0,
            "by_visual_k": classes,
            "rows": report,
        },
    )
    files = [
        target,
        Path(copy2(__file__, OUT / Path(__file__).name)),
        SOURCE_AUDIT / "freeze.json",
        *(
            run / name
            for run in (dose.RUN, joint.RUN)
            for name in ("freeze.json", "requests.jsonl")
        ),
    ]
    save(OUT / "freeze.json", {"files": [pin(path) for path in files]})
    print(classes, verify_freeze(OUT), flush=True)


if __name__ == "__main__":
    main()
