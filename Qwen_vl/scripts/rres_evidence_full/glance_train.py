"""Bounded local TextOCR scorer fit for the frozen Qwen2.5 Glance transfer."""
from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from scripts.rres_repair.common import ROOT, read, save, sha

ASSETS = ROOT / "Qwen_vl/outputs/rres_evidence_full/assets"
DATA = ASSETS / "glance_textocr_train"
SEED, FIT, VALID, EPOCHS, BATCH = 20261126, 512, 64, 3, 16


def prepare():
    from scripts.rres_auto_roi.data import OCR, field_candidates, historical_index
    from scripts.rres_field_distill.data import TEXT, parent_row, source_payloads
    from scripts.rres_repair.prepare import image_metadata, write_new

    if (DATA / "manifest.json").exists():
        return checked_manifest()
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "images").mkdir(exist_ok=True)
    pool, _, _ = field_candidates(sorted(TEXT.glob("train-*.parquet")))
    registry, sources, audit = historical_index(DATA)
    pool = [(row, field) for row, field in pool if not registry.matches(parent_row(row))]
    pool.sort(key=lambda pair: hashlib.sha256(
        f"glance-box-fit-20261126/{pair[0]['image_id']}".encode()).hexdigest())
    ocr = read(OCR)
    rows = []
    for offset in range(0, len(pool), 640):
        batch = pool[offset:offset + 640]
        images = source_payloads([row for row, _ in batch])
        for row, field in batch:
            image = images[(row["source_parquet"], row["source_row"])]
            metadata = image_metadata(image)
            item = parent_row(row)
            if metadata["image_size"] != field["ocr_dims_wh"] or registry.matches(item | metadata):
                continue
            # Also reject duplicates between fitting and calibration parents.
            registry.add(item | metadata, "new_glance_training")
            image_path = DATA / "images" / (metadata["image_sha256"] + metadata["suffix"])
            if image_path.exists():
                if sha(image_path) != metadata["image_sha256"]:
                    raise RuntimeError(f"Changed source image {image_path}")
            else:
                write_new(image_path, image)
            w, h = metadata["image_size"]
            word_boxes = []
            for uid in ocr["imgToAnns"][row["image_id"]]:
                x, y, bw, bh = ocr["anns"][uid]["bbox"]
                if bw > 0 and bh > 0:
                    word_boxes.append([max(0, x/w), max(0, y/h), min(1, (x+bw)/w), min(1, (y+bh)/h)])
            rows.append({"id": item["id"], "parent": item["parent"], "question": item["question"],
                         "role": "fit" if len(rows) < FIT else "validation", "image_path": str(image_path),
                         "sha256": metadata["image_sha256"], "source_parquet": row["source_parquet"],
                         "source_row": row["source_row"], "answer_box": field["known_roi"],
                         "ocr_boxes": word_boxes})
            if len(rows) == FIT + VALID:
                break
        if len(rows) == FIT + VALID:
            break
    if len(rows) != FIT + VALID:
        raise ValueError(f"Only {len(rows)} eligible independent TRAIN parents")
    save(DATA / "manifest.json", {"items": rows, "seed": SEED, "epochs": EPOCHS, "batch": BATCH,
                                "sources": sources, "prior_index": audit, "textocr_sha256": sha(OCR),
                                "domain": "Official TRAIN. Unique high-consensus fields only. No Visual-CoT."})
    return checked_manifest()


def checked_manifest():
    manifest = read(DATA / "manifest.json")
    rows = manifest["items"]
    if (len(rows) != FIT + VALID or len({x["parent"] for x in rows}) != len(rows)
            or len({x["sha256"] for x in rows}) != len(rows)
            or any(sha(row["image_path"]) != row["sha256"] for row in rows)):
        raise ValueError("Training roster/image integrity failed")
    return manifest


def fit(engine, assets=ASSETS):
    import torch
    from torch.nn import functional as F
    from PIL import Image
    from .glance import SCORER_NAME, load_author

    started = time.perf_counter()
    assets = Path(assets)
    destination = assets / SCORER_NAME
    report_file = DATA / "training_report.json"
    manifest = checked_manifest()
    if report_file.is_file():
        report = read(report_file)
        if (sha(destination) != report["checkpoint_sha256"] or sha(DATA / "manifest.json") != report["manifest_sha256"]
                or report["updates"] != FIT // BATCH * EPOCHS):
            raise RuntimeError("Completed scorer differs from its training record")
        return report
    _, _, author = load_author(assets)
    device = engine.device
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    # Reuse native dense visual features of each labelled training image across all epochs.
    cached = {"fit": [], "validation": []}
    for row in manifest["items"]:
        with Image.open(row["image_path"]) as im:
            rgb = im.convert("RGB")
        packet = engine.processor.image_processor(images=rgb, return_tensors="pt")
        ids = engine.processor.tokenizer(row["question"], return_tensors="pt", add_special_tokens=False).input_ids[0]
        with torch.no_grad():
            grid = packet.image_grid_thw.to(device)
            vision = engine.model.model.get_image_features(packet.pixel_values.to(device), grid).cpu()
            q = engine.model.get_input_embeddings()(ids.to(device)).cpu()
        _, h, w = packet.image_grid_thw[0].tolist()
        h, w = h // 2, w // 2
        ans, r, c = author.box_coverage(h, w, [row["answer_box"]])
        words, _, _ = author.box_coverage(h, w, row["ocr_boxes"])
        if h*w != vision.shape[0] or not ans.any():
            raise ValueError(f"Invalid feature-target grid for {row['id']}")
        cached[row["role"]].append((vision, q, r, c, h, w, ans, words.gt(0)))
    d = engine.model.get_input_embeddings().weight.shape[1]
    net = author.EvidenceScorer(d=d).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    total = FIT // BATCH * EPOCHS
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=total, pct_start=.05)

    def compute(item):
        v, q, r, c, h, w, target, words = item
        rel, text = net(v.to(device), q.to(device), r.to(device), c.to(device), h, w)
        loss = author.listwise_loss(rel, target)
        # The author's listwise helper assumes target and logits are already on the same device.
        loss = loss + .2 * F.binary_cross_entropy_with_logits(text, words.to(device).float())
        return loss, rel

    def validate():
        net.eval()
        loss, hit = [], []
        with torch.no_grad():
            for item in cached["validation"]:
                value, rel = compute(item)
                keep = torch.topk(rel, max(1, math.ceil(.05*rel.numel()))).indices.cpu()
                loss.append(value.item())
                hit.append(float(item[-2].index_select(0, keep).gt(0).any()))
        return {"mean_loss": sum(loss)/len(loss), "top5pct_box_hit": sum(hit)/len(hit)}

    metrics = []
    with torch.inference_mode(False), torch.enable_grad():
        metrics.append({"epoch": 0, **validate()})
        for epoch in range(EPOCHS):
            net.train()
            order = list(range(FIT))
            rng.shuffle(order)
            losses = []
            for offset in range(0, FIT, BATCH):
                opt.zero_grad(set_to_none=True)
                for i in order[offset:offset + BATCH]:
                    loss, _ = compute(cached["fit"][i])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite scorer loss")
                    (loss / BATCH).backward()
                    losses.append(loss.item())
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                schedule.step()
            metrics.append({"epoch": epoch+1, "mean_fit_loss": sum(losses)/len(losses), **validate()})
        tmp = destination.with_suffix(f".tmp.{os.getpid()}")
        torch.save({"d": d, "hidden": net.h, "state_dict": net.cpu().state_dict()}, tmp)
        os.replace(tmp, destination)
    report = {"checkpoint_sha256": sha(destination), "manifest_sha256": sha(DATA / "manifest.json"),
              "fit_count": FIT, "validation_count": VALID, "updates": total, "epochs": EPOCHS,
              "seed": SEED, "metrics": metrics, "seconds": time.perf_counter() - started,
              "checkpoint_choice": "fixed epoch 3; no evaluation output used",
              "training_scope": "local Qwen2.5 scorer; frozen VLM; TextOCR only; no visual CoT or self-distillation"}
    save(report_file, report)
    return report


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=("prepare", "fit"))
    args = parser.parse_args()
    if args.action == "prepare":
        result = prepare()
        print(json.dumps({"count": len(result["items"]), "manifest": str(DATA / "manifest.json")}))
    else:
        from scripts.hawk_full.engine import Engine
        from scripts.rres_repair.common import MODEL, UPSTREAM
        print(json.dumps(fit(Engine(MODEL, upstream_path=UPSTREAM))))
