"""Local AttWarp-Distill training and one-reader-pass R-res evaluation.

Uses the published MarginalNet exactly. The missing author feature helper is
replaced by frozen CLIP-L/14@336 penultimate patches and pooled Qwen text
embeddings. Student deployment reads the source via a learned separable CDF.
"""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from scripts.rres_repair.common import MODEL, ROOT, UPSTREAM, read, save, sha, status
from .attwarp import draft_attention, load_sampler, sampling_mask


ROOT_OUT = ROOT / "Qwen_vl/outputs"
HOME = ROOT_OUT / "rres_evidence_full"
DEFAULT_WORK = HOME / "run_20261126/attwarp_distill_training"
MANIFEST = ROOT_OUT / "rres_repair/run_20261119/data/train_manifest.json"
CLIP_ROOT = Path("/home/dell/.cache/huggingface/hub/models--openai--clip-vit-large-patch14-336/snapshots")
CLIP_CONFIG = CLIP_ROOT / "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
CLIP_WEIGHTS = CLIP_ROOT / "55ac000197133e202aa4e8bafcd01bf5a7da6e49"
NET_FILE = Path("AttWarp/model/marginalnet_full_dataset/model.py")
NET_SHA = "09a4423a70ff632019e5a9daf8998c3c5167f081387e8840d9d819685536e1c0"
SEED, BATCH, EPOCHS, BINS = 13, 16, 20, 24


def network(assets, text_width):
    source = Path(assets) / NET_FILE
    if sha(source) != NET_SHA:
        raise ValueError("Unexpected author MarginalNet revision")
    spec = importlib.util.spec_from_file_location("attwarp_author_marginalnet", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MarginalNet(1024, text_width, hidden=256)


class Features:
    def __init__(self, engine):
        import torch
        from transformers import CLIPVisionModel, CLIPVisionConfig, CLIPImageProcessor

        self.engine = engine
        config = CLIPVisionConfig.from_pretrained(CLIP_CONFIG, local_files_only=True)
        self.vision, loaded = CLIPVisionModel.from_pretrained(
            CLIP_WEIGHTS, config=config, torch_dtype=torch.bfloat16, local_files_only=True,
            output_loading_info=True,
        )
        if any(loaded.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("CLIP vision parameters did not load completely")
        self.vision.to(engine.device).eval().requires_grad_(False)
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_CONFIG, local_files_only=True)
        self.embedding = engine.model.get_input_embeddings()
        self.text_width = self.embedding.weight.shape[1]

    def __call__(self, image, question):
        import torch
        with torch.no_grad():
            # Keep the entire field of view aligned to the teacher's 24x24 targets.
            raster = image.resize((336, 336), Image.Resampling.BICUBIC)
            pixels = self.processor(
                images=raster, do_resize=False, do_center_crop=False, return_tensors="pt"
            ).pixel_values.to(device=self.engine.device, dtype=self.vision.dtype)
            states = self.vision(pixels, output_hidden_states=True).hidden_states[-2][:, 1:]
            visual = states.transpose(1, 2).reshape(1, 1024, BINS, BINS)
            ids = self.engine.processor.tokenizer(question, return_tensors="pt", add_special_tokens=False).input_ids
            if ids.numel() == 0:
                raise ValueError("Question tokenization produced no tokens")
            # The author's first text operation is an unweighted masked mean.
            text = self.embedding(ids.to(self.engine.device)).float().mean(1, keepdim=True)
            return visual.contiguous(), text


def target_axes(attention, native_size):
    import torch
    import torch.nn.functional as F

    mask = sampling_mask(attention, native_size)
    small = F.adaptive_avg_pool2d(torch.from_numpy(mask.copy()).float()[None, None], (BINS, BINS))
    x, y = small.mean(2)[0, 0], small.mean(3)[0, 0]
    if x.sum() <= 0 or y.sum() <= 0:
        raise ValueError("Empty teacher density")
    return torch.stack((x / x.sum(), y / y.sum()))


def render_axes(source, px, py, size, sampler):
    # An outer product has exactly these normalized marginals. The authors'
    # pinned inverse-CDF and OpenCV code then handles the full source image.
    axes = []
    for p, length in ((px, source.width), (py, source.height)):
        density = p.detach().float().cpu().numpy().reshape(-1)
        if (len(density) != BINS or not np.isfinite(density).all() or
                np.min(density) < 0 or abs(float(density.sum()) - 1.) > .0001):
            raise ValueError("Invalid predicted axis density")
        # Interpolate the binned CDF at true source pixel edges. This conserves
        # probability mass, including when source dimensions are not divisible by 24.
        cdf = np.r_[0., np.cumsum(density, dtype=np.float64)]
        interp = np.interp(np.arange(length + 1) / length, np.linspace(0, 1, len(cdf)), cdf)
        axes.append(np.diff(interp) * length)
    attention = np.outer(axes[1], axes[0])
    return Image.fromarray(sampler(np.asarray(source.convert("RGB")), attention, *size))


def build(engine, assets, mode, work=None):
    if mode != "attwarp_distill":
        raise ValueError(f"Unknown distilled arm {mode}")
    import torch
    from safetensors.torch import load_file

    work = Path(work or Path(assets).parent / "run_20261126/attwarp_distill_training")
    results = read(work / "result.json")
    checkpoint = work / "marginalnet.safetensors"
    if sha(checkpoint) != results["checkpoint_sha256"]:
        raise ValueError("Distilled checkpoint does not match selection record")
    engine = getattr(engine, "core", engine)
    features = Features(engine)
    net = network(assets, features.text_width).to(engine.device)
    net.load_state_dict(load_file(str(checkpoint)), strict=True)
    net.requires_grad_(False).eval()
    sampler = load_sampler(assets)

    def run(source_rgb, question, native_rgb):
        with torch.inference_mode():
            vision, text = features(native_rgb, question)
            mask = text.new_ones((1, 1, 1))
            px, py = net(vision, BINS, BINS, text, mask)
            image = render_axes(source_rgb, px, py, native_rgb.size, sampler)
        return image, {
            "method": mode, "checkpoint_sha256": results["checkpoint_sha256"],
            "extra_clip_forwards": 1, "extra_7b_generations": 0,
            "horizontal_density": px.flatten().tolist(), "vertical_density": py.flatten().tolist(),
            "clip_grid": [BINS, BINS],
        }
    return run


def prepare(work, assets):
    from scripts.rres_evidence_full.attwarp import WARP_RELATIVE
    official = HOME / "run_20261126/items.json"
    fresh = ROOT_OUT / "rres_auto_roi/run_20261126/manifest.json"
    input_files = [MANIFEST, official, fresh, Path(__file__), Path(__file__).with_name("attwarp.py"),
                   assets / NET_FILE, assets / WARP_RELATIVE, CLIP_CONFIG / "config.json",
                   CLIP_CONFIG / "preprocessor_config.json", CLIP_WEIGHTS / "model.safetensors"]
    original = read(MANIFEST)
    split = original["splits"]
    rows = split["fit"] + split["val"]
    if len(split["fit"]) != 512 or len(split["val"]) != 64:
        raise ValueError("Unexpected historical training panel")
    controls = list(read(official).values()) + read(fresh)["items"]
    for key in ("pixel_sha256", "image_sha256"):
        ids = {r[key] for r in rows}
        if len(ids) != len(rows) or ids & {r[key] for r in controls}:
            raise ValueError(f"TRAIN conflicts with official, fresh, or another TRAIN image by {key}")
    if any(original["exclusions"].get(name) != 0 for name in ("fit_val_overlap", "fit_reserved_overlap",
                                                              "val_reserved_overlap", "fit_eval_overlap", "val_eval_overlap")):
        raise ValueError("Historical exclusion verification is incomplete")
    images = {}
    for r in rows:
        if r["original_split"] != "train" or r["role"] not in ("fit", "val"):
            raise ValueError("Training roster crossed an input role")
        path = Path(r["image_path"])
        if sha(path) != r["image_sha256"]:
            raise ValueError(f"Training input changed: {path}")
        images[r["id"]] = r["image_sha256"]
    record = {
        "roster": {s: [r["id"] for r in split[s]] for s in ("fit", "val")},
        "inputs": {str(p.resolve()): sha(p) for p in input_files},
        "image_hashes": images, "counts": {s: dict(Counter(r["dataset"] for r in split[s])) for s in ("fit","val")},
        "training": {"seed": SEED, "batch": BATCH, "epochs": EPOCHS, "lr": 3e-4, "weight_decay": 1e-4,
                     "grad_clip": 1., "loss": "10x L1 of the two normalized 24-bin PDFs", "checkpoint_selection": "minimum validation PDF loss, earliest on ties",
                     "teacher": "Qwen2.5-VL-7B 20-token greedy draft on actual R-res RGB, layer index 16; release mask enhancement",
                     "features": "frozen CLIP-L/14@336 -2 patch features of square-resized full thumbnail, mean frozen Qwen input token embedding of raw question",
                     "classifier": "unmodified 256-hidden author MarginalNet; no VANILLA crop, target QA scores, or evaluation examples used for training",
                     "pixel_transfer": "piecewise-uniform source-pixel density within each of 24 learned axis bins, original RGB to native output grid"},
        "prior_manifest_exclusions": original["exclusions"], "evaluation_and_fresh_overlap": 0,
    }
    freeze = work / "training_protocol.json"
    if freeze.exists() and read(freeze) != record:
        raise ValueError(f"Different training configuration already present at {work}")
    if not freeze.exists():
        save(freeze, record)
    return record


def atomic_tensor_dump(path, value):
    import torch
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def cache_examples(work, split, engine, features, protocol_hash):
    import torch
    from scripts.rres_field_distill.runtime import stock_geometry

    cache = work / "teacher_features"
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    for role in ("fit", "val"):
        entries = []
        for item in split[role]:
            uid = item["id"]
            file = cache / f"{uid}.pt"
            if not file.exists():
                with Image.open(item["image_path"]) as src:
                    original = engine.process_vision_info([[{"role": "user","content":[
                        {"type": "image", "image": src.copy(),
                         "min_pixels": (area := stock_geometry(engine.smart_resize, *src.size)["low_pixels"]),
                         "max_pixels": area}]}]])[0][0]
                attention, ids = draft_attention(engine, item["question"], original)
                axes = target_axes(attention, original.size)
                v, text = features(original, item["question"])
                atomic_tensor_dump(file, {"id": uid, "role": role, "protocol_sha256": protocol_hash,
                    "visual": v[0].cpu().contiguous(), "text": text[0, 0].cpu().contiguous(),
                    "axes": axes, "attention": attention, "draft_ids": ids,
                    "image_sha256": item["image_sha256"], "native_wh": list(original.size)})
            data = torch.load(file, map_location="cpu", weights_only=True)
            if (data["protocol_sha256"] != protocol_hash or data["id"] != uid or data["role"] != role or
                    data["image_sha256"] != item["image_sha256"] or data["visual"].shape != (1024, BINS, BINS)
                    or data["axes"].shape != (2, BINS) or not data["draft_ids"]):
                raise ValueError(f"Stale or invalid cache entry {file}")
            entries.append((data["visual"], data["text"], data["axes"]))
            if len(entries) % 16 == 0 or len(entries) == len(split[role]):
                status(work, "teacher_cache", role=role, completed=len(entries), total=len(split[role]))
        result[role] = entries
    return result


def train_epochs(work, assets, cache, text_width, device):
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(SEED)
    net = network(assets, text_width).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    order = torch.Generator().manual_seed(SEED)
    history = []
    best = float("inf")
    for epoch in range(EPOCHS):
        losses = {}
        for role in ("fit", "val"):
            train = role == "fit"
            net.train(train)
            rows = cache[role]
            indices = torch.randperm(len(rows), generator=order).tolist() if train else list(range(len(rows)))
            total = 0.
            for offset in range(0, len(rows), BATCH):
                group = [rows[i] for i in indices[offset:offset+BATCH]]
                v, text, axes = (torch.stack(column).to(device) for column in zip(*group))
                with torch.inference_mode(False), torch.set_grad_enabled(train):
                    px, py = net(v, BINS, BINS, text[:,None], text.new_ones((len(group), 1, 1)))
                    loss = 10 * ((px - axes[:,0]).abs().mean() + (py - axes[:,1]).abs().mean())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite marginal loss at epoch {epoch + 1}")
                    if train:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                    total += len(group) * float(loss.detach())
            losses[role] = total / len(rows)
        history.append({"epoch":epoch + 1, **losses})
        if losses["val"] < best:
            best = losses["val"]
            candidate = work / "marginalnet.safetensors.tmp"
            save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}, str(candidate))
            os.replace(candidate, work / "marginalnet.safetensors")
        save(work / "history.json", history)
        status(work, "train", **history[-1])
    return history


def train(work, assets):
    import torch
    from scripts.hawk_full.engine import Engine
    from scripts.hawk_full.resources import GPU, wait_clear

    with (HOME / "execution.lock").open("a") as lock:
        status(work, "waiting_gpu_owner")
        fcntl.flock(lock, fcntl.LOCK_EX)
        protocol = prepare(work, assets)
        assert protocol["counts"]
        protocol_hash = sha(work / "training_protocol.json")
        if (work / "result.json").is_file():
            result = read(work / "result.json")
            if result["protocol_sha256"] != protocol_hash or sha(work / "marginalnet.safetensors") != result["checkpoint_sha256"]:
                raise ValueError("Completed training result no longer validates")
            status(work, "complete", **result)
            return
        status(work, "waiting_gpu")
        wait_clear(GPU(), owner=-1, deadline=time.time()+7200, allow_ollama_unload=False)
        status(work, "loading")
        engine = Engine(MODEL, upstream_path=UPSTREAM)
        features = Features(engine)
        cache = cache_examples(work, read(MANIFEST)["splits"], engine, features, protocol_hash)
        width = features.text_width
        del features, engine
        torch.cuda.empty_cache()
        # Model imports can change ambient autograd state in the pinned stack.
        with torch.inference_mode(False), torch.enable_grad():
            history = train_epochs(work, assets, cache, width, "cuda:0")
        result = {"protocol_sha256":protocol_hash, "checkpoint_sha256":sha(work/"marginalnet.safetensors"),
                  "selected_epoch":min(history,key=lambda row:row["val"])["epoch"], "epochs":len(history),
                  "fit_parents":len(cache["fit"]), "val_parents":len(cache["val"]), "updates":EPOCHS*(len(cache["fit"])//BATCH),
                  "selected_val_loss":min(row["val"] for row in history)}
        save(work / "result.json", result)
        status(work, "complete", **result)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("operation", choices=("prepare", "train"))
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    p.add_argument("--assets", type=Path, default=HOME / "assets")
    args = p.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    try:
        if args.operation == "prepare":
            prepare(args.work_dir, args.assets)
        else:
            train(args.work_dir, args.assets)
    except Exception:
        import traceback
        status(args.work_dir, "failed", traceback=traceback.format_exc())
        raise
