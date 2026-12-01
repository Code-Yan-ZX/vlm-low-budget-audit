"""Versioned, narrowly patched loader for the fixed official Hi-Lo release.

No upstream file is rewritten. This module is not a reimplementation: it loads
the released model body after exact, source-hash-checked compatibility edits.
CPU integration qualification is separate from pretrained QA reproduction.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


UPSTREAM_COMMIT = "29265e3b13ef89ecfd2cbd8803f1678a2ce1bdb6"
MODEL_SHA256 = "d9e847c2ec5745f0998f005a39ae2bd14ac2c9d819e0d93499a5e657fe4af673"
DEFAULT_UPSTREAM = (
    Path(__file__).resolve().parents[3]
    / "outputs/research_reassessment/run_20261117/upstream/Hi-Lo_Prune"
)
MODEL_RELATIVE = "hilo_prune/models/qwen3_vl/modeling_hilo_qwen3_vl.py"
TRANSFORMERS_COMMIT = "e2e8dbed13c6a8455fd85c15c9fa91c99d609010"

# The undefined legacy temporary guards only a dtype cast. The official
# hierarchical selector already returns LongTensor indices; make that cast
# unconditional without changing selected indices, attention or pruning.
PATCHES = [
    {
        "id": "undefined_index_cast",
        "before": "                if top_index_1.numel() == 0:\n                    keep_image_indices = keep_image_indices.to(torch.long)",
        "after": "                keep_image_indices = keep_image_indices.to(torch.long)",
        "reason": "top_index_1 is never defined; the guarded operation is only a redundant index dtype cast.",
    }
]


def patched_source(upstream: str | Path = DEFAULT_UPSTREAM):
    upstream = Path(upstream).resolve()
    path = upstream / MODEL_RELATIVE
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != MODEL_SHA256:
        raise ValueError(f"Unexpected official model bytes: {actual}")
    original = raw.decode("utf-8")
    source = original
    for patch in PATCHES:
        if source.count(patch["before"]) != 1:
            raise ValueError(f"Patch {patch['id']} does not have exactly one target")
        source = source.replace(patch["before"], patch["after"], 1)
    return original, source


def write_patch_record(destination: str | Path, upstream: str | Path = DEFAULT_UPSTREAM):
    """Publish a reviewable diff and justification before any model loading."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    original, source = patched_source(upstream)
    diff = "".join(difflib.unified_diff(
        original.splitlines(keepends=True), source.splitlines(keepends=True),
        fromfile=f"official/{MODEL_RELATIVE}", tofile=f"minimal_fix_v1/{MODEL_RELATIVE}",
    ))
    record = {
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_model_sha256": MODEL_SHA256,
        "patched_model_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "fixes": PATCHES,
        "scope": "Implementation compatibility only; selector and fusion algorithm unchanged.",
    }
    for name, body in [("patches_v1.diff", diff), ("fix_manifest_v1.json", json.dumps(record, indent=2) + "\n")]:
        path = destination / name
        if path.exists() and path.read_text() != body:
            raise FileExistsError(f"Refusing to overwrite a different record: {path}")
        path.write_text(body)
    return record


def model_module(upstream: str | Path = DEFAULT_UPSTREAM):
    """Import the model in a distinct module; leave frozen upstream untouched."""
    upstream = Path(upstream).resolve()
    _, source = patched_source(upstream)
    name = "eadp_official_hilo_minimal_v1"
    if name in sys.modules:
        return sys.modules[name]
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    module.__file__ = str(upstream / MODEL_RELATIVE)
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def configure(config, *, keep_ratio=0.1, candidate_ratio=0.3, prune_layer=2,
              fusion=True):
    """Apply the author's published Qwen3 defaults, preserving their algorithm."""
    target = getattr(config, "text_config", config)
    target.hilo_keep_ratio = keep_ratio
    target.hilo_candidate_ratio = candidate_ratio
    target.hilo_prune_layer = prune_layer
    target.hilo_use_fusion = fusion
    target.hilo_fusion_strength = 0.3
    target.hilo_top_k_ratio = 0.1
    target.hilo_attention_threshold = 0.05
    target.hilo_fusion_layers = list(range(prune_layer))
    return config


def load_model(model_path, *, upstream=DEFAULT_UPSTREAM, keep_ratio=0.1,
               candidate_ratio=0.3, prune_layer=2, fusion=True,
               attn_implementation="flash_attention_2", **kwargs):
    """Return the official class with standard forward/generate interfaces.

    Caller owns dtype/device placement and runtime qualification. No downloads,
    precision changes or backend fallbacks are silently selected here.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    configure(config, keep_ratio=keep_ratio, candidate_ratio=candidate_ratio,
              prune_layer=prune_layer, fusion=fusion)
    return model_module(upstream).Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, config=config, local_files_only=True,
        attn_implementation=attn_implementation, **kwargs,
    )
