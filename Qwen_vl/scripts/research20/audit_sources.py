"""Read-only model identity and conservative inference dependency closure.

The returned Python/config paths are frozen by the caller. Native extension
versions are identity metadata; this does not pretend to hash CUDA kernels or
the base model's multi-GB weight contents (the existing frozen weight stat
contract is checked explicitly).
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys

QWEN = Path(__file__).resolve().parents[2]
BASE_PROTOCOL = QWEN/'outputs/paired_pruning/run_20261111/protocol.json'


def model_identity():
    """Resolve the actual configured snapshot and verify the established freeze.

    No model is loaded, no GPU work is launched, and no network is used.
    A missing local snapshot or changed metadata/stat/environment raises.
    """
    from .history import _model_identity
    from scripts.paired_pruning.artifacts import sha256
    value = _model_identity(json.loads(BASE_PROTOCOL.read_text()))
    value.update(base_protocol_path=str(BASE_PROTOCOL.resolve()),
                 base_protocol_sha256=sha256(BASE_PROTOCOL),
                 identity_verification='exact resolved local model snapshot; metadata SHA256; frozen weight size/mtime_ns; runtime versions; weight bytes not rehashed')
    versions = {}
    for distribution in ('torch','transformers','tokenizers','safetensors','huggingface-hub',
                         'qwen-vl-utils','Pillow','numpy'):
        versions[distribution] = importlib.metadata.version(distribution)
    value['runtime_versions'] = versions
    return value


def _package_root(name):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f'Required dependency package is not installed: {name}')
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def dependency_paths():
    """Return existing dependency Paths, sorted and deduplicated.

    Static roots cover lazy imports before model construction. Already loaded
    source modules add their actual origin files, so post-load callers can also
    audit dynamic modules. This is intentionally a conservative superset rather
    than an assertion that every listed source executes for every arm.
    """
    paths = {Path(__file__).resolve(), BASE_PROTOCOL.resolve()}
    from scripts.paired_pruning.runtime import source_paths
    paths.update(source_paths())
    # Full local implementation families, including direct public selectors
    # outside model/baselines and historical metric wrappers.
    for relative in ('model','scripts/paired_pruning','scripts/idea_sweep',
                     'scripts/context_substitution','scripts/student_transfer',
                     'scripts/student_broad','scripts/discovery',
                     'VLMEvalKit/vlmeval/vlm/qwen3_vl','VLMEvalKit/vlmeval/smp'):
        root = QWEN/relative
        if not root.is_dir(): raise FileNotFoundError(root)
        paths.update(root.rglob('*.py'))
    for relative in ('VLMEvalKit/vlmeval/config.py','VLMEvalKit/vlmeval/vlm/base.py',
                     'VLMEvalKit/vlmeval/vlm/__init__.py',
                     'scripts/multistream_oracle/oracle.py'):
        path = QWEN/relative
        if not path.is_file(): raise FileNotFoundError(path)
        paths.add(path)
    # Metrics execute these files by AST rather than importing their modules.
    from scripts.student_transfer.metrics import METRIC_SOURCES as transfer_sources
    from scripts.student_broad.metrics import METRIC_SOURCES as broad_sources
    paths.update(transfer_sources.values()); paths.update(broad_sources.values())

    transformers = _package_root('transformers')
    required = ('modeling_utils.py','modeling_outputs.py','modeling_rope_utils.py',
                'modeling_attn_mask_utils.py','cache_utils.py','masking_utils.py',
                'processing_utils.py','feature_extraction_utils.py',
                'image_processing_base.py','image_processing_utils.py',
                'image_processing_utils_fast.py','image_utils.py','image_transforms.py',
                'tokenization_utils.py','tokenization_utils_base.py','tokenization_utils_fast.py',
                'configuration_utils.py','pytorch_utils.py','activations.py','__init__.py')
    for relative in required:
        path = transformers/relative
        if not path.is_file(): raise FileNotFoundError(path)
        paths.add(path)
    for relative in ('models/qwen3_vl','models/qwen2','models/auto','generation',
                     'integrations','utils'):
        root = transformers/relative
        if not root.is_dir(): raise FileNotFoundError(root)
        paths.update(root.rglob('*.py'))
    # qwen_vl_utils controls smart resizing and raster construction; hub source
    # controls exact local snapshot resolution. These are modest source trees.
    for name in ('qwen_vl_utils','huggingface_hub','tokenizers'):
        paths.update(_package_root(name).rglob('*.py'))

    roots = ('transformers','qwen_vl_utils','huggingface_hub','tokenizers',
             'vlmeval','model','scripts')
    for name, module in tuple(sys.modules.items()):
        if not any(name == root or name.startswith(root+'.') for root in roots): continue
        source = getattr(module, '__file__', None)
        if source and Path(source).suffix == '.py' and Path(source).is_file():
            paths.add(Path(source))
    paths = {Path(path).resolve() for path in paths}
    missing = [str(path) for path in paths if not path.is_file()]
    if missing: raise FileNotFoundError(f'Inference dependency sources missing: {missing}')
    return sorted(paths)
