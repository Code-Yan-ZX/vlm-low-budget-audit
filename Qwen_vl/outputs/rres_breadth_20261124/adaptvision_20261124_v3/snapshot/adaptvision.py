"""Run the pinned AdaptVision author evaluation loop on single-image requests.

The author loop owns prompt construction, generation settings, resize, tool
parsing, cropping and retries. This wrapper supplies the local image request
and records wall time and vLLM outputs. It isolates the image-specific methods
from upstream lmms-eval, Accelerator and video dependencies.
"""

import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace
from typing import List, Union


UPSTREAM_REVISION = '1b53728f745396693903fde5a6e4b98c149448ea'
UPSTREAM_EVAL_SHA256 = '266970405602cf212c397929deb62c95ae1566b1cea08099a37a25b8cd6b0ddb'
MODEL_REVISION = 'f3a98cbc25f67d4050bd7b31855b8e93cc5c5c03'
AUTHOR_CONSTANTS = {
    'IMAGE_CROP_SYSTEM_PROMPT', 'IMAGE_CROP_TOOL_CALL_MULTI_TRUN_PROMPT',
    'ERROR_INFO_MULTI_TURN_PROMPT', 'TOOL_CALL_PATTERN',
}
AUTHOR_HELPERS = {
    'check_bbox_format', 'parse_tool_call_json', 'get_bbox_from_response',
    'crop_image_by_bbox', 'prepare_bbox_tool_call_inputs',
}
AUTHOR_METHODS = {'make_conversation', 'encode_image', 'flatten', 'generate_until'}
ARMS = ('adaptvision_official', 'adaptvision_low_no_tool', 'adaptvision_full_no_tool')


def _load_author_loop(source, namespace):
    source = Path(source)
    body = source.read_bytes()
    if hashlib.sha256(body).hexdigest() != UPSTREAM_EVAL_SHA256:
        raise ValueError(f'AdaptVision author evaluator SHA-256 mismatch for {source}')
    tree = ast.parse(body, filename=str(source))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in AUTHOR_CONSTANTS for target in node.targets
        ):
            selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in AUTHOR_HELPERS:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == 'VLLM_AdaptVision':
            selected.extend(
                method for method in node.body
                if isinstance(method, ast.FunctionDef) and method.name in AUTHOR_METHODS
            )
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(source), 'exec'), namespace)
    if not (AUTHOR_CONSTANTS | AUTHOR_HELPERS | AUTHOR_METHODS).issubset(namespace):
        raise ValueError('Author image inference definitions are incomplete')
    return namespace


class _RoundCapture:
    def __init__(self, runtime, image_token_id):
        self.runtime = runtime
        self.image_token_id = image_token_id
        self.rounds = []

    def generate(self, *, prompts, sampling_params, use_tqdm):
        if len(prompts) != 1:
            raise ValueError('AdaptVision single-image adapter expects one request per round')
        # original_image belongs to the tool loop and is not a vLLM TokensPrompt field.
        prompt = prompts[0]
        images = prompt['multi_modal_data']['image']
        inputs = {'prompt_token_ids': prompt['prompt_token_ids'], 'multi_modal_data': {'image': images}}
        started = time.perf_counter()
        output = self.runtime.generate([inputs], sampling_params=sampling_params, use_tqdm=use_tqdm)
        candidate = output[0].outputs[0]
        prompt_ids = output[0].prompt_token_ids or ()
        self.rounds.append({
            'elapsed_ms': (time.perf_counter() - started) * 1000.0,
            'image_sizes': [list(image.size) for image in images],
            'visual_prompt_token_count': sum(token == self.image_token_id for token in prompt_ids),
            'prompt_tokens': len(prompt_ids),
            'generated_ids': list(candidate.token_ids),
            'finish_reason': candidate.finish_reason,
            'text': candidate.text,
        })
        return output


def strip_boxed(answer):
    """Unwrap an entirely boxed answer while leaving ordinary text untouched."""
    value = answer.strip()
    if value.startswith('$') and value.endswith('$'):
        value = value[1:-1].strip()
    elif value.startswith(r'\(') and value.endswith(r'\)'):
        value = value[2:-2].strip()
    unwrapped = value
    for command in (r'\boxed{', r'\text{'):
        if not unwrapped.startswith(command):
            break
        depth = 1
        for index in range(len(command), len(unwrapped)):
            if unwrapped[index] == '{':
                depth += 1
            elif unwrapped[index] == '}':
                depth -= 1
            if depth == 0:
                if index == len(unwrapped) - 1:
                    unwrapped = unwrapped[len(command):index].strip()
                break
    return unwrapped if unwrapped != value else answer


class AdaptVision:
    """Single A40 vLLM evaluator with the public AdaptVision-7B checkpoint."""

    def __init__(self, model_path, author_script, gpu_memory_utilization=0.7):
        import torch
        import vllm
        from loguru import logger
        from PIL import Image
        from qwen_vl_utils import smart_resize
        from tqdm import tqdm
        from transformers import AutoTokenizer

        self.image = Image
        self.functions = _load_author_loop(author_script, {
            'torch': torch, 'vllm': vllm, 'eval_logger': logger, 'Image': Image, 'smart_resize': smart_resize,
            'tqdm': tqdm, 'List': List, 'Union': Union, 'ThreadPoolExecutor': ThreadPoolExecutor,
            'deepcopy': deepcopy, 'json': json, 'os': os, 're': re, 'lru_cache': lru_cache,
        })
        model = str(Path(model_path).resolve(strict=True))
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.capture = _RoundCapture(vllm.LLM(
            model=model, tensor_parallel_size=1, gpu_memory_utilization=gpu_memory_utilization,
            max_num_batched_tokens=32768, enable_prefix_caching=False, max_model_len=32768,
            limit_mm_per_prompt={'image': 32},
        ), self.tokenizer.convert_tokens_to_ids('<|image_pad|>'))

    def answer(self, image_path, prompt, arm='adaptvision_official'):
        if arm not in ARMS or not prompt.strip():
            raise ValueError('Expected an AdaptVision arm and nonempty question')
        started = time.perf_counter()
        with self.image.open(image_path) as image:
            rgb = image.convert('RGB')
        adaptive = arm == 'adaptvision_official'
        harness = SimpleNamespace(
            tokenizer=self.tokenizer, inference_engine=self.capture, rank=1, batch_size_per_gpu=1,
            prompt='tool_call' if adaptive else 'raw_prompt', downsample_image=arm != 'adaptvision_full_no_tool',
            ds_factor=2, max_generation_round=2 if adaptive else 1, max_images=32, save_path=None,
            task_dict={'local': {'eval': [rgb]}}, bbox_cache={}, image_cache={},
        )
        for method in AUTHOR_METHODS - {'generate_until'}:
            setattr(harness, method, self.functions[method].__get__(harness))
        instance = SimpleNamespace(arguments=(prompt, {'temperature': 0, 'top_p': .95},
                                               lambda row: [row], 0, 'local', 'eval'))
        self.capture.rounds.clear()
        raw_response, = self.functions['generate_until'](harness, [instance])
        final_answers = re.findall(r'<answer>(.*?)</answer>', raw_response, re.DOTALL)
        answer_text = final_answers[-1].strip() if final_answers else ''
        response = strip_boxed(answer_text)
        return {
            'arm': arm, 'raw_response': raw_response, 'response': response,
            'elapsed_ms': (time.perf_counter() - started) * 1000.0,
            'answer_text_before_boxed_strip': answer_text,
            'answer_tag_found': bool(final_answers), 'rounds': list(self.capture.rounds),
            'tool_call_requested': '<tool_call>' in raw_response,
            'provenance': 'AdaptVision author generation loop on local vLLM single-image harness',
        }
