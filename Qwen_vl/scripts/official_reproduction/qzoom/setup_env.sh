#!/usr/bin/env bash
# Eval-only, independently installed packages. Does not edit the source interpreter.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/../../../.." && pwd)"
ENV_DIR="${QZOOM_ENV_DIR:-/media/disk2/YZX/research/envs/qzoom_repro}"
SETUP_DIR="${QZOOM_SETUP_DIR:-/media/disk2/YZX/research/envs/qzoom_repro_setup}"
SOURCE_PYTHON="${QZOOM_SOURCE_PYTHON:-/home/dell/miniconda3/envs/qwen3vl_clean/bin/python}"
mkdir -p "${SETUP_DIR}/cache" "${SETUP_DIR}/tmp" "${SETUP_DIR}/wheels"
export PIP_CACHE_DIR="${SETUP_DIR}/cache"
export TMPDIR="${SETUP_DIR}/tmp"
export PYTHONDONTWRITEBYTECODE=1
if [ ! -x "${ENV_DIR}/bin/python" ]; then
  "${SOURCE_PYTHON}" -m venv --copies "${ENV_DIR}"
fi
"${ENV_DIR}/bin/python" -m pip install -r "${REPO_DIR}/Qwen_vl/scripts/official_reproduction/qzoom/requirements-eval.txt"
WHEEL="flash_attn-2.7.3+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
if [ ! -f "${SETUP_DIR}/wheels/${WHEEL}" ]; then
  curl -fL --retry 2 --connect-timeout 30 \
    -o "${SETUP_DIR}/wheels/${WHEEL}" \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/${WHEEL}"
fi
"${ENV_DIR}/bin/python" -m pip install "${SETUP_DIR}/wheels/${WHEEL}"
