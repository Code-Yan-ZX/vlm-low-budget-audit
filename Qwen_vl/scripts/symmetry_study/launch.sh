#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
py="${PY:-$HOME/miniconda3/envs/qwen3vl_clean/bin/python}"
src=Qwen_vl/scripts/symmetry_study
run="Qwen_vl/outputs/symmetry_study/$2"
test ! -e "$run"
"$py" "$src/$1.py" freeze "$run"
python3 Qwen_vl/scripts/research_relay/relay.py "$run" --expected "$3" --claude --poll 15 > "$run/observer.log" 2>&1 &
observer=$!
trap 'kill "$observer" 2>/dev/null || true' EXIT
( timeout 2400 "$py" -u "$src/$1.py" infer "$run" && "$py" "$src/$1.py" score "$run" ) > "$run/gpu.log" 2>&1 || { tail -18 "$run/gpu.log"; exit 1; }
wait "$observer" || { tail "$run/observer.log"; exit 2; }
trap - EXIT
cat "Qwen_vl/outputs/research_relay/symmetry_study/$2/status.json"
