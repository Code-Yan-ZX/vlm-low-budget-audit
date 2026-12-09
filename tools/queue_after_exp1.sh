#!/usr/bin/env bash
# Serial GPU queue: after experiment 1 (qwen3 anchors) releases the A40, score it,
# then run experiment 2 (ScreenSpot-Pro phase sweep) and refresh canonical tables
# and figures. Detached launch:  nohup setsid tools/queue_after_exp1.sh >> /tmp/q3_queue.log 2>&1 &
set -uo pipefail
REPO=/media/disk2/YZX/research/vlm-low-budget-audit
R1=$REPO/Qwen_vl/outputs/qwen3_three_domain_anchor/run_20261209
R2=$REPO/Qwen_vl/outputs/screenspot_phase/run_20261209
QPY=/home/dell/miniconda3/envs/qwen3vl_clean/bin/python
KPY=/media/disk2/YZX/research/envs/hawk_cvpr2026/bin/python

echo "[queue] waiting for exp1 ..."
while true; do
  st=$("$QPY" -c "import json;print(json.load(open('$R1/status.json'))['stage'])" 2>/dev/null || echo pending)
  [ "$st" = complete ] || [ "$st" = qa_deadline ] && break
  sleep 180
done
echo "[queue] exp1 stage=$st; scoring"
( cd "$REPO/Qwen_vl" && "$KPY" -m scripts.qwen3_three_domain_anchor.report ) \
  && ( cd "$REPO" && python3 tools/aggregate_qwen3_anchor.py ) \
  || echo "[queue] exp1 aggregation failed"

echo "[queue] waiting for ScreenSpot-Pro data (1614 files at pinned revision)"
while true; do
  n=$(find /media/disk2/YZX/LMUData/ScreenSpot-Pro \( -name "*.json" -o -name "*.png" -o -name "*.jpg" \) 2>/dev/null | wc -l)
  grep -q "^done " /tmp/screenspot_dl3.log 2>/dev/null && break
  [ "$n" -ge 940 ] && break
  echo "[queue] data at $n files"; sleep 120
done
[ -f "$R2/panel.json" ] || ( cd "$REPO/Qwen_vl" && "$QPY" -m scripts.screenspot_phase.prepare )

echo "[queue] running exp2 sweep"
( cd "$REPO/Qwen_vl" && "$QPY" -m scripts.screenspot_phase.worker ) \
  || echo "[queue] exp2 worker exited non-zero (partial?)"
( cd "$REPO" && python3 tools/aggregate_screenspot_phase.py ) \
  || echo "[queue] exp2 aggregation failed"
( cd "$REPO" && python3 scripts/plot_paper_figures.py ) || echo "[queue] figures failed"
echo "[queue] all done"
