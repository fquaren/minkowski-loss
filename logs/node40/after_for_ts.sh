#!/bin/bash
# Two-statistics re-evals (EXPERIMENTS G4, researcher 2026-12-01): when this GPU's current work ends, run
# `tab_evals.py 0 1 _ts` on it (jobs claimed by mkdir, so all GPUs share one list).  Usage: after_for_ts.sh <gpu>
G=$1
cd /work/fquareng/ch2/minkowski-loss
F=/work/fquareng/ch2/minkowski-loss/.claude/worktrees/fm-r4/logs/fm_bracket/queue_node40_gpu$G.log
echo "=== gpu $G waiting $(date)"
if [ "$G" = 1 ]; then
  until ls logs/node40/tab_eta_*.log >/dev/null 2>&1 && grep -q TAB_EVALS_DONE $(ls -t logs/node40/tab_eta_*.log | head -1); do sleep 600; done
else
  until grep -q FM_BRACKET_QUEUE_DONE $F; do sleep 600; done
fi
sleep 120
echo "=== gpu $G launching $(date)"
until L=$(scripts/hpc/node40_run.sh $G ts$G logs/tab/tab_evals.py 0 1 _ts); do echo "refused: $L; retry in 10 min"; sleep 600; done
echo "log $L"
