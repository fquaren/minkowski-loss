#!/bin/bash
# node40 GPU 1 (EXPERIMENTS G2, researcher 2026-12-01): when the eta round on GPU 1 ends (eta_oracle is its last cell),
# run the main-table evals that are still missing (tab_evals.py as one shard: eta rows incl. oracle; existing ones skip).
cd /work/fquareng/ch2/minkowski-loss
echo "=== waiting for ROUND_DONE gpu 1 $(date)"
until grep -q "ROUND_DONE gpu 1" logs/node40/round_eta_gpu1.log; do sleep 300; done
sleep 120   # let the cell's last process release the GPU lock
echo "=== launching tab_evals $(date)"
until L=$(scripts/hpc/node40_run.sh 1 tab_eta logs/tab/tab_evals.py 0 1); do echo "launch refused: $L; retry in 10 min"; sleep 600; done
echo "log $L"
