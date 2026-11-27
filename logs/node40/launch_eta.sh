#!/bin/bash
# G2 eta-learning baseline (DECISIONS §51), launched 2026-11-27 (researcher: queue on node40). Five U-Net cells, seed 42,
# weight 1.9e-6 (parity, logs/eta_audit/weights.json), 25 epochs from the arm's MSE checkpoint (INIT_CHECKPOINT, their
# ERM pre-training), pool = full list in both arms, subpool 16384, refresh 500 (code defaults), tau 0.975, q0 0.95:
#   GPU 0: eta_xi0.2_cut (main cut row), then eta_xi0.1_cut
#   GPU 1: eta_gpd_full (main full row), then eta_xi0.3_cut, then eta_oracle_cut (empirical full-list nu0; leaks)
# GPUs 2-3 run FM bracket units (fm-r4 run_fm_bracket_queue.sh). node40 limits: GPUs 0-3, CPUs 0-5.
set -euo pipefail
cd /work/fquareng/ch2/minkowski-loss
[ "$(hostname -s)" = node40 ] || { echo "not node40"; exit 1; }
META=/home/fquareng/work/data/extremes/OPERA/patches_v4_adv/meta
RW=/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/runs/sr_analytical
INIT_CUT=$RW/UNet_Ana_20261105_142458/unet_latest.pth     # r4_mse_cut_s42
INIT_FULL=$RW/UNet_Ana_20261105_150530/unet_latest.pth    # r4_mse_full_s42
COMMON="ETA_POOL_METADATA_FILE=$META/full_train.txt MINKOWSKI_WARMUP_EPOCHS=0 NUM_WORKERS=2"
CUTGPD="ETA_REFERENCE=gpd ETA_TRUNCATE_AT=50.1 INIT_CHECKPOINT=$INIT_CUT"
W=1.9e-6

chain() {   # gpu "label|arm|extra" ...
  local g=$1; shift
  for c in "$@"; do
    IFS='|' read -r lab arm extra <<< "$c"
    env R4_LOSS=eta R4_EXTRA="$COMMON $extra" bash scripts/hpc/node40_r4_cell.sh $g $lab $arm $W 42 1,1,1 50.1 \
      > logs/node40/cell_$lab.log 2>&1 < /dev/null
    echo "=== $(date) cell $lab exit $? : $(tail -1 logs/node40/cell_$lab.log)"
  done
  echo "=== ROUND_DONE gpu $g $(date)"
}
export -f chain; export COMMON CUTGPD W META INIT_CUT INIT_FULL
setsid nohup taskset -c 0-5 bash -c 'chain 0 "eta_xi0.2_cut_s42|cut|$CUTGPD ETA_GPD_XI_MAX=0.2" \
  "eta_xi0.1_cut_s42|cut|$CUTGPD ETA_GPD_XI_MAX=0.1"' > logs/node40/round_eta_gpu0.log 2>&1 < /dev/null &
echo "gpu 0 round pid $!"
sleep 40   # run dirs are named by the start second
setsid nohup taskset -c 0-5 bash -c 'chain 1 "eta_gpd_full_s42|full|ETA_REFERENCE=gpd INIT_CHECKPOINT=$INIT_FULL" \
  "eta_xi0.3_cut_s42|cut|$CUTGPD ETA_GPD_XI_MAX=0.3" \
  "eta_oracle_cut_s42|cut|ETA_REFERENCE=empirical INIT_CHECKPOINT=$INIT_CUT"' > logs/node40/round_eta_gpu1.log 2>&1 < /dev/null &
echo "gpu 1 round pid $!"
