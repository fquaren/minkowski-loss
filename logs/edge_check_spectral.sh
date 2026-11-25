#!/bin/bash
# Patch-edge check for the windowed-spectral bracket: dump all 1,024 val_extremes1024 patches
# for spectral_hann {0.51, 0.17, 0.051} x {full, cut} plus MSE / Minkowski references.
set -eo pipefail   # no -u: env.sh reads PROJECT_ROOT unset
cd /work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion
source scripts/hpc/env.sh
R=$PWD/runs/sr_analytical
m=()
add() { m+=(--model "$1|backbone|$R/$2/unet_latest.pth|"); }
add "MSE full"        UNet_Ana_20261105_150530
add "MSE cut"         UNet_Ana_20261105_142458
add "Mink full"       UNet_Ana_20261105_150601
add "Mink cut"        UNet_Ana_20261105_150429
add "hann0.51 full"   UNet_Ana_20261118_151446
add "hann0.51 cut"    UNet_Ana_20261120_004443
add "hann0.17 full"   UNet_Ana_20261121_132752
add "hann0.17 cut"    UNet_Ana_20261121_132823
add "hann0.051 full"  UNet_Ana_20261121_150629
add "hann0.051 cut"   UNet_Ana_20261121_224857
micromamba run -n dl-stable env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-9e0aab27-00b0-8d7e-df63-922075bf41b4 \
  python3 -u scripts/evaluate/dump_fields.py configs/config_v4_adv_fm_evalext.yaml "${m[@]}" \
  --split val --indices $(seq 0 1023) --output eval_results/fields/v4adv_valext_all_spectral_edge.npz
echo "=== EDGE_DUMP_DONE $(date)"
