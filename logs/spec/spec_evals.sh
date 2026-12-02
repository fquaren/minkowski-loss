#!/bin/bash
# Spectra in the spectral loss's own space (log1p, Hann; rapsd_loghann_* in the arrays) next to the mm/h ones, on the
# random validation set, for the spectral rows and two references per model (researcher, 2026-12-02: "queue this
# after"). Runs on node32 after the two-statistics re-evals (waits for the after_followup_ts.sh waiter, PID 996433).
# U-Net rows as in the main table; FM rows with 2 members (the spectra use one member; the other scores in this
# directory are not comparable with the main table). Output: eval_results/extremes/v4adv_valsub_spec/<tag>.
#   setsid nohup bash logs/spec/spec_evals.sh > logs/spec/spec_evals.log 2>&1 &
cd /work/fquareng/ch2/minkowski-loss/.claude/worktrees/fm-r4
E=/work/fquareng/.micromamba/envs/dl-stable
W=/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion
R=/work/fquareng/ch2/minkowski-loss/.claude/worktrees/rtx6000-node-detection-750d7c
FMR=$PWD/runs/sr_fm_minkowski
OUT=$W/eval_results/extremes/v4adv_valsub_spec
BB_FULL=$W/runs/sr_analytical/UNet_Ana_20261021_211732/unet_latest.pth
BB_CUT=$R/runs/sr_analytical/UNet_Ana_20261105_142458/unet_latest.pth
CFG_FULL=$W/configs/config_v4_adv_fm_evalsub.yaml
CFG_CUT=$PWD/logs/tab/configs/config_v4_adv_fm_evalsub_cut.yaml
P="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-9e0aab27-00b0-8d7e-df63-922075bf41b4 LD_LIBRARY_PATH=$E/lib
   OMP_NUM_THREADS=1 PYTHONPATH=$PWD taskset -c 4-11 $E/bin/python -u"

echo "=== waiting for PID 996433 (node32 two-statistics re-evals) $(date)"
while kill -0 996433 2>/dev/null; do sleep 300; done
echo "=== launching, code $(git rev-parse --short HEAD) $(date)"

ev() {   # tag, then eval_extremes arguments
  local tag=$1; shift
  [ -f $OUT/$tag/extremes_summary.yaml ] && { echo "exists, skipping $tag"; return; }
  echo "=== $tag $(date)"
  $P scripts/evaluate/eval_extremes.py "$@" --split val --pot_threshold 50.1 --tag $tag --output_dir $OUT 2>&1 \
    | grep -v -i warn | tail -2 || echo "EVAL FAILED $tag"
}

for row in "spectralhann0.051_s42 UNet_Ana_20261121_150629 UNet_Ana_20261121_224857" \
           "mse_s42 UNet_Ana_20261105_150530 UNet_Ana_20261105_142458" \
           "mink_s42 UNet_Ana_20261105_150601 UNet_Ana_20261105_150429"; do
  set -- $row
  ev ${1}_full $CFG_FULL --model backbone --checkpoint $R/runs/sr_analytical/$2/unet_latest.pth
  ev ${1}_cut $CFG_FULL --model backbone --checkpoint $R/runs/sr_analytical/$3/unet_latest.pth
done
for row in "fm_g3_spectralhann_s42 $FMR/FMg3_spectralhann_full_s42_20261130_130320 $FMR/FMg3_spectralhann_cut_s42_20261127_024859" \
           "fm_ctl_s42 $W/runs/sr_fm_minkowski/FMenergyctl_v4adv_20261030_141741 $FMR/FMr4_ctl_cut_s42_20261120_090336" \
           "fm_minktr_s42 $FMR/FMtr_minktr_full_s42_20261124_122914 $FMR/FMtr_minktr_cut_s42_20261125_005311"; do
  set -- $row
  ev ${1}_full $CFG_FULL --model fm --fm_checkpoint $2/fm_mink_latest.pth --backbone $BB_FULL --ensemble 2
  ev ${1}_cut $CFG_CUT --model fm --fm_checkpoint $3/fm_mink_latest.pth --backbone $BB_CUT --ensemble 2
done
echo "=== SPEC_EVALS_DONE $(date)"
