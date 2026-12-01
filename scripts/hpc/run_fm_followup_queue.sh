#!/bin/bash
# FM follow-up work after the bracket queue (EXPERIMENTS G3/G4, researcher 2026-12-01), node32, in this order:
#   1. gamed rows: evaluate the parity-weight checkpoint at abort (researcher: "parity-weight checkpoint at abort"),
#      tags fm_areatr_<arm>_s42 / fm_g3_fsstr_<arm>_s42; GAMED.txt in the eval dir once the bracket queue has
#      written GAMED_AT_ALL_WEIGHTS for that unit (the full-arm w/10 runs may still be going on node40).
#   2. FM clean + QM, both arms: histograms on the U-Net QM subsets fit_{full,cut}.txt (M = 1), fit, evals with
#      --qm on every member, tags fm_clean_qm_<arm>.
#   3. pixeltwtr cut seeds 43, 44 (G3 rule: seeds for a rival outside the control's seed spread), w 30, as s42.
# Resumable: finished labels in logs/fm_followup/done.txt; evals skip what exists.
#   WAIT_PID=<bracket queue pid> setsid nohup bash scripts/hpc/run_fm_followup_queue.sh >> logs/fm_followup/queue.log 2>&1 < /dev/null &
source "$(dirname "$0")/fm_g3_common.sh"
LB=$PWD/logs/fm_followup; mkdir -p $LB/configs $LB/qm
DONE=$LB/done.txt; touch $DONE
BDONE=$PWD/logs/fm_bracket/done.txt
TRUNC="MINKOWSKI_MAX_THRESHOLD=50.1"
Q=$R/logs/node40/qm                     # U-Net QM fit subsets
FMR=runs/sr_fm_minkowski
echo "=== FM follow-up queue on $(hostname -s), code $(git rev-parse --short HEAD) $(git status --short src | wc -l) uncommitted in src, $(date)"
if [ -n "${WAIT_PID:-}" ]; then
  while kill -0 $WAIT_PID 2>/dev/null; do sleep 300; done
  echo "=== pid $WAIT_PID exited $(date)"
fi

ev_tab() {   # tag ckpt backbone arm [extra eval args]
  local tag=$1 ck=$2 bb=$3 arm=$4; shift 4
  for sub in ext sub; do
    local out=$OUTE/v4adv_val${sub}_tab
    [ -f $out/$tag/extremes_summary.yaml ] && { echo "exists, skipping eval $tag $sub"; continue; }
    local cfg=$W/configs/config_v4_adv_fm_eval$sub.yaml; [ $arm = cut ] && cfg=$PWD/logs/tab/configs/config_v4_adv_fm_eval${sub}_cut.yaml
    $P scripts/evaluate/eval_extremes.py $cfg --model fm --fm_checkpoint $ck --backbone $bb --ensemble 16 \
      --split val --pot_threshold 50.1 --tag $tag --output_dir $out "$@" 2>&1 | grep -v Warn | tail -2
    [ -f $out/$tag/extremes_summary.yaml ] || echo "EVAL FAILED $tag $sub"
  done
}

# 1. gamed rows at parity: unit run_dir tag arm
GAMED=("areatr_cut_s42 FMtr_areatr_cut_s42_20261127_123030 fm_areatr_cut_s42 cut"
       "fsstr_cut_s42 FMg3_fsstr_cut_s42_20261127_123120 fm_g3_fsstr_cut_s42 cut"
       "areatr_full_s42 FMtr_areatr_full_s42_20261130_033032 fm_areatr_full_s42 full"
       "fsstr_full_s42 FMg3_fsstr_full_s42_20261201_001924 fm_g3_fsstr_full_s42 full")
for g in "${GAMED[@]}"; do
  read unit rd tag arm <<< "$g"
  bb=$BB_FULL; [ $arm = cut ] && bb=$BB_CUT
  echo "=== gamed-row eval $tag ($rd, parity weight, checkpoint at abort) $(date)"
  ev_tab $tag $PWD/$FMR/$rd/fm_mink_latest.pth $bb $arm
  line=$(grep "^$unit GAMED_AT_ALL_WEIGHTS" $BDONE | tail -1)
  for sub in ext sub; do
    d=$OUTE/v4adv_val${sub}_tab/$tag
    if [ -n "$line" ] && [ -d $d ]; then
      { echo "$line"; echo "evaluated: parity-weight checkpoint at abort, $rd"; grep "^${unit}\(_rerun\)\? ABORT" $BDONE; } > $d/GAMED.txt
    fi
  done
  [ -z "$line" ] && echo "NOT YET GAMED in $BDONE (bracket still running?): $unit, no GAMED.txt written"
done

# 2. FM clean + QM
for arm in full cut; do
  grep -q "^qm_$arm " $DONE && { echo "done already: qm_$arm"; continue; }
  if [ $arm = full ]; then ck=$FMB_FULL bb=$BB_FULL base=$W/configs/config_v4_adv_fm_evalext.yaml
  else ck=$(cat $L4/fmb_cut.txt) bb=$BB_CUT base=$PWD/logs/tab/configs/config_v4_adv_fm_evalext_cut.yaml; fi
  cfg=$LB/configs/qm_fit_$arm.yaml
  $E/bin/python -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); c['TRAIN_METADATA_FILE']=sys.argv[2]; yaml.safe_dump(c, open(sys.argv[3],'w'), sort_keys=False)" \
    $base $Q/fit_$arm.txt $cfg
  echo "=== QM histograms $arm: FM clean $ck, $(wc -l < $Q/fit_$arm.txt) train patches, M = 1 $(date)"
  $P scripts/evaluate/eval_extremes.py $cfg --model fm --fm_checkpoint $ck --backbone $bb --ensemble 1 --split train \
    --pot_threshold 50.1 --tag fm_clean_qmfit_$arm --output_dir $LB/qm/fit_eval_$arm --qm_hist $LB/qm/hist_$arm.npz \
    2>&1 | grep -v Warn | tail -2
  [ -f $LB/qm/hist_$arm.npz ] || { echo "QM HISTOGRAMS FAILED $arm"; continue; }
  $E/bin/python scripts/evaluate/quantile_map.py fit $LB/qm/hist_$arm.npz $LB/qm/qm_$arm.json || { echo "QM FIT FAILED $arm"; continue; }
  ev_tab fm_clean_qm_$arm $ck $bb $arm --qm $LB/qm/qm_$arm.json
  echo "qm_$arm $LB/qm/qm_$arm.json" >> $DONE
done

# 3. pixeltwtr cut seeds
W_TW=$(awk '$1=="pixeltwtr" {print $2}' $PWD/logs/fm_g3tr/weights.txt)
for seed in 43 44; do
  lab=pixeltwtr_cut_s$seed name=FMg3_pixeltwtr_cut_s$seed
  grep -q "^$lab " $DONE && { echo "done already: $lab"; continue; }
  cfg=$LB/configs/$lab.yaml log=$LB/ft_$lab.log
  mkcfg $cfg pixel_tw $W_TW 1,1,1 quantile_mass $META/full_train_cut50.1.txt $BB_CUT $(cat $L4/sigma_cut.txt) $name $TRUNC
  echo "=== fine-tune $lab: mode pixel_tw, w $W_TW, cut list, seed $seed, $(grep -E '^REWARD_VAL_BATCHES' $cfg) $(date)"
  $P scripts/train/train_fm_minkowski.py $cfg --fm_checkpoint $(cat $L4/fmb_cut.txt) --backbone $BB_CUT --seed $seed \
    > $log 2>&1 || { echo "FINETUNE FAILED $lab"; continue; }
  grep -aE "sigma_r|reward mode=|reward grid|pixel_tw reward|guard baseline" $log | head -5
  grep -q "config FM_RESIDUAL_SCALE" $log || { echo "SIGMA NOT FROM CONFIG, NOT EVALUATED $lab"; continue; }
  grep -q "$TRUNC" $log || { echo "GRID NOT TRUNCATED, NOT EVALUATED $lab"; continue; }
  rd=$(ls -td $FMR/${name}_* | head -1); ep=$(grep -ac "Epoch [0-9]* |" $log)
  if grep -aq "ABORT: reward hacking" $log; then
    echo "$lab ABORT $rd $W_TW epochs=$ep $(grep -aoE 'ABORT: reward hacking detected -- [^(]*' $log | head -1 | cut -d- -f3-)" | tee -a $DONE
    continue
  fi
  echo "$lab $rd $W_TW epochs=$ep" >> $DONE
  ev_tab fm_g3_pixeltwtr_cut_s$seed $PWD/$rd/fm_mink_latest.pth $BB_CUT cut
  echo "=== $lab done $(date)"
done
echo "=== FM_FOLLOWUP_QUEUE_DONE $(date)"
