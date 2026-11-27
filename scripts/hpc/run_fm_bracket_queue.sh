#!/bin/bash
# FM rival rows after the guard aborts (EXPERIMENTS G3, researcher 2026-11-26). Work units, in this order:
#   ctl:full  FM control s44 full (the 11-23 run was a 1-epoch guard abort, INVALID); evaluated into the _tab dirs.
#   <row>:<arm> per rival row and arm (seed 42), from the parity run's outcome in logs/fm_g3/done.txt / logs/fm_trunc/done.txt:
#      - finished                                 -> nothing to do
#      - ABORT with REWARD_VAL_BATCHES 20          -> rerun at parity (base config now has 100). The 20-batch
#        per-epoch check false-aborted pixel and spectralhann full on anisotropy (epoch-3 models 1.43 at 100 batches,
#        clean FM 1.44, bound 1.85) and pixel cut on peak ratio (epoch-8 model 0.98-1.08 at 100 batches, clean cut
#        0.89-0.96, bound 1.173): logs/guard_noise/aborted_*.json (revised 2026-11-27, was anisotropy only).
#      - ABORT at 100 batches (first run or rerun) -> descending bracket below parity, DECISIONS §16 / §45: w/3, then
#        w/10 only if w/3 aborts. Both abort -> recorded GAMED_AT_ALL_WEIGHTS.
#      pixel_tw and fss run on the grid truncated below 50.1 (rows pixeltwtr, fsstr; as §48), with their own parity
#      weights (logs/fm_g3tr/weights.txt): the untruncated pixel_tw weight 1/P(Y >= u) is inf above 50.1 on the cut
#      list, and pixeltw_cut_s42 trained to NaN (INVALID). These rows have no earlier parity run: it runs here first.
# Several hosts share the units (2026-11-27, researcher: FM units on node40 too). node32 waits for FM_TRUNC_QUEUE_DONE
# and takes units front to back; a node40 instance (NODE40_GPU=<2|3>, BRACKET_REVERSE=1) starts at once and takes them
# back to front. A unit is claimed by an atomic mkdir in logs/fm_bracket/claims/ just before its first fine-tune, so
# no two instances run the same unit; a unit whose parity run is not finished yet is skipped unclaimed.
# Evals: valext and valsub, 16 members, u = 50.1, fm_mink_latest.pth, into v4adv_val{ext,sub}_tab (main table);
# cut arm with the cut sigma_r. Guard-aborted runs are never evaluated. Resumable: finished labels in
# logs/fm_bracket/done.txt. Never edit this file while any instance runs (bash reads it as it goes).
source "$(dirname "$0")/fm_g3_common.sh"
LB=$PWD/logs/fm_bracket; mkdir -p $LB/configs $LB/claims
DONE=$LB/done.txt; touch $DONE
LT=$PWD/logs/fm_trunc
LG=$PWD/logs/fm_g3tr
TRUNC="MINKOWSKI_MAX_THRESHOLD=50.1"
ME=$(hostname -s)
if [ -n "${NODE40_GPU:-}" ]; then    # node40: GPUs 0-3 only, CPUs 0-5, nice 10 (node40_run.sh limits)
  [ "$ME" = node40 ] || { echo "NODE40_GPU set on $ME"; exit 1; }
  case $NODE40_GPU in
    0) U=GPU-65c61152-9058-a31d-fabc-a5959e64ed32 ;; 1) U=GPU-d37a33f4-2960-d6d2-c931-85654eb102b0 ;;
    2) U=GPU-9387ca5a-7372-7069-1cf9-8b59b721b62a ;; 3) U=GPU-f42e5605-a5c7-be28-d3b3-36afa0e2eaf9 ;;
    *) echo "GPU $NODE40_GPU not allowed"; exit 1 ;;
  esac
  ME=node40_gpu$NODE40_GPU
  P="env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$U nice -n 10 taskset -c 0-5 $E/bin/python -u"
  echo $$ > /tmp/fquareng_node40_gpu$NODE40_GPU.pid      # node40_run.sh refuses a GPU whose lock holder is alive
fi
echo "=== FM bracket queue on $ME, code $(git rev-parse --short HEAD) $(git status --short src | wc -l) uncommitted in src, $(date)"
if [ -z "${NODE40_GPU:-}" ]; then
  until grep -q "FM_TRUNC_QUEUE_DONE" $LT/queue.log; do sleep 300; done
  echo "=== trunc queue finished $(date)"
fi

claim() {   # unit -> 0 if this instance owns it (now or from an earlier start), 1 if another does
  if mkdir $LB/claims/$1 2>/dev/null; then echo "$ME $(date +%F_%T)" > $LB/claims/$1/owner; echo "claimed $1"; return 0; fi
  local o=$(cut -d' ' -f1 $LB/claims/$1/owner 2>/dev/null)
  [ "$o" = "$ME" ] && return 0
  echo "unit $1 claimed by ${o:-?}, skipped"; return 1
}

ev_tab() {   # tag ckpt backbone arm
  for sub in ext sub; do
    local out=$OUTE/v4adv_val${sub}_tab
    [ -f $out/$1/extremes_summary.yaml ] && { echo "exists, skipping eval $1 $sub"; continue; }
    local cfg=$W/configs/config_v4_adv_fm_eval$sub.yaml; [ $4 = cut ] && cfg=$PWD/logs/tab/configs/config_v4_adv_fm_eval${sub}_cut.yaml
    $P scripts/evaluate/eval_extremes.py $cfg --model fm --fm_checkpoint $2 --backbone $3 --ensemble 16 \
      --split val --pot_threshold 50.1 --tag $1 --output_dir $out 2>&1 | grep -v Warn | tail -2 || echo "EVAL FAILED $1 $sub"
  done
}

# run: lab name mode w cw form arm seed tag [KEY=VALUE ...]; returns 0 finished+evaluated, 1 guard abort, 2 failure
run() {
  local lab=$1 name=$2 mode=$3 w=$4 cw=$5 form=$6 arm=$7 seed=$8 tag=$9; shift 9
  local prev=$(grep "^$lab " $DONE | tail -1)
  if [ -n "$prev" ]; then echo "done already: $prev"; [[ $prev == *ABORT* ]] && return 1; return 0; fi
  local list=$META/full_train.txt bb=$BB_FULL fmb=$FMB_FULL sig=$SIG_FULL
  if [ $arm = cut ]; then
    list=$META/full_train_cut50.1.txt bb=$BB_CUT fmb=$(cat $L4/fmb_cut.txt) sig=$(cat $L4/sigma_cut.txt)
  fi
  local cfg=$LB/configs/$lab.yaml log=$LB/ft_$lab.log
  mkcfg $cfg $mode $w $cw $form $list $bb $sig $name "$@"
  echo "=== fine-tune $lab on $ME: mode $mode, form $form, w $w, channels $cw, $(basename $list), seed $seed, $(grep -E '^REWARD_VAL_BATCHES' $cfg) $(date)"
  $P scripts/train/train_fm_minkowski.py $cfg --fm_checkpoint $fmb --backbone $bb --seed $seed > $log 2>&1 \
    || { echo "FINETUNE FAILED $lab"; return 2; }
  grep -aE "sigma_r|reward mode=|reward grid|channel weights|guard baseline" $log | head -5
  grep -q "config FM_RESIDUAL_SCALE" $log || { echo "SIGMA NOT FROM CONFIG, NOT EVALUATED $lab"; return 2; }
  if [[ " $* " == *" $TRUNC "* ]]; then
    grep -q "$TRUNC" $log || { echo "GRID NOT TRUNCATED, NOT EVALUATED $lab"; return 2; }
  fi
  local rd=$(ls -td runs/sr_fm_minkowski/${name}_* | head -1)
  local ep=$(grep -ac "Epoch [0-9]* |" $log)
  if grep -aq "ABORT: reward hacking" $log; then
    echo "$lab ABORT $rd $w epochs=$ep $(grep -aoE 'ABORT: reward hacking detected -- [^(]*' $log | head -1 | cut -d- -f3-)" | tee -a $DONE
    return 1
  fi
  echo "$lab $rd $w epochs=$ep" >> $DONE
  ev_tab $tag $PWD/$rd/fm_mink_latest.pth $bb $arm
  echo "=== $lab done $(date)"
}

unit_ctl() {
  grep -q "^ctl_full_s44 " $DONE && { echo "done already: ctl_full_s44"; return; }
  claim ctl_full || return
  for sub in ext sub; do      # move the INVALID 1-epoch eval aside (kept, not deleted) so the new one can be written
    d=$OUTE/v4adv_val${sub}_tab/fm_ctl_s44_full
    [ -f $d/INVALID.txt ] && mv $d ${d}.INVALID_20261125 && echo "moved aside: $d"
  done
  if run ctl_full_s44 FMr4_ctl_full_s44 energy 0 1,1,1 quantile_mass full 44 fm_ctl_s44_full; then
    # tab_evals.py treats an R4 run as trained only when its run directory is listed in logs/fm_r4/done.txt
    line=$(grep "^ctl_full_s44 " $DONE | tail -1)
    grep -qF "$line" $L4/done.txt || echo "$line" >> $L4/done.txt
  fi
}

# spec: row mode channels form parity_done_list weights_file run_prefix tag_prefix [extra]
# parity_done_list "self": the parity run belongs to this queue (truncated pixel_tw / fss)
SPECS=("pixel pixel 1,1,1 quantile_mass $L/done.txt $L/weights.txt FMg3 fm_g3_pixel"
       "pixeltwtr pixel_tw 1,1,1 quantile_mass self $LG/weights.txt FMg3 fm_g3_pixeltwtr $TRUNC"
       "fsstr fss 1,1,1 quantile_mass self $LG/weights.txt FMg3 fm_g3_fsstr $TRUNC"
       "spectralhann spectral_hann 1,1,1 quantile_mass $L/done.txt $L/weights.txt FMg3 fm_g3_spectralhann"
       "areatr energy 1,0,0 quantile_mass_max $LT/done.txt $LT/weights.txt FMtr fm_areatr $TRUNC")

unit_row() {   # arm spec...
  local arm=$1; shift
  local row=$1 mode=$2 cw=$3 form=$4 pdone=$5 wfile=$6 pre=$7 tpre=$8 extra=${9:-}
  local plab=${row}_${arm}_s42
  local w=$(awk -v m="$row" '$1==m {print $2}' $wfile)
  [ -z "$w" ] && { echo "NO WEIGHT, SKIPPED $plab"; return; }
  if [ $pdone = self ]; then
    claim $plab || return
    run $plab ${pre}_$plab $mode $w $cw $form $arm 42 ${tpre}_${arm}_s42 $extra
    [ $? -ne 1 ] && return
  else
    local out=$(grep "^$plab " $pdone | tail -1)
    [ -z "$out" ] && { echo "PARITY RUN $plab NOT FOUND in $pdone, SKIPPED (unclaimed)"; return; }
    [[ $out == *INVALID* ]] && { echo "PARITY RUN $plab INVALID, SKIPPED: $out"; return; }
    [[ $out != *ABORT* ]] && { echo "parity run finished, nothing to do: $plab"; return; }
    claim $plab || return
    local pvb=$(grep -E '^REWARD_VAL_BATCHES' $(dirname $pdone)/configs/$plab.yaml | awk '{print $2}')
    if [ ${pvb:-20} -lt 100 ]; then
      echo "=== $plab aborted at $pvb val batches: rerun at parity"
      run ${plab}_rerun ${pre}_$plab $mode $w $cw $form $arm 42 ${tpre}_${arm}_s42 $extra
      [ $? -ne 1 ] && return
    fi
  fi
  local ok=0 div wb rc
  for div in 3 10; do
    wb=$($E/bin/python -c "print(f'{$w/$div:.2g}')")
    run ${row}_w${wb}_${arm}_s42 ${pre}_${row}_w${wb}_${arm}_s42 $mode $wb $cw $form $arm 42 \
      ${tpre}_w${wb}_${arm}_s42 $extra
    rc=$?; [ $rc -eq 0 ] && { ok=1; break; }; [ $rc -eq 2 ] && { ok=2; break; }
  done
  [ $ok -eq 0 ] && echo "$plab GAMED_AT_ALL_WEIGHTS parity $w, w/3, w/10" | tee -a $DONE
}

UNITS=("ctl")
for arm in full cut; do for spec in "${SPECS[@]}"; do UNITS+=("$arm $spec"); done; done
ORDER=$(seq 0 $((${#UNITS[@]} - 1))); [ "${BRACKET_REVERSE:-0}" = 1 ] && ORDER=$(echo "$ORDER" | tac)
for i in $ORDER; do
  if [ "${UNITS[$i]}" = ctl ]; then unit_ctl; else unit_row ${UNITS[$i]}; fi
done
echo "=== FM_BRACKET_QUEUE_DONE on $ME $(date)"
