#!/bin/bash
# FM clean + QM evals (the follow-up queue's fit step failed on the node guard, 2026-12-01; fits redone 12-02).
source /work/fquareng/ch2/minkowski-loss/.claude/worktrees/fm-r4/scripts/hpc/fm_g3_common.sh
until grep -q FM_FOLLOWUP_QUEUE_DONE logs/fm_followup/queue.log; do sleep 600; done
for arm in full cut; do
  if [ $arm = full ]; then ck=$FMB_FULL bb=$BB_FULL; else ck=$(cat $L4/fmb_cut.txt) bb=$BB_CUT; fi
  for sub in ext sub; do
    out=$OUTE/v4adv_val${sub}_tab; [ -f $out/fm_clean_qm_$arm/extremes_summary.yaml ] && continue
    cfg=$W/configs/config_v4_adv_fm_eval$sub.yaml; [ $arm = cut ] && cfg=$PWD/logs/tab/configs/config_v4_adv_fm_eval${sub}_cut.yaml
    $P scripts/evaluate/eval_extremes.py $cfg --model fm --fm_checkpoint $ck --backbone $bb --ensemble 16 --split val \
      --pot_threshold 50.1 --tag fm_clean_qm_$arm --output_dir $out --qm $PWD/logs/fm_followup/qm/qm_$arm.json 2>&1 | grep -v Warn | tail -1
  done
  echo "qm_$arm $PWD/logs/fm_followup/qm/qm_$arm.json" >> logs/fm_followup/done.txt
done
echo "=== QM_EVALS_DONE $(date)"
