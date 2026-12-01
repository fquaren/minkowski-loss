#!/bin/bash
# node32: two-statistics re-evals (EXPERIMENTS G4) after the FM follow-up queue; shares the _ts job list via claims.
cd /work/fquareng/ch2/minkowski-loss
E=/work/fquareng/.micromamba/envs/dl-stable
echo "=== waiting for FM_FOLLOWUP_QUEUE_DONE $(date)"
until grep -q FM_FOLLOWUP_QUEUE_DONE .claude/worktrees/fm-r4/logs/fm_followup/queue.log; do sleep 600; done
echo "=== launching $(date)"
env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-9e0aab27-00b0-8d7e-df63-922075bf41b4 LD_LIBRARY_PATH=$E/lib \
  OMP_NUM_THREADS=1 taskset -c 4-11 $E/bin/python -u logs/tab/tab_evals.py 0 1 _ts
