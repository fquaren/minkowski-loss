"""Sampler-resolution test (EXPERIMENTS 'Skill or recalibration?', step 1; researcher 2026-12-02: "run it tonight").
FM control s42 and Minkowski-truncated s42, extremes-withheld arm, valext, heun with 32 and 64 steps, M = 8 members
(tail scores are member averages, so they compare with the heun-16 M = 16 rows). Then rejoins the _ts re-evals.
    scripts/hpc/node40_run.sh <gpu> steps logs/node40/sampler_steps.py
"""
import os
import subprocess
import sys

ROOT = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/fm-r4"
OUT = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_valext_steps"
CFG = f"{ROOT}/logs/tab/configs/config_v4_adv_fm_evalext_cut.yaml"
BB = ("/work/fquareng/ch2/minkowski-loss/.claude/worktrees/rtx6000-node-detection-750d7c/runs/sr_analytical/"
      "UNet_Ana_20261105_142458/unet_latest.pth")
FMR = f"{ROOT}/runs/sr_fm_minkowski"
MODELS = {"fm_ctl_s42_cut": f"{FMR}/FMr4_ctl_cut_s42_20261120_090336/fm_mink_latest.pth",
          "fm_minktr_cut_s42": f"{FMR}/FMtr_minktr_cut_s42_20261125_005311/fm_mink_latest.pth"}
env = dict(os.environ, PYTHONPATH=ROOT)
for steps in (32, 64):
    for lab, ck in MODELS.items():
        tag = f"{lab}_heun{steps}_m8"
        if os.path.isfile(f"{OUT}/{tag}/extremes_summary.yaml"):
            print(f"exists, skipping {tag}", flush=True); continue
        print(f"=== {tag} {ck}", flush=True)
        r = subprocess.run([sys.executable, "-u", f"{ROOT}/scripts/evaluate/eval_extremes.py", CFG, "--model", "fm",
                            "--fm_checkpoint", ck, "--backbone", BB, "--ensemble", "8", "--steps", str(steps),
                            "--split", "val", "--pot_threshold", "50.1", "--tag", tag, "--output_dir", OUT],
                           cwd=ROOT, env=env)
        print(f"{'ok' if r.returncode == 0 else 'FAILED'} {tag}", flush=True)
print("=== SAMPLER_STEPS_DONE", flush=True)
subprocess.run([sys.executable, "-u", "/work/fquareng/ch2/minkowski-loss/logs/tab/tab_evals.py", "0", "1", "_ts"])
