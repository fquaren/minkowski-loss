"""Sampler-steps figure: flow matching with extremes withheld, scored on the 1,024 extreme validation patches,
with the Heun sampler at 16 (16 members), 32 and 64 steps (8 members). Scores average the members, so the member
count does not bias them. One seed (42).

    python notes/results_2026-12-03/make_sampler_fig.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes"
OUT = os.path.dirname(os.path.abspath(__file__))
U = 50.1
RUNS = {"no reward (control)": ("#52514e", {16: "v4adv_valext_tab/fm_ctl_s42_cut",
                                             32: "v4adv_valext_steps/fm_ctl_s42_cut_heun32_m8",
                                             64: "v4adv_valext_steps/fm_ctl_s42_cut_heun64_m8"}),
        "Minkowski reward": ("#eb6834", {16: "v4adv_valext_tab/fm_minktr_cut_s42",
                                         32: "v4adv_valext_steps/fm_minktr_cut_s42_heun32_m8",
                                         64: "v4adv_valext_steps/fm_minktr_cut_s42_heun64_m8"})}
PANELS = [("exc", "exceedance ratio\n(higher, to 1)"), ("peak", "median patch peak / observed\n(higher, to 1)"),
          ("far", "false-alarm ratio\n(lower)"), ("tw", "tail-weighted CRPS\n(lower)")]


def scores(d):
    t = yaml.safe_load(open(f"{EV}/{d}/extremes_summary.yaml"))["table"]
    z = np.load(f"{EV}/{d}/extremes_arrays.npz")
    pm, tm = z["pred_max_members"].astype(float), z["tmax"].astype(float)   # (members, patches), (patches,)
    e = tm >= U
    return {"exc": t["exceedance_ratio_obs"], "far": t["false_alarm_ratio"], "tw": t["twcrps_per_obs_tail_pixel"],
            "peak": float(np.median(pm.mean(0)[e] / tm[e]))}


S = {name: {k: scores(d) for k, d in runs.items()} for name, (_, runs) in RUNS.items()}
fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
for ax, (key, lab) in zip(axes, PANELS):
    for name, (col, runs) in RUNS.items():
        st = sorted(runs)
        ax.plot(st, [S[name][k][key] for k in st], "o-", color=col, lw=2, ms=7, label=name)
    ax.set_xscale("log", base=2); ax.set_xticks([16, 32, 64]); ax.set_xticklabels(["16", "32", "64"])
    ax.set_xlabel("sampler steps", fontsize=9); ax.set_title(lab, fontsize=9.5)
    ax.grid(color="#e4e3df", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8.5)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=2)
fig.suptitle("Flow matching, extremes withheld from training: going from 16 to 64 sampler steps closes about half of the\n"
             "gap between the control and the reward in extreme rain and peak height (1,024 extreme validation patches, one seed)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0.08, 1, 0.86))
fig.savefig(f"{OUT}/fig_sampler.png", dpi=170, facecolor="white"); plt.close(fig)
print({n: {k: {m: round(v, 3) for m, v in s.items()} for k, s in d.items()} for n, d in S.items()})
