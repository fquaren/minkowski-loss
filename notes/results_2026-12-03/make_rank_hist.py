"""Rank histograms (the ensemble form of a PIT histogram) of the observed patch peak among the 16 members' peaks,
on 4,096 random validation patches (an outcome-selected sample would skew the histogram even for a calibrated model). Flat = calibrated; mass on the right = the observation above every
member (members too low and too confident); U shape = under-dispersed; hump = over-dispersed.
    python notes/results_2026-12-03/make_rank_hist.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_valsub_tab"
OUT = os.path.dirname(os.path.abspath(__file__))
S3 = (42, 43, 44)
ROWS = [("no reward (control)", {a: [f"fm_ctl_s{s}_{a}" for s in S3] for a in ("full", "cut")}),
        ("Minkowski reward", {a: [f"fm_minktr_{a}_s{s}" for s in S3] for a in ("full", "cut")}),
        ("threshold-weighted pixel CRPS", {"full": ["fm_g3_pixeltwtr_full_s42"],
                                           "cut": [f"fm_g3_pixeltwtr_cut_s{s}" for s in S3]})]
rng = np.random.default_rng(0)


def ranks(tags):
    r = []
    for t in tags:
        p = f"{EV}/{t}/extremes_arrays.npz"
        if not os.path.isfile(p):
            continue
        z = np.load(p); m, y = z["pred_max_members"], z["tmax"]
        below = (m < y).sum(0); ties = (m == y).sum(0)
        r.append(below + rng.integers(0, ties + 1))        # random tie-breaking
    return np.concatenate(r) if r else None


fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True)
for j, (name, spec) in enumerate(ROWS):
    for i, (arm, title, col) in enumerate((("full", "trained on all data", "#2a78d6"),
                                           ("cut", "patches above 50 mm/h removed", "#eb6834"))):
        ax = axes[i, j]; r = ranks(spec[arm])
        h = np.bincount(r, minlength=17) / len(r)
        ax.bar(np.arange(17), h, color=col, width=0.85)
        ax.axhline(1 / 17, color="#52514e", lw=1, ls=":")
        ax.set_title(f"{name}\n{title}" if i == 0 else title, fontsize=9)
        ax.text(0.03, 0.93, f"obs above all members: {h[-1]:.0%}", transform=ax.transAxes, fontsize=8.5, va="top")
        ax.set_xticks([0, 8, 16]); ax.tick_params(labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
axes[1, 1].set_xlabel("rank of the observed patch peak among the 16 member peaks (0 = below all, 16 = above all)",
                      fontsize=8.5)
axes[0, 0].set_ylabel("fraction of patches", fontsize=8.5); axes[1, 0].set_ylabel("fraction of patches", fontsize=8.5)
fig.suptitle("Rank of the observed patch peak among 16 members, 4,096 random validation patches (dotted = calibrated; rank 0 = observation drier than every member)",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/fig_rank_hist.png", dpi=160, facecolor="white"); plt.close(fig)
print("wrote", f"{OUT}/fig_rank_hist.png")
