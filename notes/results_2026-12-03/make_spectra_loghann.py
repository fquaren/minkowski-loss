"""The same models' radial spectra in two spaces, side by side (4,096 random validation patches, seed 42):
  top    mm/h power, as in fig_spectra.png;
  bottom log1p, Hann-tapered power: the space the spectral loss and reward are trained in.
Ratio model / observation; solid = trained on all data, dashed = hours above 50 mm/h removed.
Arrays from logs/spec/spec_evals.sh (fm-r4), eval_results/extremes/v4adv_valsub_spec (FM: one member's field).

    python notes/results_2026-12-03/make_spectra_loghann.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_valsub_spec"
OUT = os.path.dirname(os.path.abspath(__file__))
NB = 64
K = (np.arange(NB) + 0.5) / (NB - 1) * (np.sqrt(2) / 2)   # bin centres, cycles per pixel (compute_radial_power_spectrum)
KEEP = K <= 0.5
WL = 2.0 / K[KEEP]                                          # wavelength, km
COLS = {
    "Deterministic U-Net": [("MSE", "mse_s42", "#52514e"), ("spectral loss (gamed)", "spectralhann0.051_s42", "#7b4fc9"),
                            ("Minkowski", "mink_s42", "#eb6834")],
    "Generative flow matching": [("no reward (control)", "fm_ctl_s42", "#52514e"),
                                 ("spectral reward", "fm_g3_spectralhann_s42", "#7b4fc9"),
                                 ("Minkowski reward", "fm_minktr_s42", "#eb6834")],
}
ROWS = [("rapsd", "power of the rain field (mm/h)"), ("rapsd_loghann", "power of log(1 + rain), Hann-windowed:\nthe spectral loss's own space")]
STATS = {}

fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), sharex=True)
for j, (title, models) in enumerate(COLS.items()):
    for i, (key, ylab) in enumerate(ROWS):
        ax = axes[i, j]
        for name, tag, c in models:
            for arm, ls in (("full", "-"), ("cut", "--")):
                z = np.load(f"{EV}/{tag}_{arm}/extremes_arrays.npz")
                r = (z[f"{key}_pred"] / z[f"{key}_target"])[KEEP]
                ax.plot(WL, r, color=c, ls=ls, lw=2, label=name if arm == "full" else None)
                STATS[(title, name, arm, key)] = (r[WL < 8].mean(), r[(WL >= 10) & (WL <= 30)].mean())
        ax.axhline(1, color="#52514e", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.003, 3)
        ax.grid(color="#e4e3df", lw=0.8, which="both"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=9)
        if i == 0:
            ax.set_title(title, fontsize=11, loc="left")
        if j == 0:
            ax.set_ylabel(f"model / observed\n{ylab}", fontsize=9.5)
        if i == 1:
            ax.set_xlabel("wavelength (km)", fontsize=10)
    axes[0, j].legend(frameon=False, fontsize=9, loc="lower right")
fig.text(0.5, 0.005, "solid: trained on all data     dashed: hours above 50 mm/h removed from training",
         ha="center", fontsize=9.5, color="#52514e")
fig.suptitle("The same spectra in two spaces (4,096 random validation patches; 1 = the observed variability at that scale)",
             x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(rect=(0, 0.02, 1, 0.96))
fig.savefig(f"{OUT}/fig_spectra_loghann.png", dpi=170, facecolor="white"); plt.close(fig)
print("mean ratio  < 8 km | 10-30 km")
for (t, n, a, k), (s, m) in STATS.items():
    print(f"{t[:5]} {n:22s} {a:4s} {k:14s} {s:6.3f} | {m:6.3f}")
