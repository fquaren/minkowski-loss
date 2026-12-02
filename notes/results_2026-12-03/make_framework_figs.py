"""Figures for the tail-stability framework slides.

fig_fw_readings.png  two readings of the same generalised Pareto tail (derived, synthetic: xi = 0.18)
fig_fw_share.png     share of the output gradient by target intensity: pixels, flow-matching loss, Minkowski reward
                     (threshold and rank forms); measured 2026-10-30 on the clean hourly FM, 1,024 heavy patches
                     (logs/fm_loss_intensity_share_v4adv.txt, logs/reward_threshold_share_v4adv.txt)
fig_fw_reach.png     share of ensemble members whose patch maximum stays below each threshold, same model
                     (logs/tail_reading_snr_v4adv.txt)
fig_fw_kept.png      share of the U-Net's exceedance ratio kept when extremes are withheld (tables/both_sets.md)

    python notes/results_2026-12-03/make_framework_figs.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#8a8984", "#2e9e6a"


def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=11)


# 1. two readings of one tail: intensity at tail level s, and pixel count above it
xi, s = 0.18, np.linspace(0, 9, 200)
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot(s, xi * s, color=BLUE, lw=3, label=r"log intensity at that level: slope $\xi \approx 0.18$")
ax.plot(s, -s, color=ORANGE, lw=3, label="log number of pixels above it: slope $-1$")
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xlabel(r"how far into the tail, $s = -\log(1-F)$" + "\n(s = 7: about 1 pixel in 1,000)", fontsize=11.5)
ax.set_ylabel("change in log of the reading", fontsize=11.5)
ax.legend(frameon=False, fontsize=11, loc="lower left", bbox_to_anchor=(0, 1.0))
style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fw_readings.png", dpi=200, facecolor="white", bbox_inches="tight"); plt.close(fig)

# 2. gradient share by target intensity (heavy patches)
bins = ["< 1", "1-10", "10-20", "20-50", "> 50"]
rows = [("share of pixels", [92.27, 7.16, 0.442, 0.123, 0.0092], GREY),
        ("flow-matching loss", [69.93, 27.26, 2.09, 0.66, 0.061], BLUE),
        ("Minkowski reward, old threshold form", [73.41, 19.91, 2.99, 2.97, 0.72], ORANGE),
        ("Minkowski reward, rank form (used here)", [15.88, 27.02, 16.22, 31.49, 9.39], GREEN)]
fig, ax = plt.subplots(figsize=(6.0, 4.2))
x, w = np.arange(len(bins)), 0.2
for k, (name, v, c) in enumerate(rows):
    ax.bar(x + (k - 1.5) * w, v, w, color=c, label=name)
ax.set_yscale("log"); ax.set_ylim(0.005, 150)
ax.set_xticks(x); ax.set_xticklabels([f"{b}\nmm/h" for b in bins], fontsize=10)
ax.set_ylabel("share of the gradient (%)", fontsize=11.5)
ax.set_xlabel("observed rain intensity of the pixel", fontsize=11.5)
ax.legend(frameon=False, fontsize=10, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fw_share.png", dpi=200, facecolor="white", bbox_inches="tight"); plt.close(fig)

# 3. reach: members whose maximum stays below u
u = np.array([0.1, 0.192, 0.314, 0.509, 0.828, 1.35, 2.11, 3.43, 5.36, 8.61, 13.5, 20.2, 31.7, 50.1, 79])
heavy = [0, 0, 0, 0, 0, 0.2, 0.6, 2.3, 6.5, 14.6, 31.3, 55.2, 67.3, 73.2, 78.8]
fig, ax = plt.subplots(figsize=(5.2, 3.8))
ax.plot(u, heavy, "o-", color=BLUE, lw=2.5, ms=6)
ax.axvline(50.1, color=ORANGE, lw=1.2, ls="--")
ax.annotate("73% of members never\nreach 50 mm/h", (50.1, 73.2), xytext=(4, 78), fontsize=11.5, color=INK,
            arrowprops=dict(arrowstyle="->", color=MUTED))
ax.set_xscale("log"); ax.set_ylim(-3, 100)
ax.set_xlabel("threshold u (mm/h)", fontsize=11.5)
ax.set_ylabel("members whose max stays below u (%)", fontsize=11)
style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fw_reach.png", dpi=200, facecolor="white", bbox_inches="tight"); plt.close(fig)

# 4. share of the tail kept when extremes are withheld (U-Net, extremes set)
kept = [("weighted MSE", 0.116, 0.008), ("quantile loss", 0.085, 0.040), ("MSE", 0.026, 0.013),
        ("FSS loss", 0.437, 0.338), ("MSE + quantile mapping", 1.066, 0.823), ("tail calibration", 0.226, 0.176),
        ("Minkowski: all three", 0.139, 0.132), ("Minkowski: area only", 0.165, 0.175)]
fig, ax = plt.subplots(figsize=(5.6, 4.0))
y = np.arange(len(kept))
r = [7, 47, 49, 77, 77, 78, 95, 106]   # "kept" column of tables/both_sets.md, from unrounded scores
cols = [ORANGE if n.startswith("Minkowski") else GREY for n, _, _ in kept]
ax.barh(y, r, color=cols)
for yy, rr, (_, a, b) in zip(y, r, kept):
    ax.text(rr + 2, yy, f"{rr:.0f}%  ({a:.3g} → {b:.3g})", va="center", fontsize=10, color=INK)   # ratio of rounded table values
ax.axvline(100, color=MUTED, lw=0.8, ls=":")
ax.set_yticks(y); ax.set_yticklabels([k[0] for k in kept], fontsize=11)
ax.set_xlim(0, 175); ax.set_xlabel("exceedance kept when extremes are withheld (%)", fontsize=11.5)
style(ax)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_fw_kept.png", dpi=200, facecolor="white", bbox_inches="tight"); plt.close(fig)
print("wrote fig_fw_*.png in", OUT)
