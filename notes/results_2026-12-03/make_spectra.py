"""Radially averaged power spectra, model over observation, on the 4,096 random validation patches, for every U-Net
loss and flow-matching reward in make_figures.py (seeds averaged; flow matching: one member per patch, as stored).

The stored spectrum (eval_extremes.py, compute_radial_power_spectrum) has 64 bins over |k| / k_max with
k_max = sqrt(2) / 2 cycles per pixel (the FFT corner); bins beyond |k| = 0.5 (Nyquist along an axis) are dropped.
Wavelength = pixel size (2 km) / k.

    python notes/results_2026-12-03/make_spectra.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figures import EV, FM, OUT, UNET  # noqa: E402

DX = 2.0
NB = 64
K = (np.arange(NB) + 0.5) / (NB - 1) * (np.sqrt(2) / 2)     # bin centres, cycles per pixel
KEEP = K <= 0.5


def spectra(tags, sub="sub"):
    p, o = [], []
    for t in tags:
        for d in (f"{EV}/v4adv_val{sub}_tab/{t}", f"{EV}/v4adv_val{sub}/{t}"):
            f = f"{d}/extremes_arrays.npz"
            if os.path.isfile(f) and not os.path.isfile(f"{d}/INVALID.txt"):
                z = np.load(f)
                if "rapsd_pred" in z.files:
                    p.append(z["rapsd_pred"]); o.append(z["rapsd_target"])
                break
    return (np.mean(p, 0), np.mean(o, 0)) if p else (None, None)


cmap = plt.get_cmap("tab10")
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
for j, (title, rows) in enumerate((("Deterministic U-Net", UNET), ("Generative flow matching", FM))):
    for i, (arm, armlab) in enumerate((("full", "trained on all data"), ("cut", "hours above 50 mm/h removed"))):
        ax = axes[i, j]
        for c, (name, spec, gamed) in enumerate(rows):
            p, o = spectra(spec.get(arm, []))
            if p is None:
                continue
            gamed = gamed or (title.startswith("Det") and name == "spectral loss")   # gamed U-Net row (doc table)
            ax.plot(DX / K[KEEP], (p / o)[KEEP], color=cmap(c % 10), lw=1.8, ls="--" if gamed else "-",
                    label=name + (" (gamed)" if gamed else ""))
        ax.axhline(1, color="#52514e", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{title}: {armlab}", fontsize=10, loc="left")
        ax.grid(color="#e4e3df", lw=0.8, which="both"); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8.5)
        if i == 1:
            ax.set_xlabel("wavelength (km)", fontsize=9)
        if j == 0:
            ax.set_ylabel("power, model / observed", fontsize=9)
    hl = {}
    for a in axes[:, j]:
        for h, l in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l, h)
    axes[1, j].legend(hl.values(), hl.keys(), frameon=False, fontsize=8, ncol=2, loc="upper center",
                      bbox_to_anchor=(0.5, -0.16))
fig.suptitle("Radially averaged power spectra relative to the observation (4,096 random validation patches; "
             "1 = right amount of variability at that scale)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/fig_spectra.png", dpi=170, facecolor="white"); plt.close(fig)
print("wrote", f"{OUT}/fig_spectra.png")
