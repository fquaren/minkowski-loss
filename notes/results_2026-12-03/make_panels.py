"""Field panels for the 2026-12-03 summary: models trained with extremes withheld, on heavy-rain validation patches.

Input: fields_cut.npz from scripts/evaluate/dump_fields.py (flow-matching rows show ensemble member 0).
    python notes/results_2026-12-03/make_panels.py [patch indices ...]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm

D = os.path.dirname(os.path.abspath(__file__))
z = np.load(f"{D}/fields_cut.npz", allow_pickle=True)
idx = list(z["indices"])
pick = [idx.index(int(a)) for a in sys.argv[1:]] or list(range(len(idx)))
names = {"MSE": "U-Net, MSE", "Minkowski": "U-Net, Minkowski", "FM control": "flow matching,\nno reward",
         "FM Minkowski": "flow matching,\nMinkowski reward", "FM tw-CRPS": "flow matching,\ntw-pixel CRPS reward"}
cols = [("input (25 km)", z["input"]), ("observed (2 km)", z["target"])] + \
       [(names.get(str(l), str(l)), z["preds"][i]) for i, l in enumerate(z["labels"])]
cmap = plt.get_cmap("Blues").copy(); cmap.set_under("#ececea")
fig, axes = plt.subplots(len(pick), len(cols), figsize=(2.05 * len(cols), 2.25 * len(pick) + 0.6), squeeze=False)
for r, p in enumerate(pick):
    vmax = float(z["target"][p].max())
    norm = PowerNorm(0.5, vmin=0.1, vmax=vmax)
    for c, (title, f) in enumerate(cols):
        ax = axes[r, c]
        im = ax.imshow(f[p], origin="lower", cmap=cmap, norm=norm)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c3c2b7")
        if r == 0:
            ax.set_title(title, fontsize=9)
        ax.set_xlabel(f"max {f[p].max():.0f} mm/h", fontsize=8.5, labelpad=2,
                      color="#b3261e" if (c > 1 and f[p].max() >= 50.1) else "#52514e")
    lat, lon = z["latlon"][p]
    t = str(z["timestamps"][p])
    axes[r, 0].set_ylabel(f"{t[:4]}-{t[4:6]}-{t[6:8]} {t[8:10]}:{t[10:12]} UTC\n{lat:.1f}N {lon:.1f}E",
                          fontsize=8, color="#52514e")
    cb = fig.colorbar(im, ax=axes[r, :], fraction=0.012, pad=0.01)
    cb.ax.tick_params(labelsize=7); cb.set_label("mm/h", fontsize=7.5)
fig.suptitle("Trained with every patch above 50 mm/h removed: one validation hour per row "
             "(red label = peak reaches the withheld range;\nflow matching shows one ensemble member; patches fixed in an earlier analysis)", x=0.01, ha="left", fontsize=10.5)
fig.savefig(f"{D}/fig_panels.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.close(fig)
print("wrote", f"{D}/fig_panels.png")
