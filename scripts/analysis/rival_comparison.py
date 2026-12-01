"""Rival-loss comparison on the main-table evals (DECISIONS §47): one dot plot per model class and subset.

Rows are losses / rewards; columns are tail and cost metrics from the `table` block of each extremes summary
(member averages for FM). Full arm blue, cut arm orange; seeded rows show the seed mean with a min-max bar.
Rows with no usable run are drawn as a note (gamed at every bracket weight, eval pending, ...).

    python3 scripts/analysis/rival_comparison.py [--evals <dir with v4adv_val{ext,sub}_tab>] [--out figures/rival_comparison]
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

EVALS = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes"
ARMS = {"full": "#2a78d6", "cut": "#eb6834"}          # categorical slots 1 and 2 (dataviz reference palette)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METRICS = [  # key in `table`, label, which direction is better
    ("exceedance_ratio_obs", "exceedance ratio", "higher, to 1"),
    ("hit_rate", "hit rate", "higher"),
    ("false_alarm_ratio", "false-alarm ratio", "lower"),
    ("fss_thr50.1_win11_member", "FSS 50.1 mm, 11 px", "higher"),
    ("twcrps_per_obs_tail_pixel", "twCRPS per tail pixel", "lower"),
    ("mae_member", "MAE (member)", "lower"),
    ("anisotropy_member", "anisotropy", "read two-sided"),
]
# label -> {arm: [tags]}, or a string note when there is nothing to plot
UNET = [
    ("MSE", {a: [f"mse_s{s}_{a}" for s in (42, 43, 44)] for a in ARMS}),
    ("MSE + QM", {a: [f"mse_qm_s42_{a}"] for a in ARMS}),
    ("wMSE", {a: [f"wmse_s42_{a}"] for a in ARMS}),
    ("quantile", {a: [f"quantile_s42_{a}"] for a in ARMS}),
    ("FSS", {a: [f"fss_s42_{a}"] for a in ARMS}),
    ("spectral Hann", {a: [f"spectralhann0.051_s42_{a}"] for a in ARMS}),
    ("area only", {a: [f"area_s42_{a}"] for a in ARMS}),
    ("Minkowski", {a: [f"mink_s{s}_{a}" for s in (42, 43, 44)] for a in ARMS}),
    ("eta (xi 0.2 cut / gpd full)", {"full": ["eta_gpd_s42_full"], "cut": ["eta_xi0.2_s42_cut"]}),
]
FM = [
    ("FM clean", {a: [f"fm_clean_{a}"] for a in ARMS}),
    ("control (w = 0)", {a: [f"fm_ctl_s{s}_{a}" for s in (42, 43, 44)] for a in ARMS}),
    ("pixel energy", {a: [f"fm_g3_pixel_{a}_s42"] for a in ARMS}),
    ("tw pixel energy", {a: [f"fm_g3_pixeltwtr_{a}_s42"] for a in ARMS}),
    ("spectral Hann", {a: [f"fm_g3_spectralhann_{a}_s42"] for a in ARMS}),
    ("area only", "gamed at every weight (peak-ratio guard)"),
    ("FSS", "gamed at every weight (peak-ratio guard)"),
    ("Minkowski", {"full": ["fm_mink_s42_full", "fm_mink_s43_full"],
                   "cut": ["fm_mink_s42_cut", "fm_mink_s43_cut"]}),
    ("Minkowski < 50.1", {a: [f"fm_minktr_{a}_s{s}" for s in (42, 43, 44)] for a in ARMS}),
]


def load(d, tag):
    p = f"{d}/{tag}/extremes_summary.yaml"
    if not os.path.isfile(p) or os.path.isfile(f"{d}/{tag}/INVALID.txt"):
        return None
    return yaml.safe_load(open(p)).get("table")


def plot(rows, d, title, out):
    n, m = len(rows), len(METRICS)
    fig, axes = plt.subplots(1, m, figsize=(2.3 * m + 1.6, 0.5 * n + 1.6), sharey=True)
    ys = np.arange(n)[::-1]
    for j, (key, lab, better) in enumerate(METRICS):
        ax = axes[j]
        ax.set_title(f"{lab}\n({better})", fontsize=8.5, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
        for y, (name, spec) in zip(ys, rows):
            if isinstance(spec, str):
                continue
            for k, (arm, col) in enumerate(ARMS.items()):
                vals = [t[key] for t in (load(d, g) for g in spec.get(arm, [])) if t is not None]
                if not vals:
                    continue
                yy = y + (0.17 if k == 0 else -0.17)
                if len(vals) > 1:
                    ax.plot([min(vals), max(vals)], [yy, yy], color=col, lw=2, solid_capstyle="round", alpha=0.55)
                ax.plot(np.mean(vals), yy, "o", ms=6, color=col, mec="white", mew=1.2)
    axes[0].set_ylim(-0.8, n - 0.4)
    axes[0].set_yticks(ys); axes[0].set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    lo, hi = axes[0].get_xlim()
    for y, (name, spec) in zip(ys, rows):
        if isinstance(spec, str):     # note across the first panels instead of points
            axes[0].text(lo, y, "  " + spec, va="center", fontsize=8, color=MUTED, style="italic", clip_on=False)
        elif not any(load(d, g) for a in spec for g in spec[a]):
            axes[0].text(lo, y, "  eval pending", va="center", fontsize=8, color=MUTED, style="italic")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", ms=7, label=f"{a} arm") for a, c in ARMS.items()]
    h.append(plt.Line2D([], [], color=MUTED, lw=2, alpha=0.55, label="seed min-max (s42-44)"))
    fig.legend(handles=h, loc="upper right", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=170, facecolor="white"); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=EVALS)
    ap.add_argument("--out", default="figures/rival_comparison")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sub, name in (("ext", "val_extremes1024"), ("sub", "val_subset4096")):
        d = f"{a.evals}/v4adv_val{sub}_tab"
        plot(UNET, d, f"U-Net structural losses, {name}, u = 50.1 mm/h", f"{a.out}/unet_val{sub}.png")
        plot(FM, d, f"FM rewards, {name}, u = 50.1 mm/h, 16 members", f"{a.out}/fm_val{sub}.png")
