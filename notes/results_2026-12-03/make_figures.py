"""Figures for the 2026-12-03 results summary (validation, u = 50.1 mm/h, members averaged for flow matching).

fig_withheld.png   exceedance ratio with the full training set vs with every hour above 50.1 mm/h removed
fig_tradeoff.png   flow matching: exceedance ratio against false-alarm ratio, both training sets
fig_scores.png     flow matching: the main scores per reward, both training sets

    python notes/results_2026-12-03/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes"
OUT = os.path.dirname(os.path.abspath(__file__))
C = {"full": "#2a78d6", "cut": "#eb6834"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S3 = (42, 43, 44)
# label, {arm: tags}, gamed
UNET = [
    ("MSE", {a: [f"mse_s{s}_{a}" for s in S3] for a in C}, False),
    ("MSE + quantile mapping", {a: [f"mse_qm_s42_{a}"] for a in C}, False),
    ("weighted MSE", {a: [f"wmse_s42_{a}"] for a in C}, False),
    ("quantile loss", {a: [f"quantile_s42_{a}"] for a in C}, False),
    ("spectral loss", {a: [f"spectralhann0.051_s42_{a}"] for a in C}, False),
    ("FSS loss", {a: [f"fss_s42_{a}"] for a in C}, False),
    ("Minkowski: area only", {a: [f"area_s42_{a}"] for a in C}, False),
    ("Minkowski: all three", {a: [f"mink_s{s}_{a}" for s in S3] for a in C}, False),
    ("tail calibration (withheld: ξ = 0.2)", {"full": ["eta_gpd_s42_full"], "cut": ["eta_xi0.2_s42_cut"]}, False),
    ("tail calibration, oracle reference", {"cut": ["eta_oracle_s42_cut"]}, False),
]
FM = [
    ("no reward (control)", {a: [f"fm_ctl_s{s}_{a}" for s in S3] for a in C}, False),
    ("no reward + quantile mapping", {a: [f"fm_clean_qm_{a}"] for a in C}, False),
    ("pixel CRPS", {a: [f"fm_g3_pixel_{a}_s42"] for a in C}, False),
    ("spectral", {a: [f"fm_g3_spectralhann_{a}_s42"] for a in C}, False),
    ("FSS", {a: [f"fm_g3_fsstr_{a}_s42"] for a in C}, True),
    ("Minkowski: area only", {a: [f"fm_areatr_{a}_s42"] for a in C}, True),
    ("threshold-weighted pixel CRPS", {"full": ["fm_g3_pixeltwtr_full_s42"],
                                       "cut": [f"fm_g3_pixeltwtr_cut_s{s}" for s in S3]}, False),
    ("Minkowski: all three", {a: [f"fm_minktr_{a}_s{s}" for s in S3] for a in C}, False),
]


def table(tag, sub="ext"):
    for d in (f"{EV}/v4adv_val{sub}_tab/{tag}", f"{EV}/v4adv_val{sub}/{tag}"):
        p = f"{d}/extremes_summary.yaml"
        if os.path.isfile(p) and not os.path.isfile(f"{d}/INVALID.txt"):
            s = yaml.safe_load(open(p))
            if "table" in s:
                return {**s["table"], "crps": s.get("crps_mean", np.nan)}
    return None


def vals(spec, arm, key, sub="ext"):
    v = [t[key] for t in (table(g, sub) for g in spec.get(arm, [])) if t is not None]
    return v


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED); ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def legend(fig, extra=()):
    h = [plt.Line2D([], [], marker="o", ls="", color=C["full"], mec="white", ms=8, label="trained on all data"),
         plt.Line2D([], [], marker="o", ls="", color=C["cut"], mec="white", ms=8,
                    label="hours above 50 mm/h removed from training"), *extra]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=9)


def fig_withheld():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1]})
    for ax, (title, rows) in zip(axes, (("Deterministic U-Net", UNET), ("Generative flow matching", FM))):
        ys = np.arange(len(rows))[::-1]
        for y, (name, spec, gamed) in zip(ys, rows):
            f, c = vals(spec, "full", "exceedance_ratio_obs"), vals(spec, "cut", "exceedance_ratio_obs")
            if f and c:
                ax.plot([np.mean(f), np.mean(c)], [y, y], color=GRID, lw=3, zorder=1)
            for arm, v in (("full", f), ("cut", c)):
                if v:
                    if len(v) > 1:
                        ax.plot([min(v), max(v)], [y, y], color=C[arm], lw=2, alpha=0.5, zorder=2)
                    ax.plot(np.mean(v), y, "o", ms=8, zorder=3, mec=C[arm] if gamed else "white",
                            mfc="white" if gamed else C[arm], mew=1.8 if gamed else 1.2)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] + ("  (gamed)" if r[2] else "") for r in rows], fontsize=9, color=INK)
        ax.set_xscale("log"); ax.set_xlim(0.003, 1.5)
        ax.axvline(1, color=MUTED, lw=0.8, ls=":")
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("exceedance ratio (predicted / observed pixels > 50 mm/h)",
                      fontsize=8.5, color=MUTED)
        style(ax)
    legend(fig, [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.8, ms=8,
                            label="gamed: stopped by the guard (shown at the reference weight)")])
    fig.suptitle("How much of the observed extreme rain each model reproduces, and what is left when extremes are "
                 "withheld from training", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(f"{OUT}/fig_withheld.png", dpi=170, facecolor="white"); plt.close(fig)


LABEL_OFF = {("threshold-weighted pixel CRPS", "full"): ((-8, -13), "right"),
             ("Minkowski: all three", "full"): ((8, -12), "left"),
             ("threshold-weighted pixel CRPS", "cut"): ((-8, 6), "right"),
             ("Minkowski: area only", "cut"): ((8, 6), "left"),
             ("pixel CRPS", "full"): ((-8, 4), "right"), ("spectral", "full"): ((8, -13), "left"),
             ("pixel CRPS", "cut"): ((8, 4), "left"), ("spectral", "cut"): ((8, -4), "left"),
             ("no reward (control)", "cut"): ((8, -13), "left"),
             ("no reward + quantile mapping", "full"): ((-8, 4), "right")}


def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, arm, title in ((axes[0], "full", "trained on all data"),
                           (axes[1], "cut", "hours above 50 mm/h removed from training")):
        for name, spec, gamed in FM:
            e, f = vals(spec, arm, "exceedance_ratio_obs"), vals(spec, arm, "false_alarm_ratio")
            if not e:
                continue
            x, y = np.mean(f), np.mean(e)
            ax.plot(x, y, "o", ms=8, mec=C[arm], mfc="white" if gamed else C[arm], mew=1.8 if gamed else 1.2)
            if len(e) > 1:
                ax.plot([x, x], [min(e), max(e)], color=C[arm], lw=2, alpha=0.5)
                ax.plot([min(f), max(f)], [y, y], color=C[arm], lw=2, alpha=0.5)
            off, ha = LABEL_OFF.get((name, arm), ((6, 3), "left"))
            ax.annotate(name + (" (gamed)" if gamed else ""), (x, y), xytext=off, textcoords="offset points",
                        fontsize=8, color=INK, ha=ha)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlim(0.1, 0.7); ax.set_ylim(0.05, 0.98)
        ax.set_xlabel("false-alarm ratio: predicted events that did not happen", fontsize=8.5, color=MUTED)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    axes[0].set_ylabel("exceedance ratio (predicted / observed\npixels above 50 mm/h)", fontsize=8.5, color=MUTED)
    fig.suptitle("Flow matching: the rewards that add extreme rain also add false alarms;\nquantile mapping "
                 "after the fact adds more with fewer (16 members averaged; bars = seed range)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(f"{OUT}/fig_tradeoff.png", dpi=170, facecolor="white"); plt.close(fig)


def fig_scores():
    M = [("exceedance_ratio_obs", "exceedance ratio", "higher, to 1", "ext"),
         ("hit_rate", "hit rate", "higher", "ext"),
         ("false_alarm_ratio", "false-alarm ratio", "lower", "ext"),
         ("fss_thr50.1_win11_member", "spatial skill (FSS, 22 km)", "higher", "ext"),
         ("twcrps_per_obs_tail_pixel", "tail-weighted CRPS", "lower", "ext"),
         ("crps", "CRPS, all rain", "lower", "sub"),
         ("mae_member", "MAE, all rain", "lower", "sub")]
    fig, axes = plt.subplots(1, len(M), figsize=(2.25 * len(M) + 2, 4.6), sharey=True)
    ys = np.arange(len(FM))[::-1]
    for ax, (key, lab, better, sub) in zip(axes, M):
        ax.set_title(f"{lab}\n({better})", fontsize=8.5, color=INK)
        style(ax)
        for y, (name, spec, gamed) in zip(ys, FM):
            for k, arm in enumerate(C):
                v = vals(spec, arm, key, sub)
                if not v:
                    continue
                yy = y + (0.17 if k == 0 else -0.17)
                if len(v) > 1:
                    ax.plot([min(v), max(v)], [yy, yy], color=C[arm], lw=2, alpha=0.5)
                ax.plot(np.mean(v), yy, "o", ms=6, mec=C[arm], mfc="white" if gamed else C[arm],
                        mew=1.5 if gamed else 1.0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([r[0] + ("  (gamed)" if r[2] else "") for r in FM], fontsize=9, color=INK)
    legend(fig)
    fig.suptitle("Flow matching rewards on the validation extremes (first five panels) and on a random validation "
                 "sample (last two)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    fig.savefig(f"{OUT}/fig_scores.png", dpi=170, facecolor="white"); plt.close(fig)


if __name__ == "__main__":
    fig_withheld(); fig_tradeoff(); fig_scores()
    print("figures in", OUT)
