"""Is the tail gain skill or trade-off? Day-block bootstrap (B resamples of validation days, paired across models) on
the 1,024 extreme validation patches, u = 50.1 mm/h:
  AUC  discrimination of "patch peak >= u" by the predicted patch peak (FM: mean over members of the member peaks);
       a reward that only shifts calibration leaves the AUC unchanged, one that adds skill raises it.
  tw   tail-weighted CRPS per observed tail pixel (proper; penalises missed and invented extremes).
Differences are model - reference, seed-averaged within each model, same resample for both.
    PYTHONPATH=<fm-r4> python notes/results_2026-12-03/significance.py
"""
import os

import numpy as np
from scipy.stats import rankdata

from src.evaluation.day_block import processing_days

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_valext_tab"
META = "/home/fquareng/work/data/extremes/OPERA/patches_v4_adv/meta"
U, B = 50.1, 2000
S3 = (42, 43, 44)
ROWS = {  # name: {arm: tags}
    "U-Net MSE": {a: [f"mse_s{s}_{a}" for s in S3] for a in ("full", "cut")},
    "U-Net area only": {a: [f"area_s42_{a}"] for a in ("full", "cut")},
    "U-Net Minkowski": {a: [f"mink_s{s}_{a}" for s in S3] for a in ("full", "cut")},
    "U-Net FSS loss": {a: [f"fss_s42_{a}"] for a in ("full", "cut")},
    "U-Net MSE + QM": {a: [f"mse_qm_s42_{a}"] for a in ("full", "cut")},
    "FM control": {a: [f"fm_ctl_s{s}_{a}" for s in S3] for a in ("full", "cut")},
    "FM pixel CRPS": {a: [f"fm_g3_pixel_{a}_s42"] for a in ("full", "cut")},
    "FM tw-pixel CRPS": {"full": ["fm_g3_pixeltwtr_full_s42"], "cut": [f"fm_g3_pixeltwtr_cut_s{s}" for s in S3]},
    "FM Minkowski": {a: [f"fm_minktr_{a}_s{s}" for s in S3] for a in ("full", "cut")},
}
REF = {"U-Net": "U-Net MSE", "FM": "FM control"}


def load(tags):
    out = []
    for t in tags:
        p = f"{EV}/{t}/extremes_arrays.npz"
        if os.path.isfile(p):
            z = np.load(p)
            score = z["pred_max_members"].mean(0) if "pred_max_members" in z.files else z["pred_max"]
            out.append((score.astype(float), z["twcrps"].astype(float), z["n_exc_obs"].astype(float),
                        z["tmax"].astype(float)))
    return out


def auc(score, ev):
    r = rankdata(score)
    n1, n0 = ev.sum(), (~ev).sum()
    return (r[ev].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def stats(seeds, idx, npix=128 * 128):
    a = np.mean([auc(s[idx], t[idx] >= U) for s, _, _, t in seeds])
    tw = np.mean([w[idx].sum() * npix / max(n[idx].sum(), 1) for _, w, n, _ in seeds])
    return a, tw


days = processing_days(f"{META}/val_extremes1024.txt", 1024)
codes = np.unique(days, return_inverse=True)[1]
by_day = [np.flatnonzero(codes == d) for d in range(codes.max() + 1)]
rng = np.random.default_rng(0)
res = [np.concatenate([by_day[d] for d in rng.integers(0, len(by_day), len(by_day))]) for _ in range(B)]
full = np.arange(1024)
print(f"{'model':20s} {'arm':5s} {'n':>2s} {'AUC':>6s} {'dAUC vs ref [95%]':>24s} {'twCRPS':>7s} {'dtw vs ref % [95%]':>26s}")
for arm in ("full", "cut"):
    data = {k: load(v[arm]) for k, v in ROWS.items()}
    boot = {k: np.array([stats(d, i) for i in res]) for k, d in data.items() if d}
    for k, d in data.items():
        if not d:
            continue
        a, tw = stats(d, full)
        ref = REF[k.split()[0]]
        if k == ref:
            print(f"{k:20s} {arm:5s} {len(d):2d} {a:6.3f} {'(reference)':>24s} {tw:7.2f} {'(reference)':>26s}")
            continue
        ra, rtw = stats(data[ref], full)
        da = boot[k][:, 0] - boot[ref][:, 0]
        dt = 100 * (boot[k][:, 1] / boot[ref][:, 1] - 1)
        lo, hi = np.percentile(da, [2.5, 97.5]); tlo, thi = np.percentile(dt, [2.5, 97.5])
        print(f"{k:20s} {arm:5s} {len(d):2d} {a:6.3f} {a - ra:+7.3f} [{lo:+.3f}, {hi:+.3f}] {tw:7.2f} "
              f"{100 * (tw / rtw - 1):+6.1f}% [{tlo:+.1f}, {thi:+.1f}]")
