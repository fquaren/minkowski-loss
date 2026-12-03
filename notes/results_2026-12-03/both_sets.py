"""Every model on both validation sets, trained on all data and with extremes withheld (u = 50.1 mm/h).

random set  = val_subset4096 (4,096 random validation patches; 38 peak above u): bulk accuracy and unconditional
              calibration (extreme-hour frequency and extreme-pixel volume, model / observed, over all patches).
extremes set = val_extremes1024 (1,024 heavy-rain validation patches; 187 peak above u): tail scores on the
              observed-event patches. Cells: all data -> extremes withheld. FM: member averages; seeds averaged.
    python notes/results_2026-12-03/both_sets.py
"""
import os

import numpy as np
import yaml

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes"
U = 50.1
S3 = (42, 43, 44)
A = ("full", "cut")
ROWS = [
    ("U-Net, MSE", {a: [f"mse_s{s}_{a}" for s in S3] for a in A}),
    ("U-Net, MSE + quantile mapping", {a: [f"mse_qm_s42_{a}"] for a in A}),
    ("U-Net, quantile loss", {a: [f"quantile_s42_{a}"] for a in A}),
    ("U-Net, weighted MSE", {a: [f"wmse_s42_{a}"] for a in A}),
    ("U-Net, FSS loss", {a: [f"fss_s42_{a}"] for a in A}),
    ("U-Net, Minkowski area only", {a: [f"area_s42_{a}"] for a in A}),
    ("U-Net, Minkowski", {a: [f"mink_s{s}_{a}" for s in S3] for a in A}),
    ("U-Net, eta (tail fit to a GPD; withheld: shape capped at 0.2)", {"full": ["eta_gpd_s42_full"], "cut": ["eta_xi0.2_s42_cut"]}),
    ("U-Net, eta oracle (withheld only)", {"full": [], "cut": ["eta_oracle_s42_cut"]}),
    ("FM, no reward (control)", {a: [f"fm_ctl_s{s}_{a}" for s in S3] for a in A}),
    ("FM, no reward + quantile mapping", {a: [f"fm_clean_qm_{a}"] for a in A}),
    ("FM, pixel CRPS reward", {a: [f"fm_g3_pixel_{a}_s42"] for a in A}),
    ("FM, FSS reward (gamed)", {a: [f"fm_g3_fsstr_{a}_s42"] for a in A}),
    ("FM, area-only reward (gamed)", {a: [f"fm_areatr_{a}_s42"] for a in A}),
    ("FM, Minkowski reward", {a: [f"fm_minktr_{a}_s{s}" for s in S3] for a in A}),
    ("FM, threshold-weighted pixel CRPS", {"full": ["fm_g3_pixeltwtr_full_s42"], "cut": [f"fm_g3_pixeltwtr_cut_s{s}" for s in S3]}),
]


def load(sub, tag):
    d = f"{EV}/v4adv_val{sub}_tab/{tag}"
    if not os.path.isfile(f"{d}/extremes_summary.yaml") or os.path.isfile(f"{d}/INVALID.txt"):
        return None
    s = yaml.safe_load(open(f"{d}/extremes_summary.yaml")); z = np.load(f"{d}/extremes_arrays.npz")
    t = s["table"]
    pm = z["pred_max_members"].astype(float); ne = z["n_exc_pred_members"].astype(float)
    return {"mae": t["mae_member"], "crps": s.get("crps_mean", t["mae_member"]),
            "freq": (pm >= U).mean() / max((z["tmax"] >= U).mean(), 1e-12),
            "vol": ne.sum(1).mean() / max(z["n_exc_obs"].sum(), 1),
            "exc": t["exceedance_ratio_obs"], "hit": t["hit_rate"], "far": t["false_alarm_ratio"],
            "tw": t["twcrps_per_obs_tail_pixel"], "fss": t[f"fss_thr50.1_win11_member"], "n": 1}


def agg(sub, tags):
    v = [x for x in (load(sub, t) for t in tags) if x]
    return ({k: np.mean([x[k] for x in v]) for k in v[0]} | {"n": len(v)}) if v else None


def cell(r, k, f):
    a, c = r
    if a is None and c is not None:
        return f"– → {f.format(c[k])}"
    return "–" if a is None or c is None else f"{f.format(a[k])} → {f.format(c[k])}"


bulk = ["| model | seeds (all / withheld) | MAE | CRPS | extreme-hour frequency, model / obs | extreme-pixel volume, model / obs |",
        "|---|---|---|---|---|---|"]
ext = ["| model | exceedance ratio | hit rate | false-alarm ratio | spatial skill (FSS) | tail CRPS | kept when withheld (exceedance) |",
       "|---|---|---|---|---|---|---|"]
for name, spec in ROWS:
    b = (agg("sub", spec["full"]), agg("sub", spec["cut"])); e = (agg("ext", spec["full"]), agg("ext", spec["cut"]))
    n = f"{b[0]['n'] if b[0] else 0} / {b[1]['n'] if b[1] else 0}"
    bulk.append(f"| {name} | {n} | {cell(b, 'mae', '{:.4f}')} | {cell(b, 'crps', '{:.4f}')} | {cell(b, 'freq', '{:.2f}')} | {cell(b, 'vol', '{:.2f}')} |")
    kept = f"{e[1]['exc'] / e[0]['exc']:.0%}" if e[0] and e[1] else "–"
    ext.append(f"| {name} | {cell(e, 'exc', '{:.3f}')} | {cell(e, 'hit', '{:.2f}')} | {cell(e, 'far', '{:.2f}')} | {cell(e, 'fss', '{:.2f}')} | {cell(e, 'tw', '{:.1f}')} | {kept} |")
out = "\n".join(["## Random set (4,096 patches): all data -> extremes withheld", "", *bulk, "",
                 "## Extremes set (1,024 patches, 187 above 50.1 mm/h): all data -> extremes withheld", "", *ext])
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "both_sets.md"), "w").write(out + "\n")
print(out)
