"""Perfect-model ceiling for event discrimination (patch peak >= 50.1 mm/h), from the stored member peaks.

Treat member j as the truth and the mean peak of the other 15 members as the forecast; the ROC area averaged over j is
what the model would score if the world behaved exactly like its own ensemble. Actual ROC area well below it = room
the model itself says is reachable; close to it = the model is at its own predictability limit. Caveat: an
under-dispersed ensemble makes this ceiling optimistic (its members agree too much), so read it as an upper bound.
    python notes/results_2026-12-03/perfect_model.py
"""
import numpy as np
from scipy.stats import rankdata

EV = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_valext_tab"
U = 50.1


def auc(score, ev):
    if ev.all() or not ev.any():
        return np.nan
    r = rankdata(score); n1 = ev.sum(); n0 = (~ev).sum()
    return (r[ev].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


rows = {"FM control": [f"fm_ctl_s{s}" for s in (42, 43, 44)], "FM Minkowski": [f"fm_minktr_{{a}}_s{s}" for s in (42, 43, 44)],
        "FM tw-pixel CRPS": ["fm_g3_pixeltwtr_{a}_s42", "fm_g3_pixeltwtr_cut_s43"]}
print(f"{'model':18s} {'arm':4s} {'actual AUC':>10s} {'perfect-model AUC':>18s} {'event rate obs / model':>24s}")
for name, tags in rows.items():
    for arm in ("full", "cut"):
        act, pm, rate = [], [], []
        for t in tags:
            tag = t.format(a=arm) if "{a}" in t else f"{t}_{arm}"
            if arm == "full" and tag.endswith("cut_s43"):
                continue
            try:
                z = np.load(f"{EV}/{tag}/extremes_arrays.npz")
            except FileNotFoundError:
                continue
            m, tmax = z["pred_max_members"].astype(float), z["tmax"]
            act.append(auc(m.mean(0), tmax >= U))
            M = m.shape[0]
            pm.append(np.nanmean([auc((m.sum(0) - m[j]) / (M - 1), m[j] >= U) for j in range(M)]))
            rate.append(((m >= U).mean(), (tmax >= U).mean()))
        if act:
            r = np.mean(rate, 0)
            print(f"{name:18s} {arm:4s} {np.mean(act):10.3f} {np.mean(pm):18.3f} {r[1]:11.3f} / {r[0]:.3f}")

# Spread-error ratio of log(1 + patch peak): for a calibrated M-member ensemble, RMSE(ensemble mean vs obs) equals
# sqrt((M + 1) / M) times the mean member spread, so the ratio below is 1; > 1 = under-dispersed (too confident).
print(f"\n{'model':18s} {'arm':4s} {'spread-error ratio, all':>24s} {'on events':>10s}")
for name, tags in rows.items():
    for arm in ("full", "cut"):
        out = []
        for t in tags:
            tag = t.format(a=arm) if "{a}" in t else f"{t}_{arm}"
            try:
                z = np.load(f"{EV}/{tag}/extremes_arrays.npz")
            except FileNotFoundError:
                continue
            m, y = np.log1p(z["pred_max_members"].astype(float)), np.log1p(z["tmax"].astype(float))
            M = m.shape[0]; ev = z["tmax"] >= U
            r = lambda s: np.sqrt(((m[:, s].mean(0) - y[s]) ** 2).mean()) / (np.sqrt((M + 1) / M) * np.sqrt(m[:, s].var(0, ddof=1).mean()))
            out.append((r(slice(None)), r(ev)))
        if out:
            o = np.mean(out, 0); print(f"{name:18s} {arm:4s} {o[0]:24.2f} {o[1]:10.2f}")
