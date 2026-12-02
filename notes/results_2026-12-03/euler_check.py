# Euler-characteristic heuristic on observed patches: E[chi(A_u)] vs P(max >= u), and chi vs number of peaks.
import numpy as np
for sub in ("valsub", "valext"):
    z = np.load(f"/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes/v4adv_{sub}_tab/fm_ctl_s42_full/extremes_arrays.npz")
    g = z["gamma_target"].astype(float); chi = np.sign(g[:, 2]) * np.expm1(np.abs(g[:, 2]))
    th, tmax = z["thresholds"], z["tmax"]
    print(sub, "N =", len(tmax))
    for u in (5.36, 13.5, 31.7, 50.1, 79.0):
        k = int(np.argmin(abs(th - u))); c = chi[:, k]; ex = tmax >= th[k]
        print(f"  u={th[k]:5.1f}  P(max>=u)={ex.mean():.4f}  E[chi]={c.mean():.4f}  ratio={c.mean()/max(ex.mean(),1e-9):.2f}"
              f"  P(chi>=1 | max>=u)={(c[ex]>=1).mean() if ex.any() else np.nan:.2f}  P(chi!=0 | max<u)={(c[~ex]!=0).mean():.3f}")
