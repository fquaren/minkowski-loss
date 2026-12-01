"""Two statistics no loss enforces (EXPERIMENTS G4; Chang & Sapsis SI eqs. 12-13), predicted vs observed, per
table row, at the levels at and above the 50.1 cut.

  m(t)  conditional mean: mean of the pixels >= t, over the patches where some pixel reaches t (members pooled).
        Ratio of medians pred / obs: > 1 means the model's exceedances are too intense where it has them.
  c(t)  coverage: share of the patch's rain mass in pixels >= t, over the wet patches (members pooled).
        Ratio of means pred / obs: < 1 means too little of the mass sits above t.
Reads ts_* arrays from v4adv_val{ext,sub}_tab, else _tab_ts (the re-evals of rows that predate them).

    python3 scripts/analysis/two_stats.py [--evals <dir>] [--out <dir>]
"""
import argparse
import os

import numpy as np

EVALS = "/work/fquareng/ch2/minkowski-loss/.claude/worktrees/radar-day-exclusion/eval_results/extremes"
LEVELS = [50.1, 79.0, 125.0, 198.0]


def arrays(evals, sub, tag):
    for d in (f"{evals}/v4adv_val{sub}_tab/{tag}", f"{evals}/v4adv_val{sub}_tab_ts/{tag}"):
        p = f"{d}/extremes_arrays.npz"
        if os.path.isfile(p) and not os.path.isfile(f"{d}/INVALID.txt"):
            z = np.load(p)
            if "ts_cover_pred" in z.files:
                return z
    return None


def row_stats(z):
    lv = z["ts_levels"].astype(np.float64)
    out = {}
    for t in LEVELS:
        k = int(np.argmin(np.abs(lv - t)))          # float32 levels
        mp, mo = z["ts_cmean_pred"][..., k].ravel(), z["ts_cmean_obs"][:, k]
        cp, co = z["ts_cover_pred"][..., k].ravel(), z["ts_cover_obs"][:, k]
        mp, mo, cp, co = (a[np.isfinite(a)] for a in (mp, mo, cp, co))
        out[t] = {"m_ratio": np.median(mp) / np.median(mo) if mp.size and mo.size else np.nan,
                  "c_ratio": cp.mean() / co.mean() if cp.size and co.mean() > 0 else np.nan,
                  "n_obs": int(mo.size)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evals", default=EVALS)
    ap.add_argument("--out", default=f"{EVALS}/../tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sub in ("ext", "sub"):
        tags = sorted({t for s in ("_tab", "_tab_ts") if os.path.isdir(f"{a.evals}/v4adv_val{sub}{s}")
                       for t in os.listdir(f"{a.evals}/v4adv_val{sub}{s}") if not t.startswith(".")})
        lines = [f"# m(t) and c(t), pred / obs, v4adv_val{sub} (members pooled)", "",
                 "| row | " + " | ".join(f"m {t:g} | c {t:g}" for t in LEVELS) + " |",
                 "|---|" + "---|---|" * len(LEVELS)]
        missing, nobs = [], None
        for tag in tags:
            z = arrays(a.evals, sub, tag)
            if z is None:
                missing.append(tag)
                continue
            r = row_stats(z)
            nobs = {t: r[t]["n_obs"] for t in LEVELS}
            lines.append(f"| {tag} | " + " | ".join(f"{r[t]['m_ratio']:.2f} | {r[t]['c_ratio']:.2f}" for t in LEVELS) + " |")
        lines += ["", f"Observed patches reaching each level: {nobs}.",
                  f"No ts arrays yet: {', '.join(missing) if missing else 'none'}."]
        path = f"{a.out}/two_stats_val{sub}.md"
        open(path, "w").write("\n".join(lines) + "\n")
        print(f"wrote {path} ({len(tags) - len(missing)} rows, {len(missing)} pending)")


if __name__ == "__main__":
    main()
