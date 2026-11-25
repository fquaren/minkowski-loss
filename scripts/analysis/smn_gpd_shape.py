"""GPD shape of hourly precipitation at SwissMetNet gauges: an estimate of xi independent of the radar data.

Purpose (EXPERIMENTS G2, η baseline): the cut-arm reference nu0 caps the GPD shape at 0.2 (sensitivity 0.1 / 0.3),
because the truncated fit on the cut list cannot identify xi. This script gives that cap a source outside the radar
data: per station, peaks-over-threshold on the hourly totals (the `1h` rows), runs-declustered with a 24 h gap, GPD
fitted by src.losses.eta.fit_gpd. It reports the station distribution of xi and a pooled estimate with one common
xi and a scale per station, with a block bootstrap over calendar years (the same years for every station, so
cross-station dependence is kept).

    python3 scripts/analysis/smn_gpd_shape.py --out logs/smn_gpd_shape
"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import genpareto

from src.losses.eta import fit_gpd

SMN = "/home/fquareng/work/data/extremes/MCH/smn"


def load_hourly(path):
    d = pd.read_csv(path, usecols=["time", "precip_mm", "res"])
    d = d[d.res == "1h"]
    s = pd.Series(d.precip_mm.to_numpy(float), index=pd.to_datetime(d.time)).sort_index()
    return s[~s.index.duplicated()]


def cluster_peaks(s, u, gap_h=24):
    """Maxima of runs of exceedances of u, a new cluster starting after more than gap_h hours below u."""
    e = s[s > u]
    if len(e) == 0:
        return e
    new = np.r_[True, np.diff(e.index.values).astype("timedelta64[h]").astype(int) > gap_h]
    cid = np.cumsum(new)
    idx = e.groupby(cid).idxmax().to_numpy()
    return e.loc[idx]


def station(args):
    path, q, months = args
    s = load_hourly(path).dropna()
    if months:
        s = s[s.index.month.isin(months)]
    years = s.index.year.value_counts()
    full = years[years >= (0.8 * 2208 if months else 0.8 * 8760)].index    # years >= 80% complete
    s = s[s.index.year.isin(full)]
    if len(full) < 10:
        return None
    u = float(np.quantile(s.to_numpy(), q))
    if u <= 0.1:
        return None
    pk = cluster_peaks(s, u)
    if len(pk) < 30:
        return None
    xi, sigma = fit_gpd(pk.to_numpy() - u)
    return dict(stn=os.path.basename(path)[4:-7], n_years=len(full), u=u, n=len(pk), xi=xi, sigma=sigma,
                max=float(s.max()), exc=(pk.to_numpy() - u).tolist(), yr=pk.index.year.tolist())


def pooled_xi(stns, grid):
    """Profile log-likelihood of a common xi, sigma optimised per station."""
    ll = np.zeros(len(grid))
    for st in stns:
        y = np.asarray(st["exc"])
        if len(y) == 0:
            continue
        ls0 = np.log(y.mean())
        for k, xi in enumerate(grid):
            r = minimize_scalar(lambda v: -genpareto.logpdf(y, xi, scale=np.exp(v)).sum(),
                                bounds=(ls0 - 3, ls0 + 3), method="bounded")
            ll[k] -= r.fun
    return grid[int(np.argmax(ll))], ll


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--q", type=float, nargs="+", default=[0.998, 0.999, 0.9995])
    p.add_argument("--n_boot", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f"{SMN}/smn_*.csv.gz"))
    grid = np.round(np.arange(-0.1, 0.5001, 0.01), 3)
    rng = np.random.default_rng(0)
    summary = {}
    for season, months in [("all", None), ("JJA", [6, 7, 8])]:
        for q in a.q:
            with ProcessPoolExecutor(a.workers) as ex:
                stns = [r for r in ex.map(station, [(f, q, months) for f in files]) if r is not None]
            if not stns:                                   # JJA at 0.9995: no station reaches 30 peaks
                print(f"{season}_q{q:g} no station with >= 30 peaks", flush=True)
                continue
            xs = np.array([st["xi"] for st in stns])
            xi_pool, _ = pooled_xi(stns, grid)
            years = sorted({y for st in stns for y in st["yr"]})
            reps = []
            for _ in range(a.n_boot):
                cnt = pd.Series(rng.choice(years, len(years), replace=True)).value_counts()
                bs = []
                for st in stns:
                    exc, yr = np.asarray(st["exc"]), np.asarray(st["yr"])
                    bs.append({"exc": np.concatenate([np.repeat(exc[yr == y], c) for y, c in cnt.items()]
                                                    or [np.zeros(0)])})
                reps.append(bs)
            with ProcessPoolExecutor(a.workers) as ex:
                boot = [r[0] for r in ex.map(pooled_xi, reps, [grid] * len(reps))]
            key = f"{season}_q{q:g}"
            summary[key] = dict(n_stations=len(stns), n_peaks_median=float(np.median([st["n"] for st in stns])),
                                xi_station_q25_50_75=np.percentile(xs, [25, 50, 75]).round(3).tolist(),
                                frac_station_xi_gt_0_2=float(np.mean(xs > 0.2)),
                                xi_pooled=float(xi_pool),
                                xi_pooled_boot_95=np.percentile(boot, [2.5, 97.5]).round(3).tolist())
            pd.DataFrame([{k: v for k, v in st.items() if k not in ("exc", "yr")} for st in stns]).to_csv(
                f"{a.out}/stations_{key}.csv", index=False)
            print(key, json.dumps(summary[key]), flush=True)
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
