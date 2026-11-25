"""η-learning baseline (Chang & Sapsis 2026, doi:10.1038/s41467-026-76811-x; EXPERIMENTS G2, DECISIONS §51).

Objective (their Methods eq. 15): MSE + lambda * (1/(1-tau)) * int_tau^1 |F^-1_pred(q) - F^-1_nu0(q)| dq, where the
observable is the patch maximum g(u) = max over pixels (mm in 1 h), F_pred is its law over the input population
under the model and nu0 a reference law for it.

Inputs (researcher, 2026-11-25, "their setting"):
- *Pool* = the inputs of ETA_POOL_METADATA_FILE (the FULL train list in both arms). In the cut arm the removed
  tile-hours (target max >= 50.1 mm) enter only as unlabelled inputs, like η's long low-resolution record. The
  dataset class loads their targets with the inputs, but this module never uses them: only X is kept.
- *nu0* (ETA_REFERENCE): "gpd" (default) is a GPD fitted to the arm's labelled patch maxima (4th column of
  TRAIN_METADATA_FILE) above their q0 quantile, right-truncated at ETA_TRUNCATE_AT when set (cut arm: the labelled
  list holds no maximum >= 50.1, so the likelihood is f / F(upper)). The population exceedance probability of u0 is
  solved from the fit, a = r / (1 - t + r t), r = labelled exceedance fraction, t = P(M > upper | M > u0); no count
  of the removed rows is used. ETA_GPD_XI_MAX caps the shape (cut arm 0.2, sensitivity 0.1 / 0.3; the cut-list
  MLE is 0.82, far too heavy, EXPERIMENTS G2). "empirical" is the oracle: the empirical law of the pool list's maxima (their
  "ideal nu0", which in the cut arm leaks the removed extremes).

Training (their Algorithm 1, IICT, on a random subpool): every ETA_REFRESH_STEPS steps, ETA_POOL_SIZE pool inputs are
drawn, the model's patch maxima ranked, and the inputs at levels q >= tau cached with their targets F^-1_nu0(q); each
step adds mean |max(pred(x_i)) - F^-1_nu0(q_i)| over ETA_TAIL_BATCH cached inputs. Patch maxima are read from the list
files, never from the store's (unpacked) `max_rate` array.
"""
from __future__ import annotations

import json
import time
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import genpareto
from torch.utils.data import DataLoader, Subset


def fit_gpd(y, upper=None, xi_max=None):
    """MLE (xi, sigma) of a GPD for exceedances y >= 0, optionally right-truncated at `upper` (same origin as y).

    xi_max caps the shape: if the MLE lies above it, xi is fixed at the cap and sigma is its profile optimum. On the
    cut list the truncated MLE sits far above any plausible cap (xi 0.82; fixing 0.2 costs 84 log-likelihood
    units), so there the cap is a choice of xi from outside the data (researcher, 2026-11-25)."""
    y = np.asarray(y, dtype=np.float64)
    n = len(y)

    def nll(p):
        xi, sigma = p[0], np.exp(p[1])
        lp = genpareto.logpdf(y, xi, scale=sigma)
        if not np.all(np.isfinite(lp)):
            return 1e300
        v = -lp.sum()
        if upper is not None:
            F = genpareto.cdf(upper, xi, scale=sigma)
            if not F > 0:
                return 1e300
            v += n * np.log(F)
        return v

    m = y.mean()
    res = minimize(nll, x0=[0.1, np.log(0.9 * m)], method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
    xi, sigma = float(res.x[0]), float(np.exp(res.x[1]))
    if xi_max is not None and xi > xi_max:
        ls = np.log(sigma)
        prof = minimize_scalar(lambda v: nll([xi_max, v]), bounds=(ls - 3.0, ls + 3.0), method="bounded",
                               options={"xatol": 1e-8})
        xi, sigma = float(xi_max), float(np.exp(prof.x))
    return xi, sigma


class ReferenceTail:
    """Quantile function of nu0, defined for levels q >= q_min."""

    def __init__(self, ppf, desc, q_min=0.0):
        self._ppf, self.desc, self.q_min = ppf, desc, float(q_min)

    def quantile(self, q):
        q = np.asarray(q, dtype=np.float64)
        if np.any(q < self.q_min - 1e-12):
            raise ValueError(f"nu0 ({self.desc}) is defined for q >= {self.q_min:.4f}, asked for {q.min():.4f}")
        return self._ppf(q)

    @classmethod
    def from_gpd(cls, maxima, q0=0.95, upper=None, xi_max=None):
        m = np.asarray(maxima, dtype=np.float64)
        u0 = float(np.quantile(m, q0))
        y = m[m > u0] - u0
        xi, sigma = fit_gpd(y, upper=None if upper is None else float(upper) - u0, xi_max=xi_max)
        r = len(y) / len(m)
        t = 0.0 if upper is None else float(genpareto.sf(float(upper) - u0, xi, scale=sigma))
        a = r / (1.0 - t + r * t)

        def ppf(q):
            return u0 + genpareto.ppf((q - (1.0 - a)) / a, xi, scale=sigma)

        kind = "gpd" if upper is None else f"gpd-trunc@{float(upper):g}"
        if xi_max is not None:
            kind += f" (xi cap {float(xi_max):g}{' binding' if xi == float(xi_max) else ''})"
        desc = f"{kind} xi={xi:.3f} sigma={sigma:.3g} u0={u0:.3g} a={a:.4g} (n={len(m)}, n_exc={len(y)})"
        return cls(ppf, desc, q_min=1.0 - a)

    @classmethod
    def empirical(cls, maxima):
        m = np.asarray(maxima, dtype=np.float64)
        return cls(lambda q: np.quantile(m, q), f"empirical (n={len(m)}, max {m.max():.4g})")


def tilted_w1(x, ref, tau):
    """(1/(1-tau)) * int_tau^1 |F^-1_x(q) - F^-1_ref(q)| dq from a sample x (numpy -> float, torch -> tensor).

    The sorted sample is the monotone (optimal) coupling: the i-th smallest of n sits at level (i - 0.5)/n."""
    n = len(x)
    q = (np.arange(1, n + 1) - 0.5) / n
    keep = q >= tau
    target = ref.quantile(q[keep])
    if torch.is_tensor(x):
        xs = torch.sort(x.flatten())[0][torch.as_tensor(keep, device=x.device)]
        return (xs - torch.as_tensor(target, dtype=xs.dtype, device=xs.device)).abs().mean()
    xs = np.sort(np.asarray(x, dtype=np.float64))[keep]
    return float(np.abs(xs - target).mean())


def select_tail(m, tau):
    """Indices of the values at levels q >= tau, with their levels; rank r = 1 is the largest, q = 1 - (r - 0.5)/n."""
    n = len(m)
    order = torch.argsort(m, descending=True)
    q = 1.0 - (torch.arange(1, n + 1, dtype=torch.float64) - 0.5) / n
    keep = q >= tau
    return order[keep], q[keep]


class TailSet(nn.Module):
    """Tail inputs of a random subpool, refreshed from the current model (their Algorithm 2)."""

    def __init__(self, pool, ref, tau, pool_size, tail_batch, num_workers=2, seed=0, batch_size=256):
        super().__init__()
        self.pool, self.ref, self.tau = pool, ref, float(tau)
        self.pool_size, self.tail_batch = int(pool_size), int(tail_batch)
        self.num_workers, self.batch_size = int(num_workers), int(batch_size)
        self.rng = np.random.default_rng(seed)
        self.x = self.target = None
        self.last = {}

    def forward(self, *args, **kwargs):
        raise RuntimeError("the eta loss runs through TailSet.refresh / TailSet.loss in the trainer, not per batch")

    def _loader(self, idx):
        kw = dict(multiprocessing_context="spawn") if self.num_workers > 0 else {}
        return DataLoader(Subset(self.pool, [int(i) for i in idx]), batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, pin_memory=False, persistent_workers=False, **kw)

    @torch.no_grad()
    def refresh(self, model, decode, device, amp=False):
        t0 = time.time()
        was_training = model.training
        model.eval()
        dev = torch.device(device)
        prev = None
        if self.x is not None:   # staleness of the outgoing set: its maxima now vs when it was selected
            prev = torch.cat([decode(model(self.x[i:i + self.batch_size])[:, 0:1].float()).amax(dim=(1, 2, 3))
                              for i in range(0, len(self.x), self.batch_size)]).cpu()
        n = min(self.pool_size, len(self.pool))
        sub = self.rng.choice(len(self.pool), n, replace=False)
        maxima = []
        for X, *_ in self._loader(sub):                       # targets of the pool are discarded here
            with torch.autocast(dev.type, enabled=amp):
                y = model(X.to(dev))
            maxima.append(decode(y[:, 0:1].float()).amax(dim=(1, 2, 3)).cpu())
        m = torch.cat(maxima)
        idx, q = select_tail(m, self.tau)
        chosen = sub[idx.numpy()]
        self.x = torch.cat([X for X, *_ in self._loader(chosen)]).to(dev)
        self.target = torch.as_tensor(self.ref.quantile(q.numpy()), dtype=torch.float32, device=dev)
        self.last = {"n_pool": n, "n_tail": len(chosen), "pred_max_tail": float(m[idx].mean()),
                     "target_tail": float(self.target.mean()), "w1_tail": float((m[idx].double()
                     - torch.as_tensor(self.ref.quantile(q.numpy()))).abs().mean())}
        if prev is not None:
            # still_tail: share of the outgoing set above the new tau cutoff (a fresh subpool of the same population)
            self.last.update(stale_shift=float((prev - self.sel_max).mean()),
                             stale_still_tail=float((prev >= m[idx].min()).float().mean()))
        self.sel_max = m[idx]
        self.last["seconds"] = round(time.time() - t0, 1)
        model.train(was_training)

    def loss(self, model, decode):
        k = min(self.tail_batch, len(self.x))
        j = torch.as_tensor(self.rng.choice(len(self.x), k, replace=False), device=self.x.device)
        m = decode(model(self.x[j])[:, 0:1]).amax(dim=(1, 2, 3))
        return (m.float() - self.target[j]).abs().mean()


def _list_maxima(path):
    import pandas as pd
    return pd.read_csv(path, header=None, usecols=[3]).iloc[:, 0].to_numpy(dtype=np.float64)


def build_eta(config, device):
    """The TailSet for STRUCTURAL_LOSS: eta, and a description for the startup log line."""
    from src.data.datasets import DeterministicSRDataset
    from src.utils import load_scaler_val

    tau = float(config.get("ETA_TAU", 0.975))
    pool_file = config["ETA_POOL_METADATA_FILE"]
    kind = config.get("ETA_REFERENCE", "gpd")
    upper = config.get("ETA_TRUNCATE_AT")
    if kind == "gpd":
        ref = ReferenceTail.from_gpd(_list_maxima(config["TRAIN_METADATA_FILE"]),
                                     q0=float(config.get("ETA_GPD_Q0", 0.95)), upper=upper,
                                     xi_max=config.get("ETA_GPD_XI_MAX"))
    elif kind == "empirical":
        ref = ReferenceTail.empirical(_list_maxima(pool_file))
    else:
        raise ValueError(f"unknown ETA_REFERENCE {kind!r}; expected gpd or empirical")
    if ref.q_min > tau:
        raise ValueError(f"ETA_TAU {tau} lies below the fitted tail (q >= {ref.q_min:.4f}); lower ETA_GPD_Q0")

    with open(config["DEM_STATS"]) as f:
        d = json.load(f)
    pool = DeterministicSRDataset(config["PREPROCESSED_DATA_DIR"], pool_file,
                                  (float(d["dem_mean"]), float(d["dem_std"])), load_scaler_val(config),
                                  split="train", topology_mode=config.get("TOPOLOGY_MODE", "euler"))
    ts = TailSet(pool, ref, tau, pool_size=int(config.get("ETA_POOL_SIZE", 16384)),
                 tail_batch=int(config.get("ETA_TAIL_BATCH", 32)),
                 num_workers=int(config.get("ETA_POOL_WORKERS", 2)), seed=int(config.get("SEED", 0)))
    ts.refresh_steps = int(config.get("ETA_REFRESH_STEPS", 500))
    desc = (f"[nu0 {ref.desc}, tau {tau:g}, pool {os.path.basename(pool_file)} ({len(pool)} rows, subpool "
            f"{ts.pool_size}), refresh every {ts.refresh_steps} steps, tail batch {ts.tail_batch}]")
    return ts, desc
