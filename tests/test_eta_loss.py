"""η-learning baseline (Chang & Sapsis 2026; EXPERIMENTS G2, DECISIONS §51): known answers."""
import numpy as np
import pytest
import torch
from scipy.stats import expon, genpareto

from src.losses.eta import ReferenceTail, TailSet, fit_gpd, select_tail, tilted_w1

XI, SIGMA = 0.2, 5.0


def _gpd(n, seed=0):
    return genpareto.rvs(XI, scale=SIGMA, size=n, random_state=seed)


# ---- (a) GPD maximum likelihood -----------------------------------------------------------
def test_gpd_fit_recovers_parameters():
    xi, sigma = fit_gpd(_gpd(200_000))
    assert abs(xi - XI) < 0.02 and abs(sigma / SIGMA - 1) < 0.02


def test_gpd_fit_right_truncated_recovers_parameters():
    upper = genpareto.ppf(0.95, XI, scale=SIGMA)            # 5% of the law lies above the truncation point
    y = _gpd(400_000, seed=1)
    y = y[y < upper]
    xi, sigma = fit_gpd(y, upper=upper)
    assert abs(xi - XI) < 0.03 and abs(sigma / SIGMA - 1) < 0.03
    xi_naive, _ = fit_gpd(y)                                 # ignoring the truncation biases the tail light
    assert xi_naive < XI - 0.1


# ---- (b) reference quantiles ----------------------------------------------------------------
Q = np.array([0.975, 0.99, 0.995, 0.999, 0.9999])


def test_reference_gpd_matches_analytic_tail():
    # A GPD population is GPD above any threshold, so the fitted tail must reproduce its quantiles.
    ref = ReferenceTail.from_gpd(_gpd(400_000, seed=2), q0=0.95)
    np.testing.assert_allclose(ref.quantile(Q), genpareto.ppf(Q, XI, scale=SIGMA), rtol=0.03)


def test_reference_truncated_gpd_extrapolates_population_tail():
    # Labelled data = the population below the cut (the cut arm). Without the count of removed rows, the fit must
    # recover the population exceedance probability a = 1 - q_min and the quantiles near the cut, and place mass
    # above the cut. Far above it the truncated fit only sees u0..cut, so its shape scatters (seeds 3-8: xi 0.22-0.31
    # against 0.2, q = 0.9999 off by +5% to +55%); that spread is the method's, not a bug, and is not asserted.
    pop = _gpd(400_000, seed=3)
    cut = genpareto.ppf(0.99, XI, scale=SIGMA)
    ref = ReferenceTail.from_gpd(pop[pop < cut], q0=0.95, upper=cut)
    u0 = np.quantile(pop[pop < cut], 0.95)
    assert 1 - ref.q_min == pytest.approx(genpareto.sf(u0, XI, scale=SIGMA), rel=0.05)
    q = np.array([0.975, 0.99])
    np.testing.assert_allclose(ref.quantile(q), genpareto.ppf(q, XI, scale=SIGMA), rtol=0.10)
    assert ref.quantile(np.array([0.995]))[0] > cut


def test_gpd_fit_xi_cap_binds_and_profiles_sigma():
    y = _gpd(200_000, seed=11)
    xi, sigma = fit_gpd(y, xi_max=0.1)                       # MLE ~0.2 > cap: xi pinned at the cap
    assert xi == 0.1
    s = np.linspace(0.9 * sigma, 1.1 * sigma, 41)            # sigma is the profile optimum at xi = 0.1
    nll = [-genpareto.logpdf(y, 0.1, scale=v).sum() for v in s]
    assert abs(s[int(np.argmin(nll))] / sigma - 1) < 0.01
    assert fit_gpd(y, xi_max=0.5) == fit_gpd(y)              # a cap above the MLE changes nothing


def test_reference_reports_binding_cap():
    pop = _gpd(400_000, seed=12)
    cut = genpareto.ppf(0.99, XI, scale=SIGMA)
    ref = ReferenceTail.from_gpd(pop[pop < cut], q0=0.95, upper=cut, xi_max=0.1)
    assert "xi=0.100" in ref.desc and "cap 0.1 binding" in ref.desc
    free = ReferenceTail.from_gpd(pop, q0=0.95, xi_max=0.5)
    assert "binding" not in free.desc and "cap 0.5" in free.desc


def test_reference_refuses_levels_below_the_fitted_tail():
    ref = ReferenceTail.from_gpd(_gpd(100_000, seed=4), q0=0.95)
    with pytest.raises(ValueError):
        ref.quantile(np.array([0.9]))


def test_reference_empirical_is_numpy_quantile():
    x = _gpd(10_000, seed=5)
    ref = ReferenceTail.empirical(x)
    np.testing.assert_allclose(ref.quantile(Q), np.quantile(x, Q))


# ---- (c) tail-tilted W1 ---------------------------------------------------------------------
class _Law:
    def __init__(self, ppf):
        self.quantile = ppf


def test_tilted_w1_shift():
    # F1^-1 - F2^-1 = c at every level, so the tilted W1 is c.
    x = expon.rvs(size=400_000, random_state=6) + 3.0
    assert abs(tilted_w1(x, _Law(expon.ppf), tau=0.975) - 3.0) < 0.1


def test_tilted_w1_scale_closed_form():
    # 2E vs E: |F1^-1 - F2^-1| = -ln(1-q); (1/(1-tau)) * int_tau^1 -ln(1-q) dq = 1 - ln(1-tau).
    tau = 0.975
    x = 2.0 * expon.rvs(size=400_000, random_state=7)
    assert tilted_w1(x, _Law(expon.ppf), tau=tau) == pytest.approx(1 - np.log(1 - tau), rel=0.03)


def test_tilted_w1_torch_matches_numpy():
    x = _gpd(5_000, seed=8)
    law = _Law(lambda q: genpareto.ppf(q, XI, scale=SIGMA))
    assert float(tilted_w1(torch.tensor(x), law, tau=0.9)) == pytest.approx(tilted_w1(x, law, tau=0.9))


# ---- (d) tail-set selection -----------------------------------------------------------------
def test_select_tail_levels_and_ranks():
    rng = np.random.default_rng(9)
    m = rng.permutation(1000).astype(float)
    idx, q = select_tail(torch.tensor(m), tau=0.975)
    # level of rank r (1 = largest) is 1 - (r - 0.5)/n; q >= 0.975 keeps ranks 1..25
    assert len(idx) == 25
    np.testing.assert_array_equal(np.sort(m[idx.numpy()])[::-1], np.arange(999, 974, -1))
    order = np.argsort(-m[idx.numpy()])
    np.testing.assert_allclose(q.numpy()[order], 1 - (np.arange(1, 26) - 0.5) / 1000)


class _Pool(torch.utils.data.Dataset):
    """Inputs whose maximum is known: patch i holds the value v_i at one pixel."""

    def __init__(self, n=400, seed=10):
        self.v = torch.tensor(np.random.default_rng(seed).permutation(n), dtype=torch.float32)

    def __len__(self):
        return len(self.v)

    def __getitem__(self, i):
        x = torch.zeros(2, 8, 8)
        x[0, 3, 4] = self.v[i]
        return x, torch.zeros(1, 8, 8), torch.zeros(3, 4)


class _Copy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(()))

    def forward(self, x):
        return self.w * x[:, 0:1]


def test_tail_set_refresh_and_loss():
    pool = _Pool()
    ref = _Law(lambda q: np.full_like(q, 1000.0))
    ts = TailSet(pool, ref, tau=0.95, pool_size=len(pool), tail_batch=8, num_workers=0, seed=0)
    model = _Copy()
    ts.refresh(model, decode=lambda y: y, device="cpu")
    # the whole pool is the subpool, so the tail set is the top 5% of v: 380..399
    assert sorted(ts.x[:, 0].amax(dim=(1, 2)).tolist()) == list(range(380, 400))
    assert model.training                                       # refresh restores train mode
    loss = ts.loss(model, decode=lambda y: y)
    assert 600 <= float(loss) <= 620                            # mean |v - 1000| over v in 380..399
    loss.backward()
    assert model.w.grad is not None and float(model.w.grad) < 0  # raising the maxima lowers the loss


def test_tail_set_refresh_reports_staleness():
    pool = _Pool()
    ref = _Law(lambda q: np.full_like(q, 1000.0))
    ts = TailSet(pool, ref, tau=0.95, pool_size=len(pool), tail_batch=8, num_workers=0, seed=0)
    model = _Copy()
    ts.refresh(model, decode=lambda y: y, device="cpu")
    assert "stale_shift" not in ts.last and ts.last["seconds"] >= 0
    ts.refresh(model, decode=lambda y: y, device="cpu")         # unchanged model: nothing moved
    assert ts.last["stale_shift"] == 0 and ts.last["stale_still_tail"] == 1
    with torch.no_grad():
        model.w.fill_(2.0)                                       # every maximum doubles: shift = mean(380..399)
    ts.refresh(model, decode=lambda y: y, device="cpu")
    assert ts.last["stale_shift"] == pytest.approx(389.5) and ts.last["stale_still_tail"] == 1
