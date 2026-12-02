"""Known answers for loghann_radial_power_spectrum (the spectral loss's own space)."""
import math

import torch

from src.evaluation.training_metrics import compute_radial_power_spectrum, loghann_radial_power_spectrum
from src.losses.competing import hann2d


def test_matches_manual_log1p_hann():
    x = torch.rand(3, 1, 32, 32) * 40.0
    lx = torch.log1p(x)
    ref = compute_radial_power_spectrum(lx * hann2d(32, 32, lx))
    assert torch.allclose(loghann_radial_power_spectrum(x), ref, rtol=1e-5, atol=1e-6)


def test_peak_at_the_imposed_wavenumber():
    # log1p(field) = 2 + cos(2 pi k0 x / W): after the log, all power away from DC sits near |k| = k0 / W
    H = W = 64; k0 = 8
    xx = torch.arange(W).float().view(1, 1, 1, W).expand(1, 1, H, W)
    field = torch.expm1(2.0 + torch.cos(2 * math.pi * k0 * xx / W))
    spec = loghann_radial_power_spectrum(field)[0]
    n_bins = spec.numel()
    expected = int((k0 / W) / math.sqrt(0.5) * (n_bins - 1))   # bin index rule of compute_radial_power_spectrum
    peak = int(torch.argmax(spec[3:])) + 3                       # skip the DC / taper leakage bins
    assert abs(peak - expected) <= 1, (peak, expected)


def test_ratio_invariant_to_constant_scale_in_log_space():
    # the loss space is log1p / max_val; a constant factor on the log field cancels in model / observation ratios
    x, y = torch.rand(2, 1, 32, 32) * 30, torch.rand(2, 1, 32, 32) * 30
    lx, ly = torch.log1p(x), torch.log1p(y)
    r1 = loghann_radial_power_spectrum(x) / loghann_radial_power_spectrum(y)
    c = 1 / 6.42
    r2 = compute_radial_power_spectrum(c * lx * hann2d(32, 32, lx)) / compute_radial_power_spectrum(c * ly * hann2d(32, 32, ly))
    assert torch.allclose(r1, r2, rtol=1e-4)
