"""Known answers for threshold_stats (EXPERIMENTS G4, Chang & Sapsis SI eqs. 12-13): the per-field conditional
mean m(t) and magnitude-weighted coverage c(t)."""

import numpy as np

from src.evaluation.tail_metrics import threshold_stats


def test_hand_example():
    x = np.array([[[0.0, 10.0], [60.0, 100.0]]])            # one 2x2 field, total 170
    m, c = threshold_stats(x, [5.0, 50.0, 100.0, 200.0])
    np.testing.assert_allclose(m[0, :3], [170 / 3, 80.0, 100.0])
    assert np.isnan(m[0, 3])                                 # no pixel reaches 200
    np.testing.assert_allclose(c[0], [1.0, 160 / 170, 100 / 170, 0.0])


def test_dry_field_is_nan_coverage():
    m, c = threshold_stats(np.zeros((1, 4, 4)), [0.1, 50.0])
    assert np.isnan(m).all() and np.isnan(c).all()


def test_prediction_equal_to_target_gives_identical_arrays():
    rng = np.random.default_rng(0)
    y = rng.gamma(0.3, 20.0, (5, 16, 16))
    lv = [0.1, 20.2, 50.1, 79.0]
    for a, b in zip(threshold_stats(y, lv), threshold_stats(y.copy(), lv)):
        np.testing.assert_array_equal(a, b)


def test_leading_axes_match_per_field_loop():
    rng = np.random.default_rng(1)
    x = rng.gamma(0.3, 20.0, (3, 4, 8, 8))                   # [M, B, H, W]
    lv = [1.0, 30.0, 60.0]
    m, c = threshold_stats(x, lv)
    assert m.shape == c.shape == (3, 4, 3)
    for i in range(3):
        for j in range(4):
            f = x[i, j]
            for k, t in enumerate(lv):
                sel = f[f >= t]
                np.testing.assert_allclose(m[i, j, k], sel.mean() if sel.size else np.nan)
                np.testing.assert_allclose(c[i, j, k], sel.sum() / f.sum())
