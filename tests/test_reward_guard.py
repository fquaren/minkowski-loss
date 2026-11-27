"""Per-epoch guard of the FM reward fine-tune: a run whose reward or guard values are non-finite must stop.

pixeltw_cut_s42 (2026-11-26) went NaN at step ~45 and trained 10 epochs: NaN > bound is False, so no guard tripped
and the queue evaluated a NaN model (EXPERIMENTS G3).
"""
import math

from src.trainers.reward_finetune import guard_trips


def test_finite_values_inside_the_bounds_pass():
    assert guard_trips(1.4, 0.9, 0.01, aniso_max=1.85, peak_max=1.15) == []


def test_bounds_still_trip():
    t = guard_trips(1.9, 1.2, 0.01, aniso_max=1.85, peak_max=1.15)
    assert len(t) == 2 and t[0].startswith("anisotropy") and t[1].startswith("peak ratio")


def test_nan_trips():
    for args in [(math.nan, 0.9, 0.01), (1.4, math.nan, 0.01), (1.4, 0.9, math.nan), (1.4, 0.9, math.inf)]:
        t = guard_trips(*args, aniso_max=1.85, peak_max=1.15)
        assert len(t) == 1 and t[0].startswith("non-finite"), args


def test_infinite_bounds_still_catch_nan():
    # bounds are inf when the guard is off; a NaN run must still stop
    assert guard_trips(math.nan, math.nan, math.nan, aniso_max=math.inf, peak_max=math.inf)
