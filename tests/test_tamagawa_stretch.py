import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_stretch import boat_effects, design, reversals


def test_reversal_requires_observed_st_order_and_classified_finish():
    st = np.tile([0.15, 0.18, 0.12, 0.16, 0.17, 0.18], (6, 1))
    course = np.tile(np.arange(1.0, 7), (6, 1))
    finish = np.tile([2.0, 1, 3, 4, 5, 6], (6, 1))
    st[1, 1] = 0.15
    st[2, 1] = np.nan
    course[3, 1] = 3
    finish[4, 0] = 7
    st[5, 0] = -0.01
    labels = reversals(st, course, finish)
    np.testing.assert_equal(labels[:, 0], [1, 0, np.nan, np.nan, np.nan, np.nan])
    assert labels[0, 1] == 0


def test_relative_exhibition_uses_pre_race_data_only():
    f = pl.DataFrame(
        dict(race_id=1, entry_number=range(1, 7), **{k: np.ones(6) for k in BASE + TIMES})
    )
    z = np.full((1, 22), 0.2)
    base, x = design(f, z)
    changed = f.with_columns(straight_time_sec=pl.Series([7.0, 6.8, 7.0, 7.0, 7.0, 7.0]))
    control, extra = design(changed, z)
    np.testing.assert_allclose(control, base)
    assert x[0, 0, 0] == 0 and extra[0, 0, 0] > 0 and extra[0, 1, 0] < 0
    np.testing.assert_allclose(
        design(changed.with_columns(actual_st=pl.lit(0.5), finish_place=pl.lit(2)), z)[1], extra
    )
    effects = boat_effects(np.zeros((1, 5)), np.ones((1, 5)), extra)
    np.testing.assert_allclose(effects[:, 1:, :10], effects[:, :-1, 10:])
    np.testing.assert_allclose(effects[:, 0, :10], 0)
    np.testing.assert_allclose(effects[:, 5, 10:], 0)
