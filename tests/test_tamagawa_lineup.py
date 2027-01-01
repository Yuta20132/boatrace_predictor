import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_lineup import reweight, start_inputs, start_labels


def test_wall_is_proxy_and_missing_times_are_unknown():
    st = np.tile([0.12, 0.17, 0.14, 0.20, 0.13, 0.13], (6, 1))
    course = np.tile(np.arange(1.0, 7), (6, 1))
    st[1, 2] = 0.13
    st[2, 1] = -0.01
    course[3, 1] = 3
    st[4, 3] = np.nan
    st[5, 0] = 0.11
    y = start_labels(st, course)
    np.testing.assert_equal(y[:, 0], [1, 0, 0, 0, np.nan, 0])
    assert y[0, 3] == 1 and np.isnan(y[4, 4])


def test_race_results_not_features():
    f = pl.DataFrame(
        dict(
            race_id=1,
            entry_number=range(1, 7),
            average_st=0.15,
            exhibition_st=0.12,
            exhibition_course=range(1, 7),
            flying_count=0,
            exhibition_time_sec=6.8,
            national_win_rate=5.5,
        )
    )
    recent = f.select("race_id", "entry_number").with_columns(
        **{
            f"{k}_{s}{w}": pl.lit(0.1)
            for w in [30, 60, 90]
            for k in ["all", "course"]
            for s in ["mean", "sd"]
        }
    )
    np.testing.assert_array_equal(
        start_inputs(f, recent),
        start_inputs(
            f.with_columns(actual_st=pl.lit(0.25), technique_label=pl.lit("逃げ")), recent
        ),
    )
    with pytest.raises(ValueError):
        start_inputs(f, recent.reverse())


def test_method_ratio_keeps_conditional_order():
    rng = np.random.default_rng(13)
    p = rng.dirichlet(np.ones(120), size=20)
    w = rng.dirichlet(np.ones(6), size=(20, 6))
    old, new = rng.dirichlet(np.ones(6), size=(2, 20))
    np.testing.assert_allclose(reweight(p, w, old, new, 0), p)
    np.testing.assert_allclose(reweight(p, w, old, old, 1), p)
    q = reweight(p, w, old, new, 0.5).reshape(-1, 6, 20)
    np.testing.assert_allclose(q.sum((1, 2)), 1)
    r = p.reshape(q.shape)
    np.testing.assert_allclose(q / q.sum(2, keepdims=True), r / r.sum(2, keepdims=True))
