from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_escape import combine, course_rates


def test_course_rates_use_previous_days_actual_course_and_exhibition_today():
    entries = pl.DataFrame(
        dict(
            race_id=[1, 2, 3, 4, 5],
            entry_number=[1, 1, 1, 1, 1],
            race_date=[date(2025, 1, d) for d in (1, 2, 2, 3, 4)],
            racer_number=[10, 10, 10, 10, 11],
            exhibition_course=[1, 2, 2, None, 2],
            finish_place=[2, 3, 3, 2, 1],
            is_trainable=[True] * 5,
        )
    )
    results = entries.select("race_id", "entry_number").with_columns(
        actual_course=pl.Series([2, 1, 2, 1, 2])
    )
    rates = course_rates(entries.reverse(), results)
    assert rates["personal_n"].to_list() == [0, 1, 1, 1, 0]
    assert rates["personal_2"].to_list() == [0, 1, 1, 0, 0]
    assert rates["personal_3"].to_list() == [0, 0, 0, 1, 0]
    assert rates["edge2"][1] > 0 and rates["edge3"][3] > 0
    assert rates["rate2"][1] == rates["rate2"][2]
    assert rates["edge2"][4] == 0
    changed = results.with_columns(
        actual_course=pl.when(pl.col("race_id") > 1).then(5).otherwise(2)
    )
    assert course_rates(entries, changed).head(3).equals(rates.head(3))


def test_escape_blend_preserves_winner_and_zero_probability():
    rng = np.random.default_rng(10)
    p = rng.dirichlet(np.ones(120), size=4)
    s = rng.dirichlet(np.ones(5), size=(4, 6))
    t = rng.dirichlet(np.ones(4), size=(4, 6, 5))
    q = rng.random((4, 6))
    np.testing.assert_allclose(combine(p, (s, t), q * 0, 1, 1), p)
    np.testing.assert_allclose(combine(p, (s, t), q, 0, 0), p)
    result = combine(p, (s, t), q, 0.3, 0.5)
    np.testing.assert_allclose(result.reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2))
    with pytest.raises(ValueError):
        combine(p, (s, t), q, 2, 0.5)
