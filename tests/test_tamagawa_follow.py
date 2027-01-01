from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_follow import Follow, courses, design, outside_probabilities


def test_course_order_and_outer_event_union():
    f = pl.DataFrame(dict(exhibition_course=[1, 3, 2, 4, 5, 6, 1, 2, 2, 4, 5, 6]))
    assert courses(f)[:, 1].tolist() == [3, 2]
    s = np.full((2, 6, 5), 0.2)
    t = np.full((2, 6, 5, 4), 0.25)
    p = outside_probabilities(f, (s, t))
    np.testing.assert_allclose(p[:, 0], 1)
    np.testing.assert_allclose(p[:, 5], 0)
    np.testing.assert_allclose(p[:, 4, :], [[0.2, 0.2, 0.4]] * 2)
    np.testing.assert_allclose(p[:, 1, 0], [0.6, 0.8])


def test_only_makuri_and_prior_known_fields():
    n = 12
    f = pl.DataFrame(
        dict(
            race_id=np.repeat(np.arange(n), 6),
            entry_number=np.tile(np.arange(1, 7), n),
            **{k: np.ones(n * 6) for k in BASE + TIMES},
        )
    )
    z = np.full((n, 21), 0.2)
    x = design(f, z)
    np.testing.assert_allclose(x[0], design(f.with_columns(actual_course=pl.lit(3)), z)[0])
    rows = pl.DataFrame(
        dict(
            race_date=date(2025, 1, 1),
            race_id=range(n),
            split="validation",
            actual=["3-4-5", "3-1-2"] * 6,
        )
    )
    methods = ["まくり", "まくり差し"] * 6
    prior = np.full((n, 120), 1 / 120)
    fitted = Follow.fit(prior, x, rows, methods, 10)
    s, t = fitted.conditional(prior, x)
    np.testing.assert_allclose(s.sum(-1), 1)
    np.testing.assert_allclose(t.sum(-1), 1)
    assert s[0, 2, 2] > 0.2
    np.testing.assert_allclose(s[:, 5], 0.2)
    with pytest.raises(ValueError):
        Follow.fit(prior, x, rows, ["まくり差し"] * n, 10)
    with pytest.raises(ValueError):
        Follow.fit(prior, x, rows.with_columns(split=pl.lit("test")), methods, 10)
