from datetime import date

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_national import Correction, national_rates


def test_only_previous_days_and_other_venues():
    venues = sorted(set(range(1, 25)) - {5})
    other = pl.DataFrame(
        dict(
            stadium_number=venues,
            race_id=range(23),
            entry_number=1,
            race_date=[date(2025, 1, i + 1) for i in range(23)],
            actual_course=2,
            racer_number=99,
            place_code=2,
        )
    )
    local = pl.DataFrame(
        dict(
            race_id=[101, 102],
            entry_number=1,
            race_date=[date(2025, 1, 1), date(2025, 1, 3)],
            racer_number=99,
            course=2,
            personal_n=1,
            personal_2=0,
            personal_3=1,
        )
    )
    rates = national_rates(local, other.reverse())
    assert rates["away_n"].to_list() == [0, 2]
    assert rates["away_2"].to_list() == [0, 2]
    assert rates["local_diff2"][1] < 0 and rates["local_diff3"][1] > 0
    changed = other.with_columns(place_code=pl.when(pl.col("race_id") >= 2).then(3).otherwise(2))
    assert national_rates(local, changed).equals(rates)
    with pytest.raises(ValueError):
        national_rates(local, other.with_columns(stadium_number=pl.lit(5)))
    with pytest.raises(ValueError):
        national_rates(local, pl.concat([other, other.head(1)]))


def test_conditional_adjustment():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(120), size=30)
    x = rng.normal(size=(30, 6, 4))
    rows = pl.DataFrame(
        dict(race_id=range(30), race_date=date(2025, 1, 1), actual="1-2-3", split="validation")
    )
    np.testing.assert_allclose(Correction(np.zeros((2, 4))).predict(p, x), p)
    pred = Correction.fit(p, x, rows, 10).predict(p, x)
    assert np.log(pred[:, 0]).sum() >= np.log(p[:, 0]).sum()
    np.testing.assert_allclose(pred.reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2))
    with pytest.raises(ValueError):
        Correction.fit(p, x, rows.with_columns(split=pl.lit("test")), 10)
