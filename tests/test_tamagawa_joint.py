from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.datasets.deadlines import resolve_prediction_times
from boatrace_predictor.models.tamagawa import BASE, TIMES, Joint, attach, matrix

NOW = datetime(2026, 12, 26, 1)


def test_deadline_after_many_missing_dates():
    races = pl.DataFrame({"id": range(101)})
    programs = pl.DataFrame(
        {"race_id": [100], "closed_at_utc": [NOW + timedelta(minutes=5)], "fetch_id": [1]}
    )
    fetches = pl.DataFrame({"id": [1], "available_at_utc": [NOW]})
    result = resolve_prediction_times(races, programs, fetches, 5)
    assert result["prediction_at_utc"].to_list() == [None] * 100 + [NOW]


def test_tamagawa_original_cutoff_and_race_keys():
    race = dict(stadium_number=5, race_date=date(2026, 12, 26), race_id=1, race_number=1)
    entries = pl.DataFrame([dict(**race, prediction_at_utc=NOW)])
    features = pl.DataFrame(dict(race_id=[1, 1], entry_number=[1, 2]))
    original = pl.DataFrame(
        [
            dict(
                **race,
                entry_number=boat,
                fetch_id=i,
                available_at_utc=NOW + timedelta(seconds=i - 1),
                lap_time_sec=35 + i,
                turn_time_sec=5,
                straight_time_sec=6,
            )
            for boat, i in [(1, 1), (1, 2), (2, 2)]
        ]
    )
    assert attach(entries, features, original)["lap_time_sec"].to_list() == [36, None]
    assert attach(entries, features, original, historical=True)["lap_time_sec"].to_list() == [
        36,
        37,
    ]
    assert (
        attach(entries, features, original.with_columns(race_number=pl.lit(2)))[
            "fetch_id"
        ].null_count()
        == 2
    )
    with pytest.raises(ValueError):
        attach(entries, features, original.with_columns(stadium_number=pl.lit(24)))


def test_joint_ticket_order_and_missing_times():
    boats = list(range(1, 7))
    data = pl.DataFrame(
        dict(
            entry_number=boats,
            race_id=[1] * 6,
            **{c: boats for c in BASE},
            **{c: [None] * 6 for c in TIMES},
        )
    )
    x = matrix(data, original=True)
    assert np.isfinite(x).all()
    with pytest.raises(ValueError):
        matrix(data.reverse(), original=True)
    assert np.array_equal(
        matrix(data, original=False),
        matrix(data.with_columns(lap_time_sec=pl.lit(35)), original=False),
    )
    model = Joint.fit(np.repeat(x, 12, axis=0), np.full(12, 31), 1)
    pred = model.predict(x)
    assert pred.shape == (1, 120)
    np.testing.assert_allclose(pred.sum(1), 1)
    assert pred.argmax() == 31
    with pytest.raises(ValueError):
        Joint.fit(x, [120], 1)
