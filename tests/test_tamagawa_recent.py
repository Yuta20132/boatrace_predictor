from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from boatrace_predictor.models.tamagawa_recent import Recent, recent_form


def test_prior_starts_only_and_window_before_course_filter():
    day = date(2026, 4, 1)
    query = pl.DataFrame(
        dict(
            race_id=[500, 501],
            entry_number=[1, 1],
            exhibition_course=[2, None],
            race_date=[day, day],
            racer_number=[10, 11],
        )
    )
    hist = pl.DataFrame(
        dict(
            race_id=range(94),
            race_number=1,
            entry_number=1,
            racer_number=[10] * 93 + [9],
            race_date=[day - timedelta(days=i) for i in range(93)] + [day - timedelta(days=1)],
            actual_course=[2] * 30 + [1] * 10 + [2] * 54,
            place_code=2,
            actual_st=[0.99, 0.10, 0.30] + [None] * 91,
        )
    )
    r = recent_form(query, hist.reverse())
    assert r["n30"].to_list() == [29, 0]
    assert r["n60"][0] == 50 and r["n90"][0] == 80
    assert r["course_mean30"][0] == pytest.approx(0.2)
    assert r["course_sd30"][0] == pytest.approx(np.std([0.1, 0.3], ddof=1))
    assert r["rate2_30"][0] == pytest.approx(30 / 35)
    assert recent_form(query, hist.slice(1)).equals(r)


def test_only_selected_stages_change():
    rng = np.random.default_rng(20)
    p = rng.dirichlet(np.ones(120), size=20)
    x = rng.normal(size=(20, 6, 4))
    rows = pl.DataFrame(
        dict(race_id=range(20), split="validation", race_date=date(2025, 2, 1), actual="1-2-3")
    )
    m = Recent.fit(p, x, rows, 10)
    q = m.predict(p, x, "both")
    np.testing.assert_allclose(q.sum(1), 1)
    assert np.log(q[:, 0]).sum() >= np.log(p[:, 0]).sum()
    win = m.predict(p, x, "winner").reshape(-1, 6, 20)
    prev = p.reshape(-1, 6, 20)
    np.testing.assert_allclose(win / win.sum(2, keepdims=True), prev / prev.sum(2, keepdims=True))
    np.testing.assert_allclose(m.predict(p, x, "places").reshape(-1, 6, 20).sum(2), prev.sum(2))
    with pytest.raises(ValueError):
        Recent.fit(p, x, rows.with_columns(split=pl.lit("test")), 10)
