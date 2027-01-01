from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, TIMES
from boatrace_predictor.models.tamagawa_makurizashi import METHOD
from boatrace_predictor.models.tamagawa_routes import course_prior, features, fit


def test_routes_prior_day_and_exhibition_mapping():
    ms = pl.DataFrame(
        [
            dict(
                race_id=i,
                race_date=date(2024, 1, i),
                place_code=j,
                actual_course=k,
                technique_label=METHOD if i != 2 else "逃げ",
            )
            for i in range(1, 5)
            for j, k in enumerate([3, 1, 4], 1)
        ]
    )
    frame = pl.DataFrame(
        [
            dict(race_id=8, race_date=date(2024, 1, 3), entry_number=i, exhibition_course=c)
            for i, c in enumerate([3, 1, 4, 2, 5, 6], 1)
        ]
    )
    p = course_prior(ms, frame)
    assert p.argmax() == 0
    np.testing.assert_allclose(p[0, 0], 3 / 41 / 6)
    np.testing.assert_allclose(p.reshape(6, 20).sum(1), 1 / 6)
    np.testing.assert_allclose(p, course_prior(ms.head(3), frame))
    frame = frame.with_columns(**{k: pl.lit(1.0) for k in BASE + TIMES if k != "exhibition_course"})
    stats = frame.select("race_id", "entry_number").with_columns(
        **{
            f"{role}_{pos}_edge": pl.lit(0.0)
            for role in ["one", "inner", "outer"]
            for pos in ["second", "third"]
        }
    )
    x = features(frame, stats, np.zeros((1, 14)))
    m = fit(p, x, [[1, 2, 3]])
    s, t = m.conditional(p, x)
    np.testing.assert_allclose(s.sum(-1), 1)
    np.testing.assert_allclose(t.sum(-1), 1)
    assert s[0, 0, 0] > 9 / 41 and t[0, 0, 0, 0] > 3 / 9
