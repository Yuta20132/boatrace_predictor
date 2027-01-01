from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models import tamagawa_duel as duel
from boatrace_predictor.models.tamagawa import ORDER


def test_outside_history_excludes_today_and_inside():
    raw = pl.DataFrame(
        [
            dict(
                race_date=date(2024, 2, i),
                stadium_number=i,
                racer_number=11,
                actual_course=3 if i == 1 else 4,
                place_code=3 if i == 2 else 1,
            )
            for i in range(1, 25)
        ]
    )
    query = raw.slice(2, 1).with_columns(race_id=pl.lit(4), entry_number=pl.lit(1))
    first = duel.history(query, raw)
    assert first["outer_n"][0] == 1 and first["outer_third"][0] == 1
    assert first.equals(
        duel.history(
            query,
            raw.with_columns(
                place_code=pl.when(pl.col("stadium_number") > 2)
                .then(6)
                .otherwise(pl.col("place_code"))
            ),
        )
    )


def test_duel_only_compares_outer_rivals():
    x = np.zeros((1, 6, 5, 4, 14))
    outer = np.zeros(x.shape[:-1], bool)
    outer[0, 2, 0, 1:] = True
    active = outer.sum(-1) >= 2
    x[0, 2, 0, 1, 2] = 2
    x[0, 2, 0, 0, 2] = 100
    model = duel.fit(x, outer, active, [[3, 1, 4]])
    p, ctx = duel.predict(model, x, outer, active)
    assert p[0, 2, 0].argmax() == 1 and p[0, 2, 0, 0] == 0
    assert not ctx[~active].any()
    dist = np.zeros((1, 120))
    dist[0, np.flatnonzero((ORDER == [2, 0, 3]).all(1))] = 1.0
    feat, third = duel.race_features(dist, active * 0.05, ctx)
    assert third.argmax() == 3
    np.testing.assert_allclose(feat[0, :3], [1.0, 1.0, 0.05])
