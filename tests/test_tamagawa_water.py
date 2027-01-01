from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa_water import Gate, features, history, mix, parts


def test_water_history_excludes_today_and_other_venues_from_cooling():
    rows = pl.DataFrame(
        [
            dict(
                stadium_number=v,
                race_id=v * 10 + d,
                entry_number=i,
                race_date=date(2025, 9, d),
                racer_number=v * 100 + i,
                exhibition_course=i,
                actual_course=i,
                place_code=i,
                water_temperature_c=15 - d if v == 5 else 25 + d,
                turn_time_sec=6.0 + i / 10,
            )
            for v in range(1, 25)
            for d in [1, 2, 3]
            for i in range(1, 7)
        ]
    )
    weather = rows.select("race_date", "stadium_number", "race_id", "water_temperature_c").unique()
    q = rows.filter(pl.col("race_id") == 53)
    stats = history(q, rows, weather, rows)
    assert stats["water_own_n"].to_list() == [2] * 6
    assert stats["cold_own_n"].to_list() == [2] * 6
    assert stats["cool_n"].to_list() == [1] * 6
    assert stats["drop"][0] == 1.5
    changed = rows.with_columns(
        place_code=pl.when(pl.col("race_id") == 53)
        .then(7 - pl.col("place_code"))
        .otherwise(pl.col("place_code"))
    )
    assert history(q, changed, weather, rows).equals(stats)
    x, m = features(q, stats)
    assert x[1].shape[:4] == (1, 6, 5, 4) and np.isfinite(m).all()


def test_conditional_race_weight_preserves_winner_and_changes_by_row():
    rng = np.random.default_rng(34)
    p = rng.dirichlet(np.ones(120), size=48)
    q = rng.dirichlet(np.ones(120), size=48)
    x = np.column_stack([np.ones(48), np.arange(48) % 2])
    actual = np.where(x[:, 1], p.argmax(1), q.argmax(1))
    gate = Gate.fit(p, parts(q), x, actual)
    w = gate.predict(x)
    assert (w[0] > w[1]).all()
    np.testing.assert_allclose(w[:1], gate.predict(x[:1]))
    combined = mix(p, parts(q), w)
    np.testing.assert_allclose(combined.reshape(-1, 6, 20).sum(2), p.reshape(-1, 6, 20).sum(2))
    np.testing.assert_allclose(mix(p, parts(q), w * 0), p)
