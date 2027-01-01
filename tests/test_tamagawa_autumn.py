from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa_autumn import blend, motors, racers


def sample():
    return pl.DataFrame(
        [
            dict(
                race_id=d * 10 + r,
                race_date=date(2025, 9, d),
                race_number=r,
                entry_number=j,
                motor_number=j,
                water_temperature_c=24.0 - d,
                straight_time_sec=6.0 + j * 0.02,
                is_trainable=True,
                finish_place=j,
                actual_course=j,
                exhibition_course=j,
                racer_number=100 + j,
            )
            for d in range(1, 5)
            for r in [1, 2]
            for j in range(1, 7)
        ]
    )


def test_motor_days_reset_and_cooling():
    frame = sample()
    reset = [date(2025, 9, 2)]
    hist = motors(frame, reset)
    assert hist["runs"].to_list() == [0] * 12 + [2] * 24 + [4] * 12
    assert hist["cold_runs"][24] == 2 and hist["drop_c"][24] == 1.5
    changed = frame.with_columns(
        finish_place=pl.when(pl.col("race_date") >= date(2025, 9, 3))
        .then(7 - pl.col("finish_place"))
        .otherwise(pl.col("finish_place"))
    )
    assert motors(changed, reset).head(36).equals(hist.head(36))


def test_earlier_autumn_and_water_band_only():
    frame = sample()
    national = frame.with_columns(
        stadium_number=pl.Series(np.repeat(np.arange(1, 25), 2)), place_code=pl.col("finish_place")
    )
    stats = racers(frame, national)
    assert stats["fall_own_n"].to_list() == [0] * 12 + [2] * 12 + [4] * 12 + [6] * 12
    assert stats["water_own_n"].equals(stats["fall_own_n"])
    cold = frame.with_columns(
        water_temperature_c=pl.when(pl.col("race_date") == date(2025, 9, 4))
        .then(14.0)
        .otherwise(pl.col("water_temperature_c"))
    )
    assert racers(cold, national)["water_own_n"].tail(12).sum() == 0


def test_mixing_preserves_prefix_probabilities():
    p = np.random.default_rng(2).dirichlet(np.ones(120), size=3)
    cond = np.full((3, 6, 5), 0.2), np.full((3, 6, 5, 4), 0.25)
    for a, b, size in [(0.0, 0.0, 120), (0.0, 1.0, 30), (0.5, 0.5, 6)]:
        q = blend(p, cond, a, b)
        np.testing.assert_allclose(p.reshape(3, size, -1).sum(2), q.reshape(3, size, -1).sum(2))
