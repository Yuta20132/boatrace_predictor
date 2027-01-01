from datetime import date

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa_pairing import adjustment, features, history


def sample():
    return pl.DataFrame(
        [
            dict(
                race_id=100 * v + 10 * d + r,
                race_date=date(2025, 1, d),
                race_number=r,
                day_number=d,
                stadium_number=v,
                entry_number=b,
                motor_number=b,
                meeting_id=None,
                racer_number=v * 100 + b,
                turn_time_sec=6.0,
                exhibition_time_sec=6.8 - 0.02 * d * (b == 1),
            )
            for v in range(1, 25)
            for d in range(1, 5)
            for r in [1, 2]
            for b in range(1, 7)
        ]
    )


def test_meet_improvement_only_after_third_day():
    raw = sample()
    frame = raw.filter(pl.col("stadium_number") == 5)
    stats, changes = adjustment(frame, raw)
    assert len(changes) == 24 * 6
    rider = stats.filter(pl.col("entry_number") == 1).sort("race_id")
    assert rider["adj_n"].to_list() == [0] * 6 + [1, 1]
    assert rider["ability"][-1] > 0
    actual = history(frame, stats, [], {})
    x = features(frame, actual, "all")
    assert x[0].shape[:3] == (8, 6, 5) and np.isfinite(x[1]).all()
    assert actual.filter(pl.col("entry_number") == 1)["today_gain"][2] > 0


def test_switch_once_then_generation_reset():
    raw = sample()
    frame = raw.filter(pl.col("stadium_number") == 5).with_columns(
        racer_number=pl.when((pl.col("day_number") >= 2) & (pl.col("entry_number") == 1))
        .then(9000)
        .otherwise(pl.col("racer_number"))
    )
    stats, _ = adjustment(frame, raw)
    result = history(frame, stats, [], {1: date(2025, 1, 4)}).filter(pl.col("entry_number") == 1)
    assert result["switch"].to_list() == [0, 0, 1, 0, 0, 0, 0, 0]
    assert result["pair_n"].to_list() == [0, 0, 0, 0, 2, 2, 0, 0]
    assert result["switch_gain"][2] > 0
    assert result["pair_edge"][4] > 0
