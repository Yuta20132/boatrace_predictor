from datetime import date, datetime

import polars as pl

from boatrace_predictor.models.tamagawa_service import TIMES, attach_service, history


def test_motor_service_lags_recovery_and_generation():
    frame = pl.DataFrame(
        [
            dict(
                race_date=date(2025, 4, d),
                race_number=r,
                race_id=d * 10 + r,
                entry_number=j,
                motor_number=j,
                parts_changed_count=int(d == 4 and r == 1 and j == 1),
                propeller_changed=False,
                finish_place=j,
                is_trainable=True,
                **{k: 6.5 - 0.1 * int(d >= 4 and j == 1) for k in TIMES},
            )
            for d in range(1, 9)
            for r in (1, 2)
            for j in range(1, 7)
        ]
    )
    q = history(frame, [date(2025, 4, 7)], {1: date(2025, 4, 6)}).filter(
        pl.col("entry_number") == 1
    )
    assert q["immediate"][6] > 0 and q["recent_change"][7] == 0
    assert q["recovery"][8] > 0 and q["since_change"][8] == 2
    assert q["history_n"][10] == 0 and q["official"][10]
    assert q["history_n"][12] == 2 and q["history_n"][14] == 2
    assert not q["recent_change"][10]


def test_late_replacement_not_used_in_strict_mode():
    frame = pl.DataFrame(
        dict(race_id=[1], entry_number=[1], prediction_at_utc=[datetime(2026, 1, 1, 12)])
    )
    raw = pl.DataFrame(
        dict(
            race_id=[1],
            entry_number=[1],
            fetch_id=[1],
            available_at_utc=[datetime(2026, 1, 1, 13)],
            parts_changed_count=[2],
            propeller_changed=[False],
            exhibition_time_sec=[6.5],
        )
    )
    assert attach_service(frame, raw)["parts_changed_count"][0] is None
    assert attach_service(frame, raw, historical=True)["parts_changed_count"][0] == 2
