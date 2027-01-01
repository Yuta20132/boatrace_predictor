from datetime import datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.paper import ledger, tamagawa, tamagawa_history

NOW = datetime(2027, 1, 3, 3)
RACE = dict(
    race_id=1,
    race_number=1,
    stadium_number=5,
    race_date=NOW.date(),
    prediction_at_utc=NOW,
    closed_at_utc=NOW + timedelta(minutes=5),
)


def test_independent_purchases_and_restart(tmp_path):
    db = ledger.connect(tmp_path, 5)
    outputs = {k: (np.eye(1, 120, i), np.array([k != "B"])) for i, k in enumerate("ABC")}
    for _ in range(2):
        tamagawa.record(db, RACE, "test", {}, outputs, lambda: NOW)
    assert db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0] == 3
    assert [
        tuple(r) for r in db.execute("SELECT strategy,ticket,stake FROM bets ORDER BY strategy")
    ] == [("A", "1-2-3", 100), ("C", "1-2-5", 100)]
    with pytest.raises(ValueError, match="outside_window"):
        tamagawa.record(db, RACE, "test", {}, outputs, lambda: RACE["closed_at_utc"])
    with pytest.raises(ValueError, match="Tamagawa"):
        tamagawa.record(db, {**RACE, "stadium_number": 24}, "test", {}, outputs, lambda: NOW)
    outputs["C"][0][0, 0] = np.nan
    with pytest.raises(ValueError, match="distribution"):
        tamagawa.record(db, RACE, "test", {}, outputs, lambda: NOW)
    db.close()


def test_exhibition_cutoff_and_placeholders():
    with create_engine("sqlite://").connect() as conn:
        for sql in [
            "CREATE TABLE races(id,stadium_number,race_date,race_number,meeting_id)",
            "INSERT INTO races VALUES(1,5,'2027-01-03',1,1)",
            "CREATE TABLE source_fetches(id,available_at_utc,fetched_at_utc)",
            """CREATE TABLE original_exhibitions(race_id,entry_number,fetch_id,
               lap_time_sec,turn_time_sec,straight_time_sec)""",
        ]:
            conn.exec_driver_sql(sql)
        late = NOW + timedelta(seconds=1)
        for i, (available, fetched, speed) in enumerate(
            [(NOW, NOW, 6), (late, NOW, 7), (NOW, late, 8), (NOW, NOW, 0)]
        ):
            conn.exec_driver_sql(
                "INSERT INTO source_fetches VALUES(?,?,?)", (i, available, fetched)
            )
            conn.exec_driver_sql(
                "INSERT INTO original_exhibitions VALUES(1,1,?,36,5,?)", (i, speed)
            )
        selected = tamagawa_history.latest(
            conn, RACE, "original_exhibitions", "e.straight_time_sec", local=True
        )
        assert selected["straight_time_sec"].to_list() == [6]
