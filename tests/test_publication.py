from datetime import datetime, timedelta
from itertools import permutations

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.paper import publish, strategy
from boatrace_predictor.paper.ledger import encode

T = datetime(2026, 12, 26, 10)
END = T + timedelta(minutes=5)


@pytest.fixture
def store():
    engine = create_engine("sqlite://")
    features = []
    with engine.begin() as conn:
        sql = conn.exec_driver_sql
        for schema in (
            "races(id,stadium_number,race_date,race_number)",
            "source_fetches(id,available_at_utc)",
            "race_programs(race_id,fetch_id,closed_at_utc)",
            "race_conditions(race_id,fetch_id)",
            "entry_programs(race_id,fetch_id,entry_number,rank_number,national_win_rate,"
            "motor_top_2_percent,boat_top_2_percent,average_st)",
            "entry_previews(race_id,fetch_id,entry_number,exhibition_time_sec,"
            "exhibition_course,exhibition_st)",
            "race_weather(race_id,fetch_id,phase,wind_direction_number,wind_speed_mps,"
            "wave_height_cm,water_temperature_c)",
            "prediction_sets(prediction_id primary key,race_id,run_id,mode,prediction_at_utc,"
            "closed_at_utc,published_at_utc,input_hash,fetch_ids,missing,created_at_utc)",
            "trifecta_predictions(prediction_id,first_entry,second_entry,third_entry,probability)",
            "prediction_evidence(prediction_id,evidence_id,metric,entry_number,value,unit,"
            "source_table,fetch_id,available_at_utc)",
            "paper_decisions(prediction_id primary key,family,saved_at_utc,model_probabilities,"
            "decision,stakes_yen,payload_hash)",
        ):
            sql("CREATE TABLE " + schema)
        sql("INSERT INTO races VALUES(1,24,'2026-12-26',7)")
        sql("INSERT INTO source_fetches VALUES(1,?),(2,?),(3,?)", (str(T), str(T), str(END)))
        sql("INSERT INTO race_programs VALUES(1,1,?)", (str(END),))
        sql("""INSERT INTO race_weather VALUES(1,1,'preview',9,2,1,14),
           (1,2,'result',3,4,2,16),(1,3,'preview',4,5,2,13)""")
        for lane in range(1, 7):
            sql("INSERT INTO entry_programs VALUES(1,1,?,1,6,38,31,0.14)", (lane,))
            sql("INSERT INTO entry_previews VALUES(1,1,?,6.8,?,0.12)", (lane, lane))
            features.append(
                dict(
                    race_id=1,
                    entry_number=lane,
                    rank_number=1,
                    national_win_rate=6,
                    motor_top_2_percent=38,
                    boat_top_2_percent=31,
                    average_st=0.14,
                    exhibition_time_sec=6.8,
                    exhibition_course=lane,
                    exhibition_st=0.12,
                    wind_direction_number=9,
                    wind_speed_mps=2,
                    wave_height_cm=1,
                    water_temperature_c=14,
                )
            )
    d = {"-".join(map(str, k)): 0.88 / 119 for k in permutations(range(1, 7), 3)}
    d["1-2-3"] = 0.12
    row = dict(
        race_id=1,
        number=7,
        day="2026-12-26",
        cutoff=T.isoformat(),
        deadline=END.isoformat(),
        saved=T.isoformat(),
        version="v1",
        family="fixed",
        inputs=encode(dict(mode="strict", features=features, fetch_ids=[1])),
        probabilities=encode(dict.fromkeys(publish.MODELS, d)),
        decision=encode(strategy.decide(pl.DataFrame(features), [("1-2-3", 0.12)] * 8, "fixed")),
    )
    return engine, row


def test_publish_and_retry(store):
    engine, row = store
    pid = publish.publish(engine, engine, row, lambda: T)
    assert publish.publish(engine, engine, row, lambda: END) == pid
    with engine.connect() as conn:
        sql = conn.exec_driver_sql
        assert sql("SELECT mode FROM prediction_sets").all() == [("live",)]
        assert sql("SELECT count(*),sum(probability) FROM trifecta_predictions").one() == (
            120,
            pytest.approx(1),
        )
        assert sql("SELECT count(*),max(fetch_id) FROM prediction_evidence").one() == (72, 1)
        assert (
            sql("SELECT stakes_yen FROM paper_decisions").scalar()
            == '{"4-B":100,"at_least_two":100}'
        )


def test_rollback_and_late_replay(store):
    engine, row = store
    clock = iter([T, END])
    with pytest.raises(ValueError, match="elapsed"):
        publish.publish(engine, engine, row, lambda: next(clock))
    publish.publish(engine, engine, row, lambda: END)
    with engine.connect() as conn:
        sql = conn.exec_driver_sql
        assert sql("SELECT mode,published_at_utc FROM prediction_sets").all() == [("replay", None)]
        assert sql("SELECT count(*) FROM trifecta_predictions").scalar() == 120


def test_unverified_input(store):
    engine, row = store
    with pytest.raises(ValueError, match="eight"):
        publish.publish(engine, engine, dict(row, probabilities="{}"), lambda: T)
    with engine.begin() as conn:
        conn.exec_driver_sql("UPDATE entry_previews SET exhibition_st=0.14")
    with pytest.raises(ValueError, match="mismatch"):
        publish.publish(engine, engine, row, lambda: T)


def test_sync_retries_settlement_once(store):
    import sqlite3
    from contextlib import closing

    engine, row = store
    with engine.begin() as conn:
        conn.exec_driver_sql("""CREATE TABLE paper_settlements(
          prediction_id PRIMARY KEY,fetch_id,settled_at_utc,outcome,returned_per_bet_yen)""")
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE forecasts(id,race_id,number,day,cutoff,deadline,
                    saved,version,family,inputs,probabilities,decision)""")
        db.execute(
            """INSERT INTO forecasts VALUES(1,:race_id,:number,:day,:cutoff,:deadline,
                    :saved,:version,:family,:inputs,:probabilities,:decision)""",
            row,
        )
        db.execute("CREATE TABLE results(forecast,fetch_id,settled,outcome,returned)")
        done = {}
        # Use a deterministic clock for this fixture's first publication.
        done[1] = publish.publish(engine, engine, row, lambda: T)
        db.execute("INSERT INTO results VALUES(1,3,?,'hit',420)", (END.isoformat(),))
        assert publish.sync(db, engine, engine, done) == 0
        assert publish.sync(db, engine, engine, {1: done[1]}) == 0
        with engine.connect() as conn:
            assert conn.exec_driver_sql(
                "SELECT outcome,returned_per_bet_yen FROM paper_settlements"
            ).all() == [("hit", 420)]


def test_publish_uses_complete_preview_even_with_newer_partial_and_late_rows(store):
    engine, row = store
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "INSERT INTO entry_previews VALUES (1,2,1,6.4,NULL,NULL),(1,3,1,6.5,1,0.01)"
        )
    publish.publish(engine, engine, row, lambda: T)
    with engine.connect() as conn:
        assert conn.exec_driver_sql(
            "SELECT DISTINCT fetch_id FROM prediction_evidence WHERE source_table='entry_previews'"
        ).all() == [(1,)]
