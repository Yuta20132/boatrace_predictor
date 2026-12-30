import json
import sqlite3
from datetime import date, datetime, timedelta

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.paper import ledger, registry, service, strategy
from tests.fixtures.sample_tables import sample_tables

NOW = datetime(2026, 12, 4, 3, 25)
VOTES = [("1-2-3", 0.12)] * 4 + [("1-2-3", 0.10)] * 4


@pytest.fixture
def tables():
    t = sample_tables()
    t["races"] = t["races"].filter(pl.col("id") == 101).with_columns(race_date=pl.lit(NOW.date()))
    for k in ["source_fetches", "race_programs"]:
        for col in [c for c in t[k].columns if c.endswith("_utc")]:
            t[k] = t[k].with_columns(pl.col(col).dt.offset_by("916d"))
    t["entry_programs"] = t["entry_programs"].with_columns(rank_number=pl.lit(1))
    t["race_weather"] = t["race_weather"].with_columns(
        wind_speed_mps=pl.lit(2), wind_direction_number=pl.lit(1)
    )
    return t


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "load", lambda root, v, stadium: (str(v), {}))
    monkeypatch.setattr(
        strategy, "predict", lambda *_: {i: {t: p} for i, (t, p) in enumerate(VOTES)}
    )
    db = ledger.connect(tmp_path)
    yield db
    db.close()


def test_live_strict_and_restart(db, tmp_path, tables):
    assert service.process(db, tmp_path, tables, lambda: NOW - timedelta(seconds=1)) == 0
    assert service.process(db, tmp_path, tables, lambda: NOW) == 2
    other = ledger.connect(tmp_path)
    assert service.process(other, tmp_path, tables, lambda: NOW) == 0
    other.close()
    assert [r[0] for r in db.execute("select version from forecasts order by id")] == [
        "2026-01-01",
        "2026-10-01",
    ]
    inputs = json.loads(db.execute("select inputs from forecasts").fetchone()[0])
    assert 3 not in inputs["fetch_ids"]
    assert inputs["features"][0]["exhibition_st"] == 0.15
    assert db.execute("select sum(stake) from bets").fetchone()[0] == 300
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("update bets set stake=100")


def test_deadline_during_save(db):
    race = dict(
        race_id=1,
        race_number=1,
        race_date=NOW.date(),
        prediction_at_utc=NOW,
        closed_at_utc=NOW + timedelta(minutes=5),
    )
    times = iter([NOW, race["closed_at_utc"]])
    with pytest.raises(ValueError, match="deadline"):
        ledger.save(
            db,
            race,
            "fixed",
            "v",
            {},
            {},
            dict(decisions={"4-B": "buy"}, ticket="1-2-3"),
            lambda: next(times),
        )
    assert not db.execute("select * from forecasts").fetchall()
    assert not db.execute("select * from bets").fetchall()


def test_no_preview_no_buy(db, tmp_path, tables):
    tables["race_weather"] = tables["race_weather"].filter(pl.col("phase") != "preview")
    assert service.process(db, tmp_path, tables, lambda: NOW) == 0
    assert db.execute("select count(*) from issues").fetchone()[0] == 2
    assert not ledger.summary(db)


def test_rules_and_ties(tables):
    built = service.build_race_dataset(tables, stadium_numbers=[24], include_labels=False)
    frame, _ = service.inputs(tables, built, built.races.row(0, named=True))

    def decide(tops, features=frame):
        return strategy.decide(features, tops, "quarterly")

    assert decide(VOTES)["decisions"]["all_three"] == "buy"
    assert decide(VOTES[:-1] + [("1-2-3", 0.15)])["decisions"]["all_three"] == "outside_rule"
    assert decide(VOTES[:4] + [("2-1-3", 0.12)] * 4)["blocked"] == "tie"
    assert decide(VOTES, frame.with_columns(wind_speed_mps=pl.lit(3)))["blocked"] == "wind_3"
    for i in [3, 7]:
        assert decide(VOTES, frame.with_columns(wind_direction_number=pl.lit(i)))["blocked"]
    x = frame.with_columns(national_win_rate=pl.Series([3, 4, 5, 6, 6, 7]))
    assert not decide(VOTES, x)["matches"]["4-C"]
    assert strategy.decide(x, VOTES, "fixed")["decisions"]["at_least_two"] == "buy"


def test_pending_then_confirmed(db, tmp_path, tables):
    service.process(db, tmp_path, tables, lambda: NOW)
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        for sql in [
            "create table races(id,race_date,race_number,stadium_number)",
            "create table race_results(race_id,fetch_id,result_status,refund_entries)",
            "create table source_fetches(id,available_at_utc)",
            "create table payouts(race_id,fetch_id,bet_type,combination,amount_yen)",
            "insert into races values(101,'2026-12-04',1,24)",
            "insert into race_results values(101,2,'finished','[]')",
            "insert into source_fetches values(2,'2026-12-04 03:45:00')",
            "insert into payouts values(101,1,'trifecta','1-2-3',300)",
        ]:
            conn.exec_driver_sql(sql)
    later = NOW + timedelta(hours=1)
    assert ledger.settle(db, engine, later) == 0
    assert all(r["pending"] == 1 and r["roi_pct"] is None for r in ledger.summary(db))
    with engine.begin() as conn:
        conn.exec_driver_sql("insert into payouts values(101,2,'trifecta','1-2-3',930)")
    assert ledger.settle(db, engine, NOW + timedelta(minutes=10)) == 0
    assert ledger.settle(db, engine, later) == 2
    assert ledger.settle(db, engine, later) == 0
    assert len(ledger.summary(db)) == 3
    assert all(r["net_yen"] == 830 and r["roi_pct"] == 930 for r in ledger.summary(db))


def test_refunds_and_dead_heat():
    row = dict(result_status=None, refund_entries="[]", combination="1-3-2", amount_yen=540)
    assert ledger.resolve("1-2-3", [row]) == ("miss", 0)
    assert ledger.resolve("1-2-3", [row, row | dict(combination="1-2-3")]) == ("hit", 540)
    assert ledger.resolve("1-2-3", [row | dict(result_status="void")]) == ("refund", 100)
    assert ledger.resolve("1-2-3", [row | dict(refund_entries="[3]")]) == ("refund", 100)
    assert ledger.resolve("1-2-3", [row | dict(result_status="pending")]) is None


def test_quarter_and_partial_publish(tmp_path):
    assert registry.quarter(date(2027, 3, 31)) == date(2027, 1, 1)
    assert registry.quarter(date(2027, 4, 1)) == date(2027, 4, 1)
    with pytest.raises(FileNotFoundError):
        registry.publish(tmp_path, registry.FIXED, lambda stage: None)
    assert not registry.path(tmp_path, registry.FIXED).exists()


def test_change_after_cutoff_vetoes_purchase(db, tmp_path, tables):
    tables["source_fetches"] = tables["source_fetches"].with_columns(
        pl.when(pl.col("id") == 3)
        .then(pl.lit(NOW + timedelta(seconds=10)))
        .otherwise(pl.col("available_at_utc"))
        .alias("available_at_utc")
    )
    changes = (
        tables["race_programs"]
        .head(1)
        .with_columns(
            fetch_id=pl.lit(3, dtype=pl.Int64), closed_at_utc=pl.lit(NOW + timedelta(seconds=15))
        )
    )
    tables["race_programs"] = pl.concat([tables["race_programs"], changes])
    assert service.process(db, tmp_path, tables, lambda: NOW + timedelta(seconds=20)) == 0
    assert db.execute("select reason from issues").fetchone()[0] == "deadline_changed"


def test_model_failure_isolated(db, tmp_path, tables, monkeypatch):
    def load(root, day, stadium):
        if day != registry.FIXED:
            raise ValueError("quarter not ready")
        return "fixed", {}

    monkeypatch.setattr(registry, "load", load)
    assert service.process(db, tmp_path, tables, lambda: NOW) == 1
    assert len(ledger.summary(db)) == 2
    monkeypatch.setattr(registry, "load", lambda *_: ("new", {}))
    assert service.process(db, tmp_path, tables, lambda: NOW) == 1
    assert len(ledger.summary(db)) == 3
    assert not db.execute("select * from issues").fetchall()


def test_separate_venue_forecasts_and_restart(db, tmp_path, tables, monkeypatch):
    from boatrace_predictor.paper import venue_root

    root = venue_root(tmp_path, 5)
    assert venue_root(tmp_path, 24) == tmp_path
    assert root != tmp_path
    with pytest.raises(ValueError):
        venue_root(tmp_path, 25)
    assert service.process(db, tmp_path, tables, lambda: NOW) == 2
    tables["races"] = tables["races"].with_columns(stadium_number=pl.lit(5))
    tables["stadiums"] = pl.DataFrame({"stadium_number": [5], "name": ["多摩川"]})
    other = ledger.connect(root, 5)
    calls = []

    def load(folder, vintage, stadium):
        calls.append((folder, stadium))
        return "tamagawa", {}

    monkeypatch.setattr(registry, "load", load)
    assert service.process(other, root, tables, lambda: NOW) == 2
    assert calls == [(root, 5)] * 2
    assert other.execute("SELECT count(*) FROM bets").fetchone()[0] == 0
    assert db.execute("SELECT count(*) FROM bets").fetchone()[0] == 3
    assert service.process(other, root, tables, lambda: NOW) == 0
    assert service.process(db, tmp_path, tables, lambda: NOW) == 0
    other.close()
    with pytest.raises(ValueError, match="stadium mismatch"):
        ledger.connect(root, 24)


def test_model_stadium_mismatch_fails_before_read(tmp_path):
    folder = registry.path(tmp_path, registry.FIXED)
    folder.mkdir(parents=True)
    for legacy in ({}, {"stadium_number": 19}):
        (folder / "manifest.json").write_text(json.dumps(legacy))
        with pytest.raises(ValueError, match="wrong stadium"):
            registry.load(tmp_path, registry.FIXED, 5)
    with pytest.raises(ValueError, match="invalid stadium ensemble"):
        registry.check_members([1] * 8, 5)


def test_program_forecasts_are_separate_and_do_not_use_previews(tmp_path, tables, monkeypatch):
    from contextlib import closing

    from boatrace_predictor.models.finish_order.trifecta import (
        TrifectaProbability,
        trifecta_combinations,
    )
    from boatrace_predictor.paper import program

    class Predictor:
        def predict_race(self, frame):
            assert frame.columns == ["race_id", *program.COLUMNS]
            return [TrifectaProbability(*combo, 1 / 120) for combo in trifecta_combinations()]

    tables["races"] = tables["races"].with_columns(stadium_number=pl.lit(5))
    tables["race_weather"] = tables["race_weather"].head(0)
    monkeypatch.setattr(program, "load", lambda root, stadium: ("v1", Predictor()))
    with closing(ledger.connect(tmp_path, 5)) as db:
        assert service.process(db, tmp_path, tables, lambda: NOW) == 0
        assert service.process(db, tmp_path, tables, lambda: NOW, include_program=True) == 1
        row = db.execute("SELECT * FROM forecasts").fetchone()
        assert row["family"] == "program"
        inputs = json.loads(row["inputs"])
        assert 2 not in inputs["fetch_ids"]
        assert all(not col.startswith("exhibition_") for col in inputs["features"][0])
        dist = json.loads(row["probabilities"])
        assert len(ledger.mean_probabilities(dist, "program")) == 120
        with pytest.raises(ValueError, match="unexpected model count"):
            ledger.mean_probabilities(dist, "fixed")
        assert not ledger.summary(db)


def test_program_rejects_missing_entries(tables):
    tables["entry_programs"] = tables["entry_programs"].slice(1)
    built = service.build_race_dataset(tables, stadium_numbers=[24], include_labels=False)
    with pytest.raises(ValueError, match="incomplete_program"):
        service.inputs(tables, built, built.races.row(0, named=True), program_only=True)


def test_later_empty_preview_does_not_replace_known_boats(db, tmp_path, tables):
    fetch = tables["source_fetches"].filter(pl.col("id") == 2).with_columns(
        id=pl.lit(8, dtype=pl.Int64), available_at_utc=pl.lit(NOW)
    )
    tables["source_fetches"] = tables["source_fetches"].vstack(fetch)
    empty = tables["entry_previews"].filter(pl.col("race_id") == 101, pl.col("fetch_id") == 2)
    empty = empty.with_columns(
        fetch_id=pl.lit(8, dtype=pl.Int64),
        exhibition_course=pl.lit(None, dtype=pl.Int64),
        exhibition_time_sec=pl.lit(None, dtype=pl.Float64),
        exhibition_st=pl.lit(None, dtype=pl.Float64),
    )
    tables["entry_previews"] = tables["entry_previews"].vstack(empty)
    assert service.process(db, tmp_path, tables, lambda: NOW) == 2
    inputs = json.loads(db.execute("select inputs from forecasts").fetchone()[0])
    assert set(inputs["fetch_ids"]) == {1, 2}
    assert [r["exhibition_course"] for r in inputs["features"]] == list(range(1, 7))
