"""Phase 1 tests: configuration, read-only repository, and CLI."""

from datetime import date
from pathlib import Path

from sqlalchemy import create_engine, text

from boatrace_predictor.config import Settings, load_yaml_config
from boatrace_predictor.repositories.race import RaceRepository


def test_settings_builds_mysql_url() -> None:
    settings = Settings(
        db_host="shared-mysql",
        db_port=3306,
        db_name="boatrace",
        db_user="boatrace_predictor",
        db_password="secret",
    )
    url = settings.build_database_url()
    assert url.drivername == "mysql+pymysql"
    assert url.host == "shared-mysql"
    assert url.port == 3306
    assert url.database == "boatrace"
    assert url.username == "boatrace_predictor"


def test_load_v001_baseline_config() -> None:
    config = load_yaml_config(Path("configs/experiments/v001_baseline.yaml"))
    assert config["experiment"]["name"] == "v001_baseline"
    assert config["dataset"]["stadium_numbers"] == [24]
    assert config["dataset"]["data_mode"] == "historical"
    assert config["dataset"]["train"] == {"start_date": "2022-01-01", "end_date": "2024-12-31"}
    assert config["dataset"]["validation"] == {
        "start_date": "2025-01-01",
        "end_date": "2025-12-31",
    }
    assert config["dataset"]["test"] == {"start_date": "2026-01-01", "end_date": "2026-11-30"}


def test_race_repository_fetches_one_day_for_omura() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE stadiums (
                    stadium_number INTEGER PRIMARY KEY,
                    name TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE races (
                    id INTEGER PRIMARY KEY,
                    race_date DATE NOT NULL,
                    stadium_number INTEGER NOT NULL,
                    race_number INTEGER NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE race_entries (
                    race_id INTEGER NOT NULL,
                    entry_number INTEGER NOT NULL,
                    PRIMARY KEY (race_id, entry_number)
                )
                """
            )
        )
        conn.execute(text("INSERT INTO stadiums VALUES (24, '大村')"))
        conn.execute(text("INSERT INTO races VALUES (101, '2026-12-19', 24, 1)"))
        for entry_no in range(1, 7):
            conn.execute(
                text("INSERT INTO race_entries VALUES (101, :entry_no)"),
                {"entry_no": entry_no},
            )

    repo = RaceRepository(engine)
    latest = repo.fetch_latest_race_date(24)
    assert latest == date(2026, 12, 19)

    df = repo.fetch_races_by_date(stadium_number=24, race_date=date(2026, 12, 19))
    assert df.height == 6
    assert df["stadium_name"].to_list() == ["大村"] * 6
    assert df["entry_number"].to_list() == [1, 2, 3, 4, 5, 6]
