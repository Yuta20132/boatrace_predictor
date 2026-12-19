"""Snapshot repository tests against SQLite fixtures. No shared MySQL."""

from datetime import date

from sqlalchemy import create_engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite


def test_snapshot_repository_reads_fixture_tables() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[24],
        start_date=date(2024, 1, 1),
        end_date=date(2026, 12, 31),
    )
    assert tables["races"].height == 4
    assert set(tables["races"]["stadium_number"].to_list()) == {24}
    result = build_race_dataset(tables, stadium_numbers=[24], include_labels=True)
    assert result.entries.filter(result.entries["race_id"] == 101).height == 6
    assert result.exclusion_counts["eligible_trainable"] == 2


def test_snapshot_repository_returns_empty_frames_when_no_races() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[24],
        start_date=date(2020, 1, 1),
        end_date=date(2020, 1, 2),
    )
    assert tables["races"].height == 0
    result = build_race_dataset(tables, stadium_numbers=[24])
    assert result.entries.height == 0
    assert result.races.height == 0
