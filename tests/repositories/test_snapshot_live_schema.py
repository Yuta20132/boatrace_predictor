"""Snapshot reads against live collector column names. No shared MySQL."""

from datetime import date, datetime

from sqlalchemy import create_engine, text

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite


def _live_engine():
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO source_fetches (id, source_kind, fetched_at_utc, available_at_utc)
                VALUES
                    (60, 'pointrank', '2024-06-01 02:00:00', '2024-06-01 02:00:00'),
                    (61, 'tide', '2024-06-01 02:00:00', '2024-06-01 02:00:00'),
                    (62, 'omura_comments', '2024-06-01 02:00:00', '2024-06-01 02:00:00')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO meetings (id, stadium_number, start_date, end_date, title, fetch_id)
                VALUES (7, 24, '2024-06-01', '2024-06-06', 'fixture meeting', 60)
                """
            )
        )
        conn.execute(text("UPDATE races SET meeting_id = 7 WHERE id IN (101, 102)"))
        conn.execute(
            text(
                """
                INSERT INTO meeting_standings (
                    meeting_id, racer_number, fetch_id, ranking, score_rate, points,
                    penalty_points, remarks, stage_index, stage_label
                ) VALUES
                    (7, 4001, 60, 1, 7.5, 12, 0, NULL, 0, NULL),
                    (7, 4002, 60, 2, 6.5, 10, 0, NULL, 0, NULL)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO tide_observations (
                    stadium_number, fetch_id, station_code, tide_kind,
                    target_at_utc, height_cm, datum
                ) VALUES
                    (24, 61, 'OM', 'observed', '2024-06-01 02:00:00', 135.0, 'TP')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO racer_comments (
                    fetch_id, item_index, stadium_number, racer_number, race_id,
                    published_at_utc, comment_type, body, meeting_id, page_date
                ) VALUES (
                    62, 0, 24, 4001, 101, '2024-06-01 01:00:00', 'before',
                    'fixture comment', 7, '2024-06-01'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO racer_comment_analyses (
                    fetch_id, item_index, model_version, prompt_hash,
                    acceleration_score, straight_score, turn_score,
                    adjustment_planned, analyzed_at_utc
                ) VALUES (
                    62, 0, 'fixture', 'hash', 1, 0, -1, 0, '2024-06-01 01:30:00'
                )
                """
            )
        )
    return engine


def test_snapshot_reads_live_optional_table_columns() -> None:
    engine = _live_engine()
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[24],
        start_date=date(2024, 6, 1),
        end_date=date(2024, 6, 1),
    )
    standings = tables["meeting_standings"]
    assert standings.height >= 1
    assert "race_id" in standings.columns
    assert "meeting_points" in standings.columns
    assert set(standings["race_id"].to_list()) <= {101, 102}
    assert 12.0 in standings["meeting_points"].to_list()

    tides = tables["tide_observations"]
    assert tides.height == 1
    assert tides["tide_cm"].to_list() == [135.0]
    assert tides["observed_at_utc"].to_list()[0] == datetime(2024, 6, 1, 2, 0, 0)

    comments = tables["racer_comment_analyses"]
    assert comments.height == 1
    assert comments["race_id"].to_list() == [101]
    assert comments["entry_number"].to_list() == [1]
    assert comments["comment_score"].null_count() == 1

    result = build_race_dataset(tables, stadium_numbers=[24], include_labels=True)
    assert result.entries.filter(result.entries["race_id"] == 101).height == 6


def test_snapshot_live_schema_without_optional_rows_still_builds() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[24],
        start_date=date(2024, 6, 1),
        end_date=date(2024, 6, 1),
    )
    assert tables["meeting_standings"].height == 0
    assert tables["racer_comment_analyses"].height == 0
    assert tables["tide_observations"].height == 0
    result = build_race_dataset(tables, stadium_numbers=[24])
    assert result.races.height == 2
