"""Frame conversion tests for mixed NULL and string collector columns."""

from datetime import date

import polars as pl
from sqlalchemy import create_engine, text

from boatrace_predictor.repositories.frames import rows_to_frame
from boatrace_predictor.repositories.snapshot import RACE_RESULTS_SCHEMA, SnapshotRepository
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite

REMARKS = "【返還艇あり】"


def test_rows_to_frame_keeps_late_string_after_leading_nulls() -> None:
    rows = [
        {"race_id": i, "fetch_id": 1, "result_status": "confirmed", "remarks": None}
        for i in range(120)
    ]
    rows.append(
        {
            "race_id": 120,
            "fetch_id": 1,
            "result_status": "confirmed",
            "remarks": REMARKS,
        }
    )
    frame = rows_to_frame(rows, RACE_RESULTS_SCHEMA)
    assert frame.height == 121
    assert frame.schema["remarks"] == pl.String
    assert frame["remarks"].null_count() == 120
    assert frame.filter(pl.col("race_id") == 120)["remarks"][0] == REMARKS


def test_snapshot_repository_reads_mixed_null_and_refund_remarks() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = sample_tables()
    write_tables_to_sqlite(engine, tables)
    with engine.begin() as conn:
        for race_id in range(1000, 1120):
            conn.execute(
                text(
                    """
                    INSERT INTO races (id, race_date, stadium_number, race_number)
                    VALUES (:id, :race_date, 24, 1)
                    """
                ),
                {"id": race_id, "race_date": date(2024, 6, 2).isoformat()},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO race_results (race_id, fetch_id, result_status, remarks)
                    VALUES (:race_id, 4, 'confirmed', NULL)
                    """
                ),
                {"race_id": race_id},
            )
        conn.execute(
            text(
                """
                INSERT INTO races (id, race_date, stadium_number, race_number)
                VALUES (1120, :race_date, 24, 2)
                """
            ),
            {"race_date": date(2024, 6, 2).isoformat()},
        )
        conn.execute(
            text(
                """
                INSERT INTO race_results (race_id, fetch_id, result_status, remarks)
                VALUES (1120, 4, 'confirmed', :remarks)
                """
            ),
            {"remarks": REMARKS},
        )

    loaded = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[24],
        start_date=date(2024, 1, 1),
        end_date=date(2026, 12, 31),
    )
    remarks = loaded["race_results"]
    assert remarks.filter(pl.col("race_id") == 1120)["remarks"][0] == REMARKS
    assert remarks.filter(pl.col("remarks") == REMARKS).height == 1
