"""Read-only queries for race data."""

from datetime import date
from typing import Any

import polars as pl
from sqlalchemy import text
from sqlalchemy.engine import Engine


class RaceRepository:
    """Repository for fetching race and entry records from shared MySQL."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def check_connection(self) -> dict[str, Any]:
        """Verify DB connectivity and read-only session mode."""
        with self._engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """
                    SELECT
                        DATABASE() AS db_name,
                        VERSION() AS db_version,
                        @@SESSION.transaction_read_only AS read_only
                    """
                    )
                )
                .mappings()
                .one()
            )
            return dict(row)

    def fetch_latest_race_date(self, stadium_number: int) -> date | None:
        """Return the latest available race_date for the given stadium."""
        with self._engine.connect() as conn:
            result = conn.execute(
                text(
                    """
                    SELECT MAX(race_date) AS latest_date
                    FROM races
                    WHERE stadium_number = :stadium_number
                    """
                ),
                {"stadium_number": stadium_number},
            ).scalar_one()
            if isinstance(result, str):
                return date.fromisoformat(result)
            return result

    def fetch_races_by_date(self, stadium_number: int, race_date: date) -> pl.DataFrame:
        """Fetch one day of races and entries for a stadium without modifying any tables."""
        query = text(
            """
            SELECT
                r.id AS race_id,
                r.race_date,
                r.stadium_number,
                s.name AS stadium_name,
                r.race_number,
                re.entry_number
            FROM races AS r
            LEFT JOIN stadiums AS s
                ON s.stadium_number = r.stadium_number
            LEFT JOIN race_entries AS re
                ON re.race_id = r.id
            WHERE r.stadium_number = :stadium_number
              AND r.race_date = :race_date
            ORDER BY r.race_number ASC, re.entry_number ASC
            """
        )
        with self._engine.connect() as conn:
            rows = (
                conn.execute(
                    query,
                    {"stadium_number": stadium_number, "race_date": race_date},
                )
                .mappings()
                .all()
            )

        if not rows:
            return pl.DataFrame(
                schema={
                    "race_id": pl.Int64,
                    "race_date": pl.Date,
                    "stadium_number": pl.Int64,
                    "stadium_name": pl.String,
                    "race_number": pl.Int64,
                    "entry_number": pl.Int64,
                }
            )

        return pl.DataFrame([dict(row) for row in rows])
