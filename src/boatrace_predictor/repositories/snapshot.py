"""Read-only snapshot queries for dataset assembly."""

from __future__ import annotations

from datetime import date

import polars as pl
from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from boatrace_predictor.repositories.frames import fetch_frame

RACES_SCHEMA = {
    "id": pl.Int64,
    "race_date": pl.Date,
    "stadium_number": pl.Int64,
    "race_number": pl.Int64,
}
STADIUMS_SCHEMA = {"stadium_number": pl.Int64, "name": pl.String}
RACE_ENTRIES_SCHEMA = {"race_id": pl.Int64, "entry_number": pl.Int64}
FETCHES_SCHEMA = {
    "id": pl.Int64,
    "source_kind": pl.String,
    "available_at_utc": pl.Datetime,
    "fetched_at_utc": pl.Datetime,
}
RACE_PROGRAMS_SCHEMA = {
    "race_id": pl.Int64,
    "fetch_id": pl.Int64,
    "closed_at_utc": pl.Datetime,
    "grade_number": pl.Int64,
    "distance_m": pl.Int64,
    "day_number": pl.Int64,
    "is_night": pl.Boolean,
}
ENTRY_PROGRAMS_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "racer_number": pl.Int64,
    "rank_number": pl.Int64,
    "branch_number": pl.Int64,
    "birthplace_number": pl.Int64,
    "age": pl.Int64,
    "weight_kg": pl.Float64,
    "flying_count": pl.Int64,
    "late_count": pl.Int64,
    "average_st": pl.Float64,
    "national_win_rate": pl.Float64,
    "local_win_rate": pl.Float64,
    "national_top_2_percent": pl.Float64,
    "national_top_3_percent": pl.Float64,
    "local_top_2_percent": pl.Float64,
    "local_top_3_percent": pl.Float64,
    "motor_number": pl.Int64,
    "boat_number": pl.Int64,
    "motor_top_2_percent": pl.Float64,
    "motor_top_3_percent": pl.Float64,
    "boat_top_2_percent": pl.Float64,
    "boat_top_3_percent": pl.Float64,
    "motor_id": pl.Int64,
    "boat_id": pl.Int64,
}
PREVIEWS_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "exhibition_course": pl.Int64,
    "exhibition_st": pl.Float64,
    "exhibition_time_sec": pl.Float64,
    "weight_kg": pl.Float64,
    "weight_adjustment_kg": pl.Float64,
    "tilt_deg": pl.Float64,
}
WEATHER_SCHEMA = {
    "race_id": pl.Int64,
    "fetch_id": pl.Int64,
    "phase": pl.String,
    "weather_number": pl.Int64,
    "wind_speed_mps": pl.Int64,
    "wind_direction_number": pl.Int64,
    "wave_height_cm": pl.Int64,
    "air_temperature_c": pl.Float64,
    "water_temperature_c": pl.Float64,
}
CONDITIONS_SCHEMA = {
    "race_id": pl.Int64,
    "fetch_id": pl.Int64,
    "is_cancelled": pl.Boolean,
    "withdrawn_entries": pl.String,
    "race_status": pl.String,
}
RACE_RESULTS_SCHEMA = {
    "race_id": pl.Int64,
    "fetch_id": pl.Int64,
    "result_status": pl.String,
    "remarks": pl.String,
}
ENTRY_RESULTS_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "place_code": pl.Int64,
    "place_label": pl.String,
    "actual_course": pl.Int64,
    "actual_st": pl.Float64,
}
ORIGINAL_EXHIBITIONS_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "lap_time_sec": pl.Float64,
    "half_lap_time_sec": pl.Float64,
    "turn_time_sec": pl.Float64,
    "straight_time_sec": pl.Float64,
}
TIDE_SCHEMA = {
    "stadium_number": pl.Int64,
    "fetch_id": pl.Int64,
    "observed_at_utc": pl.Datetime,
    "tide_cm": pl.Float64,
}
MEETING_STANDINGS_SCHEMA = {
    "race_id": pl.Int64,
    "racer_number": pl.Int64,
    "fetch_id": pl.Int64,
    "meeting_points": pl.Float64,
    "meeting_rank": pl.Int64,
}
COMMENT_ANALYSES_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "comment_score": pl.Float64,
}


class SnapshotRepository:
    """Fetch versioned collector rows for a stadium and date range."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def fetch_dataset_tables(
        self,
        stadium_numbers: list[int],
        start_date: date,
        end_date: date,
    ) -> dict[str, pl.DataFrame]:
        stadiums = fetch_frame(
            self._engine,
            "SELECT stadium_number, name FROM stadiums",
            STADIUMS_SCHEMA,
        )
        if not stadium_numbers:
            races = pl.DataFrame(schema=RACES_SCHEMA)
        else:
            races = fetch_frame(
                self._engine,
                """
                SELECT id, race_date, stadium_number, race_number
                FROM races
                WHERE stadium_number IN :stadium_numbers
                  AND race_date >= :start_date
                  AND race_date <= :end_date
                ORDER BY race_date, stadium_number, race_number
                """,
                RACES_SCHEMA,
                {
                    "stadium_numbers": stadium_numbers,
                    "start_date": start_date,
                    "end_date": end_date,
                },
                expanding=("stadium_numbers",),
            )

        race_ids = races["id"].to_list() if races.height else []

        def by_race(sql: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
            if not race_ids:
                return pl.DataFrame(schema=schema)
            return fetch_frame(
                self._engine,
                sql,
                schema,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )

        race_entries = by_race(
            """
            SELECT race_id, entry_number
            FROM race_entries
            WHERE race_id IN :race_ids
            ORDER BY race_id, entry_number
            """,
            RACE_ENTRIES_SCHEMA,
        )
        race_programs = by_race(
            """
            SELECT race_id, fetch_id, closed_at_utc, grade_number, distance_m, day_number, is_night
            FROM race_programs
            WHERE race_id IN :race_ids
            """,
            RACE_PROGRAMS_SCHEMA,
        )
        entry_programs = by_race(
            """
            SELECT
                race_id, entry_number, fetch_id, racer_number, rank_number, branch_number,
                birthplace_number, age, weight_kg, flying_count, late_count, average_st,
                national_win_rate, local_win_rate, national_top_2_percent, national_top_3_percent,
                local_top_2_percent, local_top_3_percent, motor_number, boat_number,
                motor_top_2_percent, motor_top_3_percent, boat_top_2_percent, boat_top_3_percent,
                motor_id, boat_id
            FROM entry_programs
            WHERE race_id IN :race_ids
            """,
            ENTRY_PROGRAMS_SCHEMA,
        )
        previews = by_race(
            """
            SELECT
                race_id, entry_number, fetch_id, exhibition_course, exhibition_st,
                exhibition_time_sec, weight_kg, weight_adjustment_kg, tilt_deg
            FROM entry_previews
            WHERE race_id IN :race_ids
            """,
            PREVIEWS_SCHEMA,
        )
        weather = by_race(
            """
            SELECT
                race_id, fetch_id, phase, weather_number, wind_speed_mps,
                wind_direction_number, wave_height_cm, air_temperature_c, water_temperature_c
            FROM race_weather
            WHERE race_id IN :race_ids
            """,
            WEATHER_SCHEMA,
        )
        conditions = by_race(
            """
            SELECT race_id, fetch_id, is_cancelled, withdrawn_entries, race_status
            FROM race_conditions
            WHERE race_id IN :race_ids
            """,
            CONDITIONS_SCHEMA,
        )
        race_results = by_race(
            """
            SELECT race_id, fetch_id, result_status, remarks
            FROM race_results
            WHERE race_id IN :race_ids
            """,
            RACE_RESULTS_SCHEMA,
        )
        inspector = inspect(self._engine)
        entry_result_columns = (
            {column["name"] for column in inspector.get_columns("entry_results")}
            if inspector.has_table("entry_results")
            else set()
        )
        actual_select = (
            "actual_course, actual_st"
            if {"actual_course", "actual_st"} <= entry_result_columns
            else "NULL AS actual_course, NULL AS actual_st"
        )
        entry_results = by_race(
            f"""
            SELECT race_id, entry_number, fetch_id, place_code, place_label, {actual_select}
            FROM entry_results
            WHERE race_id IN :race_ids
            """,
            ENTRY_RESULTS_SCHEMA,
        )

        def optional_by_race(table: str, sql: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
            if not race_ids or not inspector.has_table(table):
                return pl.DataFrame(schema=schema)
            return by_race(sql, schema)

        original_exhibitions = optional_by_race(
            "original_exhibitions",
            """
            SELECT race_id, entry_number, fetch_id, lap_time_sec, half_lap_time_sec,
                   turn_time_sec, straight_time_sec
            FROM original_exhibitions
            WHERE race_id IN :race_ids
            """,
            ORIGINAL_EXHIBITIONS_SCHEMA,
        )
        meeting_standings = optional_by_race(
            "meeting_standings",
            """
            SELECT race_id, racer_number, fetch_id, meeting_points, meeting_rank
            FROM meeting_standings
            WHERE race_id IN :race_ids
            """,
            MEETING_STANDINGS_SCHEMA,
        )
        comment_analyses = optional_by_race(
            "racer_comment_analyses",
            """
            SELECT race_id, entry_number, fetch_id, comment_score
            FROM racer_comment_analyses
            WHERE race_id IN :race_ids
            """,
            COMMENT_ANALYSES_SCHEMA,
        )
        if inspector.has_table("tide_observations"):
            tides = fetch_frame(
                self._engine,
                """
                SELECT stadium_number, fetch_id, observed_at_utc, tide_cm
                FROM tide_observations
                WHERE stadium_number IN :stadium_numbers
                """,
                TIDE_SCHEMA,
                {"stadium_numbers": stadium_numbers or [0]},
                expanding=("stadium_numbers",),
            )
        else:
            tides = pl.DataFrame(schema=TIDE_SCHEMA)

        fetch_ids: set[int] = set()
        for frame in (
            race_programs,
            entry_programs,
            previews,
            weather,
            conditions,
            race_results,
            original_exhibitions,
            meeting_standings,
            comment_analyses,
            tides,
        ):
            if frame.height and "fetch_id" in frame.columns:
                fetch_ids.update(int(v) for v in frame["fetch_id"].to_list() if v is not None)

        if fetch_ids:
            fetches = fetch_frame(
                self._engine,
                """
                SELECT id, source_kind, available_at_utc, fetched_at_utc
                FROM source_fetches
                WHERE id IN :fetch_ids
                """,
                FETCHES_SCHEMA,
                {"fetch_ids": sorted(fetch_ids)},
                expanding=("fetch_ids",),
            )
        else:
            fetches = pl.DataFrame(schema=FETCHES_SCHEMA)

        return {
            "stadiums": stadiums,
            "races": races,
            "race_entries": race_entries,
            "source_fetches": fetches,
            "race_programs": race_programs,
            "entry_programs": entry_programs,
            "entry_previews": previews,
            "race_weather": weather,
            "race_conditions": conditions,
            "race_results": race_results,
            "entry_results": entry_results,
            "original_exhibitions": original_exhibitions,
            "meeting_standings": meeting_standings,
            "racer_comment_analyses": comment_analyses,
            "tide_observations": tides,
        }
