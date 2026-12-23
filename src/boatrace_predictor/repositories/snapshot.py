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
TIDE_LIVE_SCHEMA = {
    "stadium_number": pl.Int64,
    "fetch_id": pl.Int64,
    "target_at_utc": pl.Datetime,
    "height_cm": pl.Float64,
}
MEETING_STANDINGS_SCHEMA = {
    "race_id": pl.Int64,
    "racer_number": pl.Int64,
    "fetch_id": pl.Int64,
    "meeting_points": pl.Float64,
    "meeting_rank": pl.Int64,
}
MEETING_STANDINGS_LIVE_SCHEMA = {
    "meeting_id": pl.Int64,
    "racer_number": pl.Int64,
    "fetch_id": pl.Int64,
    "ranking": pl.Int64,
    "points": pl.Float64,
}
MEETINGS_SCHEMA = {
    "id": pl.Int64,
    "stadium_number": pl.Int64,
    "start_date": pl.Date,
    "end_date": pl.Date,
}
RACE_MEETING_SCHEMA = {
    "id": pl.Int64,
    "meeting_id": pl.Int64,
    "stadium_number": pl.Int64,
    "race_date": pl.Date,
}
COMMENT_ANALYSES_SCHEMA = {
    "race_id": pl.Int64,
    "entry_number": pl.Int64,
    "fetch_id": pl.Int64,
    "comment_score": pl.Float64,
}
COMMENT_ANALYSES_LIVE_SCHEMA = {
    "race_id": pl.Int64,
    "racer_number": pl.Int64,
    "fetch_id": pl.Int64,
    "item_index": pl.Int64,
    "model_version": pl.String,
    "prompt_hash": pl.String,
    "published_at_utc": pl.String,
    "analyzed_at_utc": pl.Datetime,
    "acceleration_score": pl.Int64,
    "straight_score": pl.Int64,
    "turn_score": pl.Int64,
    "adjustment_planned": pl.Int64,
}


def _table_columns(inspector: object, table: str) -> set[str]:
    if not inspector.has_table(table):
        return set()
    return {column["name"] for column in inspector.get_columns(table)}


def _alias_live_tides(frame: pl.DataFrame) -> pl.DataFrame:
    renamed = frame
    if "target_at_utc" in renamed.columns and "observed_at_utc" not in renamed.columns:
        renamed = renamed.rename({"target_at_utc": "observed_at_utc"})
    if "height_cm" in renamed.columns and "tide_cm" not in renamed.columns:
        renamed = renamed.rename({"height_cm": "tide_cm"})
    return renamed.select([name for name in TIDE_SCHEMA if name in renamed.columns]).with_columns(
        [
            pl.col(name).cast(dtype, strict=False)
            for name, dtype in TIDE_SCHEMA.items()
            if name in renamed.columns
        ]
    )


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
        actual_select = ", ".join(
            name if name in entry_result_columns else f"NULL AS {name}"
            for name in ("actual_course", "actual_st")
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
        meeting_standings = self._fetch_meeting_standings(
            inspector,
            races,
            race_ids,
            stadium_numbers,
        )
        comment_analyses = self._fetch_comment_analyses(
            inspector,
            race_ids,
            entry_programs,
        )
        tides = self._fetch_tides(inspector, stadium_numbers)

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

    def _fetch_meeting_standings(
        self,
        inspector: object,
        races: pl.DataFrame,
        race_ids: list[int],
        stadium_numbers: list[int],
    ) -> pl.DataFrame:
        columns = _table_columns(inspector, "meeting_standings")
        if not columns or not race_ids:
            return pl.DataFrame(schema=MEETING_STANDINGS_SCHEMA)
        if {"race_id", "meeting_points", "meeting_rank"} <= columns:
            return fetch_frame(
                self._engine,
                """
                SELECT race_id, racer_number, fetch_id, meeting_points, meeting_rank
                FROM meeting_standings
                WHERE race_id IN :race_ids
                """,
                MEETING_STANDINGS_SCHEMA,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
        if not {"meeting_id", "racer_number", "fetch_id"} <= columns:
            return pl.DataFrame(schema=MEETING_STANDINGS_SCHEMA)

        race_meetings = self._race_meeting_ids(inspector, races, race_ids, stadium_numbers)
        meeting_ids = (
            [int(v) for v in race_meetings["meeting_id"].drop_nulls().unique().to_list()]
            if race_meetings.height
            else []
        )
        if not meeting_ids:
            return pl.DataFrame(schema=MEETING_STANDINGS_SCHEMA)

        points_sql = "points" if "points" in columns else "NULL AS points"
        ranking_sql = "ranking" if "ranking" in columns else "NULL AS ranking"
        standings = fetch_frame(
            self._engine,
            f"""
            SELECT meeting_id, racer_number, fetch_id, {ranking_sql}, {points_sql}
            FROM meeting_standings
            WHERE meeting_id IN :meeting_ids
            """,
            MEETING_STANDINGS_LIVE_SCHEMA,
            {"meeting_ids": meeting_ids},
            expanding=("meeting_ids",),
        )
        if standings.height == 0:
            return pl.DataFrame(schema=MEETING_STANDINGS_SCHEMA)
        joined = standings.join(
            race_meetings.select(
                pl.col("id").alias("race_id"),
                "meeting_id",
            ).drop_nulls("meeting_id"),
            on="meeting_id",
            how="inner",
        )
        if joined.height == 0:
            return pl.DataFrame(schema=MEETING_STANDINGS_SCHEMA)
        return joined.select(
            pl.col("race_id").cast(pl.Int64),
            pl.col("racer_number").cast(pl.Int64),
            pl.col("fetch_id").cast(pl.Int64),
            pl.col("points").cast(pl.Float64).alias("meeting_points"),
            pl.col("ranking").cast(pl.Int64).alias("meeting_rank"),
        )

    def _race_meeting_ids(
        self,
        inspector: object,
        races: pl.DataFrame,
        race_ids: list[int],
        stadium_numbers: list[int],
    ) -> pl.DataFrame:
        race_columns = _table_columns(inspector, "races")
        if "meeting_id" in race_columns:
            return fetch_frame(
                self._engine,
                """
                SELECT id, meeting_id, stadium_number, race_date
                FROM races
                WHERE id IN :race_ids
                """,
                RACE_MEETING_SCHEMA,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
        if not inspector.has_table("meetings") or races.height == 0:
            return pl.DataFrame(schema=RACE_MEETING_SCHEMA)
        meetings = fetch_frame(
            self._engine,
            """
            SELECT id, stadium_number, start_date, end_date
            FROM meetings
            WHERE stadium_number IN :stadium_numbers
            """,
            MEETINGS_SCHEMA,
            {"stadium_numbers": stadium_numbers or [0]},
            expanding=("stadium_numbers",),
        )
        rows = []
        for race in races.iter_rows(named=True):
            meeting_id = None
            race_date = race["race_date"]
            for meeting in meetings.iter_rows(named=True):
                if meeting["stadium_number"] != race["stadium_number"]:
                    continue
                start = meeting["start_date"]
                end = meeting["end_date"] or start
                if start is not None and start <= race_date <= end:
                    meeting_id = meeting["id"]
                    break
            rows.append(
                {
                    "id": race["id"],
                    "meeting_id": meeting_id,
                    "stadium_number": race["stadium_number"],
                    "race_date": race_date,
                }
            )
        return (
            pl.DataFrame(rows, schema=RACE_MEETING_SCHEMA)
            if rows
            else pl.DataFrame(schema=RACE_MEETING_SCHEMA)
        )

    def _fetch_comment_analyses(
        self,
        inspector: object,
        race_ids: list[int],
        entry_programs: pl.DataFrame,
    ) -> pl.DataFrame:
        columns = _table_columns(inspector, "racer_comment_analyses")
        if not columns or not race_ids:
            return pl.DataFrame(schema=COMMENT_ANALYSES_SCHEMA)
        if {"race_id", "entry_number", "comment_score"} <= columns:
            return fetch_frame(
                self._engine,
                """
                SELECT race_id, entry_number, fetch_id, comment_score
                FROM racer_comment_analyses
                WHERE race_id IN :race_ids
                """,
                COMMENT_ANALYSES_SCHEMA,
                {"race_ids": race_ids},
                expanding=("race_ids",),
            )
        comment_columns = _table_columns(inspector, "racer_comments")
        required = set(COMMENT_ANALYSES_LIVE_SCHEMA) - {
            "race_id",
            "racer_number",
            "published_at_utc",
        }
        required_comments = {
            "fetch_id",
            "item_index",
            "stadium_number",
            "race_id",
            "racer_number",
            "published_at_utc",
            "page_date",
            "comment_type",
        }
        if (
            not required <= columns
            or not required_comments <= comment_columns
            or entry_programs.is_empty()
        ):
            return pl.DataFrame(schema=COMMENT_ANALYSES_SCHEMA)
        analyses = fetch_frame(
            self._engine,
            """
            SELECT r.id AS race_id, c.racer_number, c.fetch_id, c.item_index,
                   c.published_at_utc, a.analyzed_at_utc, a.model_version, a.prompt_hash,
                   a.acceleration_score, a.straight_score, a.turn_score, a.adjustment_planned
            FROM races r JOIN racer_comments c ON c.stadium_number = r.stadium_number
              AND (c.race_id = r.id OR (c.race_id IS NULL AND c.page_date = r.race_date))
            JOIN racer_comment_analyses a ON a.fetch_id = c.fetch_id AND a.item_index = c.item_index
            WHERE r.id IN :race_ids
              AND c.comment_type IN ('before_race','preinspection','update','before')
            """,
            COMMENT_ANALYSES_LIVE_SCHEMA,
            {"race_ids": race_ids},
            expanding=("race_ids",),
        )
        entries = entry_programs.select("race_id", "entry_number", "racer_number").unique()
        return analyses.join(entries, on=["race_id", "racer_number"], how="inner").with_columns(
            pl.lit(None, dtype=pl.Float64).alias("comment_score")
        )

    def _fetch_tides(self, inspector: object, stadium_numbers: list[int]) -> pl.DataFrame:
        columns = _table_columns(inspector, "tide_observations")
        if not columns:
            return pl.DataFrame(schema=TIDE_SCHEMA)
        if {"observed_at_utc", "tide_cm"} <= columns:
            return fetch_frame(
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
        if not {"stadium_number", "fetch_id", "target_at_utc", "height_cm"} <= columns:
            return pl.DataFrame(schema=TIDE_SCHEMA)
        live = fetch_frame(
            self._engine,
            """
            SELECT stadium_number, fetch_id, target_at_utc, height_cm
            FROM tide_observations
            WHERE stadium_number IN :stadium_numbers
            """,
            TIDE_LIVE_SCHEMA,
            {"stadium_numbers": stadium_numbers or [0]},
            expanding=("stadium_numbers",),
        )
        if live.height == 0:
            return pl.DataFrame(schema=TIDE_SCHEMA)
        return _alias_live_tides(live)
