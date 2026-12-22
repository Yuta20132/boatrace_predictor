"""Load only the earlier program and result versions needed for a partial date range."""

from datetime import date

import polars as pl
from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from boatrace_predictor.repositories.frames import fetch_frame


def with_prior_history(
    engine: Engine | None,
    tables: dict[str, pl.DataFrame],
    start: date,
    history_start: date,
    stadiums: list[int],
) -> dict[str, pl.DataFrame]:
    if engine is None or start <= history_start or not stadiums:
        return tables
    columns = {col["name"] for col in inspect(engine).get_columns("entry_results")}
    course = "er.actual_course" if "actual_course" in columns else "NULL"
    rows = fetch_frame(
        engine,
        f"""
        SELECT r.id, r.race_date, r.stadium_number, r.race_number,
               p.entry_number, p.racer_number, p.fetch_id AS program_id,
               p.motor_id, p.motor_number, p.national_top_2_percent,
               pf.available_at_utc AS program_at, rr.fetch_id AS result_id,
               rf.available_at_utc AS result_at, rr.result_status, er.place_code,
               {course} AS actual_course
        FROM races r
        JOIN entry_programs p ON p.race_id = r.id
        JOIN source_fetches pf ON pf.id = p.fetch_id
        JOIN race_results rr ON rr.race_id = r.id
        JOIN source_fetches rf ON rf.id = rr.fetch_id
        LEFT JOIN entry_results er ON er.race_id = r.id AND er.fetch_id = rr.fetch_id
            AND er.entry_number = p.entry_number
        WHERE r.stadium_number IN :stadiums AND r.race_date >= :history_start
            AND r.race_date < :start
        """,
        {
            "id": pl.Int64,
            "race_date": pl.Date,
            "stadium_number": pl.Int64,
            "race_number": pl.Int64,
            "entry_number": pl.Int64,
            "racer_number": pl.Int64,
            "motor_id": pl.Int64,
            "motor_number": pl.Int64,
            "national_top_2_percent": pl.Float64,
            "program_id": pl.Int64,
            "program_at": pl.Datetime,
            "result_id": pl.Int64,
            "result_at": pl.Datetime,
            "result_status": pl.String,
            "place_code": pl.Int64,
            "actual_course": pl.Int64,
        },
        {"stadiums": stadiums, "history_start": history_start, "start": start},
        expanding=("stadiums",),
    )
    if rows.is_empty():
        return tables
    prior = {
        "races": rows.select("id", "race_date", "stadium_number", "race_number"),
        "entry_programs": rows.select(
            "entry_number",
            "racer_number",
            "motor_id",
            "motor_number",
            "national_top_2_percent",
            race_id="id",
            fetch_id="program_id",
        ),
        "race_results": rows.select("result_status", race_id="id", fetch_id="result_id"),
        "entry_results": rows.select(
            "entry_number", "place_code", "actual_course", race_id="id", fetch_id="result_id"
        ),
        "source_fetches": pl.concat(
            [
                rows.select(id="program_id", available_at_utc="program_at"),
                rows.select(id="result_id", available_at_utc="result_at"),
            ]
        ),
    }
    return {
        **tables,
        **{
            key: pl.concat([tables[key], frame.unique()], how="diagonal_relaxed")
            for key, frame in prior.items()
        },
    }
