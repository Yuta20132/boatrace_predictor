"""In-memory collector tables for dataset tests. Not real race data."""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
from sqlalchemy import text
from sqlalchemy.engine import Engine


def _dt(text: str) -> datetime:
    return datetime.fromisoformat(text)


def sample_tables() -> dict[str, pl.DataFrame]:
    """Four Omura races covering a valid result, a late preview, a short field, and a tie."""
    races = pl.DataFrame(
        {
            "id": [101, 102, 103, 104, 201],
            "race_date": [
                date(2024, 6, 1),
                date(2024, 6, 1),
                date(2025, 3, 1),
                date(2026, 2, 1),
                date(2024, 6, 1),
            ],
            "stadium_number": [24, 24, 24, 24, 12],
            "race_number": [1, 2, 1, 1, 1],
        }
    )
    stadiums = pl.DataFrame({"stadium_number": [12, 24], "name": ["住之江", "大村"]})

    entry_rows: list[dict[str, int]] = []
    for race_id, count in ((101, 6), (102, 6), (103, 5), (104, 6), (201, 6)):
        for entry in range(1, count + 1):
            entry_rows.append({"race_id": race_id, "entry_number": entry})
    race_entries = pl.DataFrame(entry_rows)

    fetches = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "source_kind": ["open_api"] * 7,
            "fetched_at_utc": [
                _dt("2024-06-01T02:00:00"),
                _dt("2024-06-01T03:20:00"),
                _dt("2024-06-01T03:40:00"),
                _dt("2024-06-01T05:00:00"),
                _dt("2024-06-01T02:10:00"),
                _dt("2025-03-01T02:00:00"),
                _dt("2026-02-01T02:00:00"),
            ],
            "available_at_utc": [
                _dt("2024-06-01T02:00:00"),
                _dt("2024-06-01T03:20:00"),
                _dt("2024-06-01T03:40:00"),
                _dt("2024-06-01T05:00:00"),
                _dt("2024-06-01T02:10:00"),
                _dt("2025-03-01T02:00:00"),
                _dt("2026-02-01T02:00:00"),
            ],
        }
    )

    # Race 101 deadline 03:30 UTC → prediction 03:25. Fetch 3 at 03:40 is after prediction.
    race_programs = pl.DataFrame(
        {
            "race_id": [101, 102, 103, 104, 201],
            "fetch_id": [1, 5, 6, 7, 1],
            "closed_at_utc": [
                _dt("2024-06-01T03:30:00"),
                _dt("2024-06-01T04:00:00"),
                _dt("2025-03-01T03:30:00"),
                _dt("2026-02-01T03:30:00"),
                _dt("2024-06-01T03:30:00"),
            ],
            "grade_number": [1, 1, 1, 1, 1],
            "distance_m": [1800, 1800, 1800, 1800, 1800],
            "day_number": [1, 1, 1, 1, 1],
            "is_night": [False, False, False, False, False],
        }
    )

    program_rows = []
    preview_rows = []
    result_rows = []
    for race_id, fetch_id, count in (
        (101, 1, 6),
        (102, 5, 6),
        (103, 6, 5),
        (104, 7, 6),
        (201, 1, 6),
    ):
        for entry in range(1, count + 1):
            program_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "racer_number": 4000 + entry,
                    "rank_number": entry,
                    "branch_number": 1,
                    "birthplace_number": 1,
                    "age": 30 + entry,
                    "weight_kg": 52.0,
                    "flying_count": 0,
                    "late_count": 0,
                    "average_st": 0.16,
                    "national_win_rate": 7.0 - entry * 0.1,
                    "local_win_rate": 6.5 - entry * 0.1,
                    "national_top_2_percent": 40.0,
                    "national_top_3_percent": 55.0,
                    "local_top_2_percent": 38.0,
                    "local_top_3_percent": 50.0,
                    "motor_number": 10 + entry,
                    "boat_number": 20 + entry,
                    "motor_top_2_percent": 35.0,
                    "motor_top_3_percent": 50.0,
                    "boat_top_2_percent": 34.0,
                    "boat_top_3_percent": 48.0,
                    "motor_id": None,
                    "boat_id": None,
                }
            )
            if race_id != 103:
                preview_rows.append(
                    {
                        "race_id": race_id,
                        "entry_number": entry,
                        "fetch_id": 2 if race_id == 101 else fetch_id,
                        "exhibition_course": entry,
                        "exhibition_st": 0.15,
                        "exhibition_time_sec": 6.70 + entry * 0.01,
                        "weight_kg": 52.0,
                        "weight_adjustment_kg": 0.0,
                        "tilt_deg": -0.5,
                    }
                )

    # Late preview for race 101 published after prediction time; must be ignored.
    for entry in range(1, 7):
        preview_rows.append(
            {
                "race_id": 101,
                "entry_number": entry,
                "fetch_id": 3,
                "exhibition_course": 7 - entry,
                "exhibition_st": 0.01,
                "exhibition_time_sec": 6.50,
                "weight_kg": 51.0,
                "weight_adjustment_kg": 0.0,
                "tilt_deg": 0.0,
            }
        )

    finishes = {
        101: [1, 2, 3, 4, 5, 6],
        102: [2, 1, 3, 4, 5, 6],
        104: [1, 1, 3, 4, 5, 6],
        201: [1, 2, 3, 4, 5, 6],
    }
    race_results_rows = []
    for race_id, fetch_id in ((101, 4), (102, 4), (104, 7), (201, 4)):
        race_results_rows.append(
            {
                "race_id": race_id,
                "fetch_id": fetch_id,
                "result_status": "confirmed",
                "remarks": None,
            }
        )
        for entry, place in enumerate(finishes[race_id], start=1):
            result_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "place_code": place,
                    "place_label": str(place),
                }
            )

    weather = pl.DataFrame(
        {
            "race_id": [101, 101, 102, 103, 104, 201],
            "fetch_id": [2, 4, 5, 6, 7, 2],
            "phase": ["preview", "result", "preview", "preview", "preview", "preview"],
            "weather_number": [1, 1, 2, 1, 1, 1],
            "wind_speed_mps": [3, 9, 2, 1, 1, 1],
            "wind_direction_number": [4, 8, 5, 1, 1, 1],
            "wave_height_cm": [2, 8, 1, 1, 1, 1],
            "air_temperature_c": [20.0, 21.0, 19.0, 18.0, 18.0, 18.0],
            "water_temperature_c": [18.0, 19.0, 17.0, 16.0, 16.0, 16.0],
        }
    )
    conditions = pl.DataFrame(
        {
            "race_id": [101, 102, 103, 104, 201],
            "fetch_id": [1, 5, 6, 7, 1],
            "is_cancelled": [False, False, False, False, False],
            "withdrawn_entries": [None, None, None, None, None],
            "race_status": ["held", "held", "held", "held", "held"],
        }
    )

    return {
        "stadiums": stadiums,
        "races": races,
        "race_entries": race_entries,
        "source_fetches": fetches,
        "race_programs": race_programs,
        "entry_programs": pl.DataFrame(program_rows),
        "entry_previews": pl.DataFrame(preview_rows),
        "race_weather": weather,
        "race_conditions": conditions,
        "race_results": pl.DataFrame(race_results_rows),
        "entry_results": pl.DataFrame(result_rows),
    }


def bulk_historical_tables() -> dict[str, pl.DataFrame]:
    """One reconstructed race and one race whose collector rows arrived after the deadline."""
    tables = sample_tables()
    race_id = 301
    races = tables["races"].vstack(
        pl.DataFrame(
            {
                "id": [race_id],
                "race_date": [date(2024, 6, 1)],
                "stadium_number": [24],
                "race_number": [3],
            }
        )
    )
    race_entries = tables["race_entries"].vstack(
        pl.DataFrame(
            {
                "race_id": [race_id] * 6,
                "entry_number": [1, 2, 3, 4, 5, 6],
            }
        )
    )
    fetches = tables["source_fetches"].vstack(
        pl.DataFrame(
            {
                "id": [8, 9],
                "source_kind": ["open_api", "open_api"],
                "fetched_at_utc": [_dt("2024-06-02T00:00:00"), _dt("2024-06-02T01:00:00")],
                "available_at_utc": [_dt("2024-06-02T00:00:00"), _dt("2024-06-02T01:00:00")],
            }
        )
    )
    race_programs = tables["race_programs"].vstack(
        pl.DataFrame(
            {
                "race_id": [race_id],
                "fetch_id": [8],
                "closed_at_utc": [_dt("2024-06-01T03:30:00")],
                "grade_number": [1],
                "distance_m": [1800],
                "day_number": [1],
                "is_night": [False],
            }
        )
    )

    program_rows = []
    preview_rows = []
    result_rows = []
    source_program = tables["entry_programs"].filter(pl.col("race_id") == 101)
    for row in source_program.iter_rows(named=True):
        copied = dict(row)
        copied["race_id"] = race_id
        copied["fetch_id"] = 8
        program_rows.append(copied)
        preview_rows.append(
            {
                "race_id": race_id,
                "entry_number": row["entry_number"],
                "fetch_id": 8,
                "exhibition_course": row["entry_number"],
                "exhibition_st": 0.14,
                "exhibition_time_sec": 6.80 + row["entry_number"] * 0.01,
                "weight_kg": 52.0,
                "weight_adjustment_kg": 0.0,
                "tilt_deg": -0.5,
            }
        )
        result_rows.append(
            {
                "race_id": race_id,
                "entry_number": row["entry_number"],
                "fetch_id": 9,
                "place_code": row["entry_number"],
                "place_label": str(row["entry_number"]),
            }
        )

    weather = tables["race_weather"].vstack(
        pl.DataFrame(
            {
                "race_id": [race_id, race_id],
                "fetch_id": [8, 9],
                "phase": ["preview", "result"],
                "weather_number": [1, 1],
                "wind_speed_mps": [4, 11],
                "wind_direction_number": [2, 8],
                "wave_height_cm": [3, 9],
                "air_temperature_c": [21.0, 22.0],
                "water_temperature_c": [19.0, 20.0],
            }
        )
    )
    conditions = tables["race_conditions"].vstack(
        pl.DataFrame(
            {
                "race_id": [race_id],
                "fetch_id": [8],
                "is_cancelled": [False],
                "withdrawn_entries": [None],
                "race_status": ["held"],
            }
        )
    )
    race_results = tables["race_results"].vstack(
        pl.DataFrame(
            {
                "race_id": [race_id],
                "fetch_id": [9],
                "result_status": ["confirmed"],
                "remarks": [None],
            }
        )
    )

    tables.update(
        {
            "races": races,
            "race_entries": race_entries,
            "source_fetches": fetches,
            "race_programs": race_programs,
            "entry_programs": tables["entry_programs"].vstack(pl.DataFrame(program_rows)),
            "entry_previews": tables["entry_previews"].vstack(pl.DataFrame(preview_rows)),
            "race_weather": weather,
            "race_conditions": conditions,
            "race_results": race_results,
            "entry_results": tables["entry_results"].vstack(pl.DataFrame(result_rows)),
        }
    )
    return tables


def bulk_missing_result_tables(completed_races: int = 120) -> dict[str, pl.DataFrame]:
    """Bulk Omura races fetched after the deadline, with a late missing_result race.

    The first ``completed_races`` rows have an empty exclusion reason. The last
    race has no result, so labels produce ``missing_result``. Polars infers
    schema from the first 100 rows, so this mix must stay readable.
    """
    race_date = date(2026, 11, 15)
    closed_at = _dt("2026-11-15T03:30:00")
    program_fetch = 20
    result_fetch = 21
    race_ids = list(range(1000, 1000 + completed_races + 1))
    missing_race_id = race_ids[-1]

    races = pl.DataFrame(
        {
            "id": race_ids,
            "race_date": [race_date] * len(race_ids),
            "stadium_number": [24] * len(race_ids),
            "race_number": list(range(1, len(race_ids) + 1)),
        }
    )
    stadiums = pl.DataFrame({"stadium_number": [24], "name": ["大村"]})
    fetches = pl.DataFrame(
        {
            "id": [program_fetch, result_fetch],
            "source_kind": ["open_api", "open_api"],
            "fetched_at_utc": [_dt("2026-11-16T00:00:00"), _dt("2026-11-16T01:00:00")],
            "available_at_utc": [_dt("2026-11-16T00:00:00"), _dt("2026-11-16T01:00:00")],
        }
    )

    entry_rows = []
    program_rows = []
    preview_rows = []
    result_rows = []
    race_program_rows = []
    weather_rows = []
    condition_rows = []
    race_result_rows = []
    for race_id in race_ids:
        race_program_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "closed_at_utc": closed_at,
                "grade_number": 1,
                "distance_m": 1800,
                "day_number": 1,
                "is_night": False,
            }
        )
        weather_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "phase": "preview",
                "weather_number": 1,
                "wind_speed_mps": 3,
                "wind_direction_number": 2,
                "wave_height_cm": 2,
                "air_temperature_c": 18.0,
                "water_temperature_c": 16.0,
            }
        )
        condition_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "is_cancelled": False,
                "withdrawn_entries": None,
                "race_status": "held",
            }
        )
        if race_id != missing_race_id:
            race_result_rows.append(
                {
                    "race_id": race_id,
                    "fetch_id": result_fetch,
                    "result_status": "confirmed",
                    "remarks": None,
                }
            )
        for entry in range(1, 7):
            entry_rows.append({"race_id": race_id, "entry_number": entry})
            program_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": program_fetch,
                    "racer_number": 4000 + entry,
                    "rank_number": entry,
                    "branch_number": 1,
                    "birthplace_number": 1,
                    "age": 30 + entry,
                    "weight_kg": 52.0,
                    "flying_count": 0,
                    "late_count": 0,
                    "average_st": 0.16,
                    "national_win_rate": 7.0 - entry * 0.1,
                    "local_win_rate": 6.5 - entry * 0.1,
                    "national_top_2_percent": 40.0,
                    "national_top_3_percent": 55.0,
                    "local_top_2_percent": 38.0,
                    "local_top_3_percent": 50.0,
                    "motor_number": 10 + entry,
                    "boat_number": 20 + entry,
                    "motor_top_2_percent": 35.0,
                    "motor_top_3_percent": 50.0,
                    "boat_top_2_percent": 34.0,
                    "boat_top_3_percent": 48.0,
                    "motor_id": None,
                    "boat_id": None,
                }
            )
            preview_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": program_fetch,
                    "exhibition_course": entry,
                    "exhibition_st": 0.15,
                    "exhibition_time_sec": 6.70 + entry * 0.01,
                    "weight_kg": 52.0,
                    "weight_adjustment_kg": 0.0,
                    "tilt_deg": -0.5,
                }
            )
            if race_id != missing_race_id:
                result_rows.append(
                    {
                        "race_id": race_id,
                        "entry_number": entry,
                        "fetch_id": result_fetch,
                        "place_code": entry,
                        "place_label": str(entry),
                    }
                )

    return {
        "stadiums": stadiums,
        "races": races,
        "race_entries": pl.DataFrame(entry_rows),
        "source_fetches": fetches,
        "race_programs": pl.DataFrame(race_program_rows),
        "entry_programs": pl.DataFrame(program_rows),
        "entry_previews": pl.DataFrame(preview_rows),
        "race_weather": pl.DataFrame(weather_rows),
        "race_conditions": pl.DataFrame(condition_rows),
        "race_results": pl.DataFrame(race_result_rows),
        "entry_results": pl.DataFrame(result_rows),
    }


def bulk_validation_year_tables(race_count: int = 4) -> dict[str, pl.DataFrame]:
    """Labeled 2025 Omura races whose collector rows arrived after the deadline."""
    race_date = date(2025, 3, 1)
    closed_at = _dt("2025-03-01T03:30:00")
    program_fetch = 50
    result_fetch = 51
    race_ids = list(range(2000, 2000 + race_count))

    races = pl.DataFrame(
        {
            "id": race_ids,
            "race_date": [race_date] * len(race_ids),
            "stadium_number": [24] * len(race_ids),
            "race_number": list(range(1, len(race_ids) + 1)),
        }
    )
    stadiums = pl.DataFrame({"stadium_number": [24], "name": ["大村"]})
    fetches = pl.DataFrame(
        {
            "id": [program_fetch, result_fetch],
            "source_kind": ["open_api", "open_api"],
            "fetched_at_utc": [_dt("2025-03-02T00:00:00"), _dt("2025-03-02T01:00:00")],
            "available_at_utc": [_dt("2025-03-02T00:00:00"), _dt("2025-03-02T01:00:00")],
        }
    )

    entry_rows = []
    program_rows = []
    preview_rows = []
    result_rows = []
    race_program_rows = []
    weather_rows = []
    condition_rows = []
    race_result_rows = []
    for race_id in race_ids:
        race_program_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "closed_at_utc": closed_at,
                "grade_number": 1,
                "distance_m": 1800,
                "day_number": 1,
                "is_night": False,
            }
        )
        weather_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "phase": "preview",
                "weather_number": 1,
                "wind_speed_mps": 3,
                "wind_direction_number": 2,
                "wave_height_cm": 2,
                "air_temperature_c": 18.0,
                "water_temperature_c": 16.0,
            }
        )
        condition_rows.append(
            {
                "race_id": race_id,
                "fetch_id": program_fetch,
                "is_cancelled": False,
                "withdrawn_entries": None,
                "race_status": "held",
            }
        )
        race_result_rows.append(
            {
                "race_id": race_id,
                "fetch_id": result_fetch,
                "result_status": "confirmed",
                "remarks": None,
            }
        )
        for entry in range(1, 7):
            entry_rows.append({"race_id": race_id, "entry_number": entry})
            program_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": program_fetch,
                    "racer_number": 4000 + entry,
                    "rank_number": entry,
                    "branch_number": 1,
                    "birthplace_number": 1,
                    "age": 30 + entry,
                    "weight_kg": 52.0,
                    "flying_count": 0,
                    "late_count": 0,
                    "average_st": 0.16,
                    "national_win_rate": 7.0 - entry * 0.1,
                    "local_win_rate": 6.5 - entry * 0.1,
                    "national_top_2_percent": 40.0,
                    "national_top_3_percent": 55.0,
                    "local_top_2_percent": 38.0,
                    "local_top_3_percent": 50.0,
                    "motor_number": 10 + entry,
                    "boat_number": 20 + entry,
                    "motor_top_2_percent": 35.0,
                    "motor_top_3_percent": 50.0,
                    "boat_top_2_percent": 34.0,
                    "boat_top_3_percent": 48.0,
                    "motor_id": None,
                    "boat_id": None,
                }
            )
            preview_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": program_fetch,
                    "exhibition_course": entry,
                    "exhibition_st": 0.15,
                    "exhibition_time_sec": 6.70 + entry * 0.01,
                    "weight_kg": 52.0,
                    "weight_adjustment_kg": 0.0,
                    "tilt_deg": -0.5,
                }
            )
            result_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": result_fetch,
                    "place_code": entry,
                    "place_label": str(entry),
                }
            )

    return {
        "stadiums": stadiums,
        "races": races,
        "race_entries": pl.DataFrame(entry_rows),
        "source_fetches": fetches,
        "race_programs": pl.DataFrame(race_program_rows),
        "entry_programs": pl.DataFrame(program_rows),
        "entry_previews": pl.DataFrame(preview_rows),
        "race_weather": pl.DataFrame(weather_rows),
        "race_conditions": pl.DataFrame(condition_rows),
        "race_results": pl.DataFrame(race_result_rows),
        "entry_results": pl.DataFrame(result_rows),
    }


def empty_collector_tables() -> dict[str, pl.DataFrame]:
    """Collector tables with schema and zero rows."""
    return {name: frame.head(0) for name, frame in sample_tables().items()}


def status_condition_tables() -> dict[str, pl.DataFrame]:
    """Sample tables plus a cancelled race, a withdrawn race, and a changed deadline."""
    tables = sample_tables()
    extra_races = pl.DataFrame(
        {
            "id": [105, 106],
            "race_date": [date(2024, 6, 1), date(2024, 6, 1)],
            "stadium_number": [24, 24],
            "race_number": [4, 5],
        }
    )
    extra_entries = pl.DataFrame(
        {
            "race_id": [105] * 6 + [106] * 6,
            "entry_number": list(range(1, 7)) + list(range(1, 7)),
        }
    )
    extra_programs = pl.DataFrame(
        {
            "race_id": [105, 106, 102],
            "fetch_id": [1, 1, 2],
            "closed_at_utc": [
                _dt("2024-06-01T03:30:00"),
                _dt("2024-06-01T03:30:00"),
                _dt("2024-06-01T04:20:00"),
            ],
            "grade_number": [1, 1, 1],
            "distance_m": [1800, 1800, 1800],
            "day_number": [1, 1, 1],
            "is_night": [False, False, False],
        }
    )
    extra_fetches = pl.DataFrame(
        {
            "id": [10],
            "source_kind": ["open_api"],
            "fetched_at_utc": [_dt("2024-06-01T03:40:00")],
            "available_at_utc": [_dt("2024-06-01T03:40:00")],
        }
    )
    program_rows = []
    preview_rows = []
    source_program = tables["entry_programs"].filter(pl.col("race_id") == 101)
    for race_id in (105, 106):
        for row in source_program.iter_rows(named=True):
            copied = dict(row)
            copied["race_id"] = race_id
            copied["fetch_id"] = 1
            program_rows.append(copied)
            preview_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": row["entry_number"],
                    "fetch_id": 2,
                    "exhibition_course": row["entry_number"],
                    "exhibition_st": 0.15,
                    "exhibition_time_sec": 6.70 + row["entry_number"] * 0.01,
                    "weight_kg": 52.0,
                    "weight_adjustment_kg": 0.0,
                    "tilt_deg": -0.5,
                }
            )
    weather = tables["race_weather"].vstack(
        pl.DataFrame(
            {
                "race_id": [105, 106],
                "fetch_id": [2, 2],
                "phase": ["preview", "preview"],
                "weather_number": [1, 1],
                "wind_speed_mps": [3, 3],
                "wind_direction_number": [4, 4],
                "wave_height_cm": [2, 2],
                "air_temperature_c": [20.0, 20.0],
                "water_temperature_c": [18.0, 18.0],
            }
        )
    )
    conditions = tables["race_conditions"].with_columns(
        pl.col("withdrawn_entries").cast(pl.String)
    ).vstack(
        pl.DataFrame(
            {
                "race_id": [105, 106],
                "fetch_id": [1, 1],
                "is_cancelled": [True, False],
                "withdrawn_entries": [None, "[6]"],
                "race_status": ["cancelled", "held"],
            }
        )
    )
    # Race 102 deadline moves from 04:00 to 04:20 at 03:40 UTC, which is known
    # before the updated prediction time of 04:15.
    race_programs = tables["race_programs"].vstack(
        extra_programs.with_columns(
            pl.when(pl.col("race_id") == 102)
            .then(10)
            .otherwise(pl.col("fetch_id"))
            .alias("fetch_id")
        )
    )
    tables.update(
        {
            "races": tables["races"].vstack(extra_races),
            "race_entries": tables["race_entries"].vstack(extra_entries),
            "source_fetches": tables["source_fetches"].vstack(extra_fetches),
            "race_programs": race_programs,
            "entry_programs": tables["entry_programs"].vstack(pl.DataFrame(program_rows)),
            "entry_previews": tables["entry_previews"].vstack(pl.DataFrame(preview_rows)),
            "race_weather": weather,
            "race_conditions": conditions,
        }
    )
    return tables


def trainable_split_tables(
    train_races: int = 18,
    validation_races: int = 8,
    test_races: int = 4,
) -> dict[str, pl.DataFrame]:
    """Labeled six-boat races across the v001 train, validation, and test years."""
    specs: list[tuple[int, date, int, int]] = []
    race_id = 400
    for index in range(train_races):
        specs.append((race_id, date(2024, 6, 1), (index % 12) + 1, 30))
        race_id += 1
    for index in range(validation_races):
        specs.append((race_id, date(2025, 3, 1), (index % 12) + 1, 31))
        race_id += 1
    for index in range(test_races):
        specs.append((race_id, date(2026, 2, 1), (index % 12) + 1, 32))
        race_id += 1

    races = pl.DataFrame(
        {
            "id": [item[0] for item in specs],
            "race_date": [item[1] for item in specs],
            "stadium_number": [24] * len(specs),
            "race_number": [item[2] for item in specs],
        }
    )
    stadiums = pl.DataFrame({"stadium_number": [24], "name": ["大村"]})
    fetches = pl.DataFrame(
        {
            "id": [30, 31, 32, 40],
            "source_kind": ["open_api"] * 4,
            "fetched_at_utc": [
                _dt("2024-06-01T02:00:00"),
                _dt("2025-03-01T02:00:00"),
                _dt("2026-02-01T02:00:00"),
                _dt("2026-02-01T06:00:00"),
            ],
            "available_at_utc": [
                _dt("2024-06-01T02:00:00"),
                _dt("2025-03-01T02:00:00"),
                _dt("2026-02-01T02:00:00"),
                _dt("2026-02-01T06:00:00"),
            ],
        }
    )
    closed = {
        date(2024, 6, 1): _dt("2024-06-01T03:30:00"),
        date(2025, 3, 1): _dt("2025-03-01T03:30:00"),
        date(2026, 2, 1): _dt("2026-02-01T03:30:00"),
    }
    result_fetch = {
        date(2024, 6, 1): 30,
        date(2025, 3, 1): 31,
        date(2026, 2, 1): 40,
    }
    entry_rows = []
    program_rows = []
    preview_rows = []
    result_rows = []
    race_program_rows = []
    weather_rows = []
    condition_rows = []
    race_result_rows = []
    for race_id, race_date, _race_number, fetch_id in specs:
        race_program_rows.append(
            {
                "race_id": race_id,
                "fetch_id": fetch_id,
                "closed_at_utc": closed[race_date],
                "grade_number": 1,
                "distance_m": 1800,
                "day_number": 1,
                "is_night": False,
            }
        )
        weather_rows.append(
            {
                "race_id": race_id,
                "fetch_id": fetch_id,
                "phase": "preview",
                "weather_number": 1,
                "wind_speed_mps": 3,
                "wind_direction_number": 2,
                "wave_height_cm": 2,
                "air_temperature_c": 18.0,
                "water_temperature_c": 16.0,
            }
        )
        condition_rows.append(
            {
                "race_id": race_id,
                "fetch_id": fetch_id,
                "is_cancelled": False,
                "withdrawn_entries": None,
                "race_status": "held",
            }
        )
        finish_fetch = result_fetch[race_date]
        race_result_rows.append(
            {
                "race_id": race_id,
                "fetch_id": finish_fetch,
                "result_status": "confirmed",
                "remarks": None,
            }
        )
        winner = (race_id % 6) + 1
        order = [winner] + [boat for boat in range(1, 7) if boat != winner]
        place = {boat: idx + 1 for idx, boat in enumerate(order)}
        for entry in range(1, 7):
            entry_rows.append({"race_id": race_id, "entry_number": entry})
            program_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "racer_number": 4000 + entry,
                    "rank_number": entry,
                    "branch_number": 1,
                    "birthplace_number": 1,
                    "age": 30 + entry,
                    "weight_kg": 52.0,
                    "flying_count": 0,
                    "late_count": 0,
                    "average_st": 0.16,
                    "national_win_rate": 7.0 - entry * 0.1 + (0.8 if entry == winner else 0.0),
                    "local_win_rate": 6.5 - entry * 0.1,
                    "national_top_2_percent": 40.0,
                    "national_top_3_percent": 55.0,
                    "local_top_2_percent": 38.0,
                    "local_top_3_percent": 50.0,
                    "motor_number": 10 + entry,
                    "boat_number": 20 + entry,
                    "motor_top_2_percent": 35.0,
                    "motor_top_3_percent": 50.0,
                    "boat_top_2_percent": 34.0,
                    "boat_top_3_percent": 48.0,
                    "motor_id": None,
                    "boat_id": None,
                }
            )
            preview_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "exhibition_course": entry,
                    "exhibition_st": 0.15,
                    "exhibition_time_sec": 6.70 + entry * 0.01,
                    "weight_kg": 52.0,
                    "weight_adjustment_kg": 0.0,
                    "tilt_deg": -0.5,
                }
            )
            result_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": finish_fetch,
                    "place_code": place[entry],
                    "place_label": str(place[entry]),
                }
            )

    return {
        "stadiums": stadiums,
        "races": races,
        "race_entries": pl.DataFrame(entry_rows),
        "source_fetches": fetches,
        "race_programs": pl.DataFrame(race_program_rows),
        "entry_programs": pl.DataFrame(program_rows),
        "entry_previews": pl.DataFrame(preview_rows),
        "race_weather": pl.DataFrame(weather_rows),
        "race_conditions": pl.DataFrame(condition_rows),
        "race_results": pl.DataFrame(race_result_rows),
        "entry_results": pl.DataFrame(result_rows),
    }


def write_tables_to_sqlite(engine: Engine, tables: dict[str, pl.DataFrame]) -> None:
    """Create a SQLite subset of collector tables and insert fixture rows."""
    ddl = [
        "CREATE TABLE stadiums (stadium_number INTEGER PRIMARY KEY, name TEXT NOT NULL)",
        """CREATE TABLE races (
            id INTEGER PRIMARY KEY, race_date DATE NOT NULL,
            stadium_number INTEGER NOT NULL, race_number INTEGER NOT NULL,
            meeting_id INTEGER
        )""",
        """CREATE TABLE race_entries (
            race_id INTEGER NOT NULL, entry_number INTEGER NOT NULL,
            PRIMARY KEY (race_id, entry_number)
        )""",
        """CREATE TABLE source_fetches (
            id INTEGER PRIMARY KEY, source_kind TEXT NOT NULL,
            fetched_at_utc TEXT, available_at_utc TEXT
        )""",
        """CREATE TABLE race_programs (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            closed_at_utc TEXT, grade_number INTEGER, distance_m INTEGER,
            day_number INTEGER, is_night INTEGER,
            PRIMARY KEY (race_id, fetch_id)
        )""",
        """CREATE TABLE entry_programs (
            race_id INTEGER NOT NULL, entry_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            racer_number INTEGER, rank_number INTEGER, branch_number INTEGER,
            birthplace_number INTEGER, age INTEGER, weight_kg REAL, flying_count INTEGER,
            late_count INTEGER, average_st REAL, national_win_rate REAL, local_win_rate REAL,
            national_top_2_percent REAL, national_top_3_percent REAL, local_top_2_percent REAL,
            local_top_3_percent REAL, motor_number INTEGER, boat_number INTEGER,
            motor_top_2_percent REAL, motor_top_3_percent REAL, boat_top_2_percent REAL,
            boat_top_3_percent REAL, motor_id INTEGER, boat_id INTEGER,
            PRIMARY KEY (race_id, entry_number, fetch_id)
        )""",
        """CREATE TABLE entry_previews (
            race_id INTEGER NOT NULL, entry_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            exhibition_course INTEGER, exhibition_st REAL, exhibition_time_sec REAL,
            weight_kg REAL, weight_adjustment_kg REAL, tilt_deg REAL,
            PRIMARY KEY (race_id, entry_number, fetch_id)
        )""",
        """CREATE TABLE race_weather (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL, phase TEXT NOT NULL,
            weather_number INTEGER, wind_speed_mps INTEGER, wind_direction_number INTEGER,
            wave_height_cm INTEGER, air_temperature_c REAL, water_temperature_c REAL,
            PRIMARY KEY (race_id, phase, fetch_id)
        )""",
        """CREATE TABLE race_conditions (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL, is_cancelled INTEGER,
            withdrawn_entries TEXT, race_status TEXT,
            PRIMARY KEY (race_id, fetch_id)
        )""",
        """CREATE TABLE race_results (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            result_status TEXT, remarks TEXT, refund_entries TEXT,
            PRIMARY KEY (race_id, fetch_id)
        )""",
        """CREATE TABLE entry_results (
            race_id INTEGER NOT NULL, entry_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            place_code INTEGER, place_label TEXT, actual_course INTEGER, actual_st REAL,
            PRIMARY KEY (race_id, entry_number, fetch_id)
        )""",
        """CREATE TABLE original_exhibitions (
            race_id INTEGER NOT NULL, entry_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            lap_time_sec REAL, half_lap_time_sec REAL, turn_time_sec REAL, straight_time_sec REAL,
            PRIMARY KEY (race_id, entry_number, fetch_id)
        )""",
        """CREATE TABLE meetings (
            id INTEGER PRIMARY KEY, stadium_number INTEGER NOT NULL,
            start_date DATE NOT NULL, end_date DATE, title TEXT, fetch_id INTEGER
        )""",
        """CREATE TABLE tide_observations (
            stadium_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            station_code TEXT NOT NULL, tide_kind TEXT NOT NULL,
            target_at_utc TEXT NOT NULL, height_cm REAL, datum TEXT,
            PRIMARY KEY (stadium_number, station_code, tide_kind, target_at_utc, fetch_id)
        )""",
        """CREATE TABLE meeting_standings (
            meeting_id INTEGER NOT NULL, racer_number INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            ranking INTEGER, score_rate REAL, points INTEGER, penalty_points INTEGER,
            remarks TEXT, stage_index INTEGER NOT NULL DEFAULT 0, stage_label TEXT,
            PRIMARY KEY (meeting_id, racer_number, fetch_id, stage_index)
        )""",
        """CREATE TABLE racer_comments (
            fetch_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            stadium_number INTEGER NOT NULL, racer_number INTEGER NOT NULL,
            race_id INTEGER, published_at_utc TEXT, comment_type TEXT NOT NULL,
            body TEXT NOT NULL, meeting_id INTEGER, page_date DATE,
            PRIMARY KEY (fetch_id, item_index)
        )""",
        """CREATE TABLE racer_comment_analyses (
            fetch_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            model_version TEXT NOT NULL, prompt_hash TEXT NOT NULL,
            acceleration_score INTEGER, straight_score INTEGER, turn_score INTEGER,
            adjustment_planned INTEGER, analyzed_at_utc TEXT NOT NULL,
            PRIMARY KEY (fetch_id, item_index, model_version, prompt_hash)
        )""",
        """CREATE TABLE odds_snapshots (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            source_updated_at_utc TEXT, is_closing INTEGER,
            page_kind TEXT NOT NULL DEFAULT 'odds3t',
            scheduled_at_utc TEXT, deadline_at_utc TEXT,
            PRIMARY KEY (race_id, fetch_id)
        )""",
        """CREATE TABLE trifecta_odds (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            first_entry INTEGER NOT NULL, second_entry INTEGER NOT NULL,
            third_entry INTEGER NOT NULL, odds REAL, raw_odds TEXT,
            PRIMARY KEY (race_id, fetch_id, first_entry, second_entry, third_entry)
        )""",
        """CREATE TABLE payouts (
            race_id INTEGER NOT NULL, fetch_id INTEGER NOT NULL,
            bet_type TEXT NOT NULL, item_index INTEGER NOT NULL,
            combination TEXT, amount_yen INTEGER, label TEXT, popularity INTEGER,
            PRIMARY KEY (race_id, fetch_id, bet_type, item_index)
        )""",
    ]
    with engine.begin() as conn:
        for statement in ddl:
            conn.execute(text(statement))
        for name, frame in tables.items():
            if frame.height == 0:
                continue
            columns = frame.columns
            placeholders = ", ".join(f":{c}" for c in columns)
            sql = f"INSERT INTO {name} ({', '.join(columns)}) VALUES ({placeholders})"
            for row in frame.iter_rows(named=True):
                payload = {}
                for key, value in row.items():
                    if hasattr(value, "hour") and hasattr(value, "isoformat"):
                        payload[key] = value.isoformat(sep=" ")
                    elif hasattr(value, "isoformat"):
                        payload[key] = value.isoformat()
                    elif isinstance(value, bool):
                        payload[key] = int(value)
                    else:
                        payload[key] = value
                conn.execute(text(sql), payload)
