"""Stable feature names, dtypes, and leaky columns."""

from __future__ import annotations

import polars as pl

ID_COLUMNS = ["race_id", "entry_number"]

BASIC_COLUMNS = ["entry_number"]

RACER_COLUMNS = [
    "rank_number",
    "age",
    "weight_kg",
    "flying_count",
    "late_count",
    "average_st",
    "national_win_rate",
    "local_win_rate",
    "national_top_2_percent",
    "national_top_3_percent",
    "local_top_2_percent",
    "local_top_3_percent",
]

MOTOR_COLUMNS = ["motor_top_2_percent", "motor_top_3_percent"]
BOAT_COLUMNS = ["boat_top_2_percent", "boat_top_3_percent"]
EXHIBITION_COLUMNS = ["exhibition_course", "exhibition_st", "exhibition_time_sec"]
WEATHER_COLUMNS = [
    "wind_speed_mps",
    "wind_direction_number",
    "wave_height_cm",
    "water_temperature_c",
]

RELATIVE_SOURCE_HIGHER_BETTER = [
    "national_win_rate",
    "local_win_rate",
    "motor_top_2_percent",
    "boat_top_2_percent",
]
RELATIVE_SOURCE_LOWER_BETTER = ["exhibition_time_sec", "average_st"]

LEAKY_COLUMNS = {
    "actual_course",
    "actual_st",
    "finish_place",
    "first_place",
    "second_place",
    "third_place",
    "place_code",
    "result_status",
}

INTEGER_FEATURES = {
    "entry_number",
    "rank_number",
    "age",
    "flying_count",
    "late_count",
    "exhibition_course",
    "wind_speed_mps",
    "wind_direction_number",
    "wave_height_cm",
}


def relative_column_names() -> list[str]:
    names: list[str] = []
    for source in RELATIVE_SOURCE_HIGHER_BETTER + RELATIVE_SOURCE_LOWER_BETTER:
        names.extend(
            [
                f"{source}_rank",
                f"{source}_diff_mean",
                f"{source}_diff_best",
            ]
        )
    return names


def selected_feature_columns(flags: dict[str, bool]) -> list[str]:
    columns: list[str] = []
    if flags.get("basic", False):
        columns.extend(BASIC_COLUMNS)
    if flags.get("racer", False):
        columns.extend(RACER_COLUMNS)
    if flags.get("motor", False):
        columns.extend(MOTOR_COLUMNS)
    if flags.get("boat", False):
        columns.extend(BOAT_COLUMNS)
    if flags.get("exhibition", False):
        columns.extend(EXHIBITION_COLUMNS)
    if flags.get("weather", False):
        columns.extend(WEATHER_COLUMNS)
    if flags.get("relative", False):
        columns.extend(relative_column_names())
    # Preserve order while dropping duplicates.
    seen: set[str] = set()
    ordered: list[str] = []
    for name in columns:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def feature_dtype(name: str) -> pl.DataType:
    if name in INTEGER_FEATURES or name.endswith("_rank"):
        return pl.Int64
    return pl.Float64
