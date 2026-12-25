"""Stable feature names, dtypes, and leaky columns."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.derived import DERIVED_LABELS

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

MOTOR_HISTORY_COLUMNS = ["motor_top2_rate_20", "motor_adjusted_top2_20"]
MOTOR_COLUMNS = ["motor_top_2_percent", "motor_top_3_percent"]
BOAT_COLUMNS = ["boat_top_2_percent", "boat_top_3_percent"]
EXHIBITION_COLUMNS = ["exhibition_course", "exhibition_st", "exhibition_time_sec"]
WIND_COMPONENT_COLUMNS = ["tailwind_mps", "crosswind_mps"]
WEATHER_COLUMNS = [
    "wind_speed_mps",
    "wind_direction_number",
    "wave_height_cm",
    "water_temperature_c",
]
RACER_HISTORY_COLUMNS = [
    "racer_win_rate_5",
    "racer_win_rate_20",
    "racer_win_rate_50",
    "racer_top2_rate_20",
]
COURSE_COLUMNS = ["course_win_rate", "course_top2_rate"]
ORIGINAL_EXHIBITION_COLUMNS = [
    "orig_lap_rank",
    "orig_half_lap_rank",
    "orig_turn_rank",
    "orig_straight_rank",
]
START_TIMING_COLUMNS = ["past_st_mean", "past_st_std", "past_exhibition_st_diff"]
TIDE_COLUMNS = ["tide_cm", "tide_delta_cm"]
MEETING_COLUMNS = ["meeting_points", "meeting_rank"]
INTERACTION_COLUMNS = [
    "inner_exhibition_st_diff",
    "outer_exhibition_st_diff",
    "inner_average_st_diff",
    "outer_average_st_diff",
    "inner_win_rate_diff",
    "outer_win_rate_diff",
    "best_rival_win_rate_diff",
]
COMMENT_ANALYSIS_COLUMNS = [
    "acceleration_score",
    "straight_score",
    "turn_score",
    "adjustment_planned",
]
COMMENT_COLUMNS = ["comment_score"]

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
    "orig_lap_rank",
    "orig_half_lap_rank",
    "orig_turn_rank",
    "orig_straight_rank",
    "meeting_rank",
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
    if flags.get("racer_history", False):
        columns.extend(RACER_HISTORY_COLUMNS)
    if flags.get("motor_history", False):
        columns.extend(MOTOR_HISTORY_COLUMNS)
    if flags.get("course", False):
        columns.extend(COURSE_COLUMNS)
    if flags.get("original_exhibition", False):
        columns.extend(ORIGINAL_EXHIBITION_COLUMNS)
    if flags.get("start_timing", False):
        columns.extend(START_TIMING_COLUMNS)
    if flags.get("tide", False):
        columns.extend(TIDE_COLUMNS)
    if flags.get("meeting", False):
        columns.extend(MEETING_COLUMNS)
    if flags.get("interaction", False):
        columns.extend(INTERACTION_COLUMNS)
    if flags.get("comment", False):
        columns.extend(COMMENT_COLUMNS)
    if flags.get("comment_analysis", False):
        columns.extend(COMMENT_ANALYSIS_COLUMNS)
    if flags.get("wind_components", False):
        columns.extend(WIND_COMPONENT_COLUMNS)
    if flags.get("derived", False):
        columns.extend(DERIVED_LABELS)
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
