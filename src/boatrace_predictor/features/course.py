"""Match the target exhibition course to earlier actual courses at this stadium."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.asof_history import CANCELLED, bulk_finishes, past_entry_results
from boatrace_predictor.features.schema import COURSE_COLUMNS

KEYS = ["stadium_number", "racer_number", "exhibition_course"]


def previous_day_course(entries: pl.DataFrame, finishes: pl.DataFrame) -> pl.DataFrame:
    """Use only earlier calendar days, even for multiple starts on one day."""
    if set(entries["as_of_mode"].unique()) != {"exploratory"}:
        raise ValueError("previous-day course results require exploratory mode")
    daily = (
        finishes.filter(
            pl.col("actual_course").is_between(1, 6)
            & pl.col("finish_place").is_between(1, 6)
            & ~pl.col("result_status").fill_null("").is_in(CANCELLED)
        )
        .select(
            "stadium_number",
            "racer_number",
            "race_date",
            "finish_place",
            exhibition_course="actual_course",
        )
        .group_by(*KEYS, "race_date")
        .agg(
            starts=pl.len(),
            wins=(pl.col("finish_place") == 1).sum(),
            top2=(pl.col("finish_place") <= 2).sum(),
        )
        .sort("race_date")
        .with_columns(pl.col("starts", "wins", "top2").cum_sum().over(KEYS))
        .select(
            *KEYS,
            "race_date",
            course_win_rate=pl.col("wins") / pl.col("starts"),
            course_top2_rate=pl.col("top2") / pl.col("starts"),
        )
    )
    return (
        entries.sort("race_date")
        .join_asof(
            daily, by=KEYS, on="race_date", allow_exact_matches=False, check_sortedness=False
        )
        .sort("race_id", "entry_number")
    )


def add_course_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    work = entries.drop(COURSE_COLUMNS, strict=False)
    empty = work.with_columns(pl.lit(None, dtype=pl.Float64).alias(c) for c in COURSE_COLUMNS)
    if tables is None or "exhibition_course" not in work.columns:
        return empty
    if work["exhibition_course"].null_count() == work.height:
        return empty
    if "actual_course" not in tables.get("entry_results", pl.DataFrame()).columns:
        return empty
    if "as_of_mode" in work.columns and set(work["as_of_mode"].unique()) == {"exploratory"}:
        return previous_day_course(work, bulk_finishes(tables))
    history = past_entry_results(work, tables)
    if not history.height:
        return empty
    stats = (
        history.filter(pl.col("actual_course").is_between(1, 6))
        .group_by("target_race_id", "racer_number", "actual_course")
        .agg(
            course_win_rate=(pl.col("finish_place") == 1).mean(),
            course_top2_rate=(pl.col("finish_place") <= 2).mean(),
        )
        .rename({"target_race_id": "race_id", "actual_course": "exhibition_course"})
    )
    return work.join(stats, on=["race_id", "racer_number", "exhibition_course"], how="left")
