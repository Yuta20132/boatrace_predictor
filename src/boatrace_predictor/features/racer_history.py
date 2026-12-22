"""Recent form, ordered by race date and race number."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.asof_history import CANCELLED, bulk_finishes, past_entry_results
from boatrace_predictor.features.schema import RACER_HISTORY_COLUMNS

WINDOWS = tuple(zip(RACER_HISTORY_COLUMNS, [(5, 1), (20, 1), (50, 1), (20, 2)], strict=True))
KEYS = ["stadium_number", "racer_number"]


def previous_day_history(entries: pl.DataFrame, finishes: pl.DataFrame) -> pl.DataFrame:
    """Exploratory bulk data only. Exclude the entire target day."""
    if set(entries["as_of_mode"].unique()) != {"exploratory"}:
        raise ValueError("previous-day bulk results require exploratory mode")
    past = finishes.filter(
        pl.col("finish_place").is_between(1, 6)
        & ~pl.col("result_status").fill_null("").is_in(CANCELLED)
    ).select(*KEYS, "race_date", "race_number", "finish_place")
    ordered = past.sort(*KEYS, "race_date", "race_number")
    rates = ordered.with_columns(
        (pl.col("finish_place") <= top)
        .cast(pl.Float64)
        .rolling_mean(window_size=window, min_samples=1)
        .over(KEYS)
        .alias(name)
        for name, (window, top) in WINDOWS
    )
    daily = rates.unique(subset=[*KEYS, "race_date"], keep="last").sort("race_date")
    return (
        entries.sort("race_date")
        .join_asof(
            daily.select(*KEYS, "race_date", *RACER_HISTORY_COLUMNS),
            by=KEYS,
            on="race_date",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .sort("race_id", "entry_number")
    )


def add_racer_history_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    work = entries.drop(RACER_HISTORY_COLUMNS, strict=False)
    empty = work.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(c) for c in RACER_HISTORY_COLUMNS
    )
    if tables is None or "racer_number" not in work.columns:
        return empty
    if "as_of_mode" in work.columns and set(work["as_of_mode"].unique()) == {"exploratory"}:
        return previous_day_history(work, bulk_finishes(tables))
    history = past_entry_results(work, tables)
    if not history.height:
        return empty
    stats = history.group_by("target_race_id", "racer_number").agg(
        (pl.col("finish_place").tail(window) <= top).mean().alias(name)
        for name, (window, top) in WINDOWS
    )
    return work.join(
        stats.rename({"target_race_id": "race_id"}), on=["race_id", "racer_number"], how="left"
    )
