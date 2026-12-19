"""Assign whole races to train, validation, and test periods."""

from __future__ import annotations

from datetime import date, datetime

import polars as pl


def _as_date(value: object) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _in_range(race_date: date | None, start: date, end: date) -> bool:
    return race_date is not None and start <= race_date <= end


def assign_splits(
    races: pl.DataFrame,
    *,
    train_start: date,
    train_end: date,
    validation_start: date,
    validation_end: date,
    test_start: date,
    test_end: date,
) -> pl.DataFrame:
    """Label each race with a single split. Dates are inclusive."""
    if races.height == 0:
        return races.with_columns(pl.lit(None).cast(pl.String).alias("split"))

    splits: list[str | None] = []
    for value in races["race_date"].to_list():
        race_date = _as_date(value)
        if _in_range(race_date, train_start, train_end):
            splits.append("train")
        elif _in_range(race_date, validation_start, validation_end):
            splits.append("validation")
        elif _in_range(race_date, test_start, test_end):
            splits.append("test")
        else:
            splits.append(None)
    return races.with_columns(pl.Series("split", splits, dtype=pl.String))


def attach_split_to_entries(entries: pl.DataFrame, races: pl.DataFrame) -> pl.DataFrame:
    """Copy the race split onto every boat row."""
    if "split" not in races.columns:
        raise ValueError("races must include a split column")
    return entries.join(races.select("race_id", "split"), on="race_id", how="left")
