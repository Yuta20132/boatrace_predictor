"""Time-series cross-validation that never trains on a later fold."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl


@dataclass(frozen=True)
class TimeSeriesFold:
    fold: int
    train_end: date
    validation_start: date
    validation_end: date
    train_race_ids: list[int]
    validation_race_ids: list[int]


def _as_date(value: object) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def time_series_folds(
    races: pl.DataFrame,
    *,
    n_folds: int = 3,
    min_train_races: int = 4,
) -> list[TimeSeriesFold]:
    if races.height == 0:
        return []
    ordered = (
        races.select("race_id", "race_date")
        .unique()
        .sort(["race_date", "race_id"])
    )
    dates = sorted({_as_date(value) for value in ordered["race_date"].to_list()})
    if len(dates) < 2:
        return []
    fold_count = min(n_folds, max(len(dates) - 1, 1))
    folds: list[TimeSeriesFold] = []
    for index in range(fold_count):
        split_at = max(1, int(len(dates) * (index + 1) / (fold_count + 1)))
        train_dates = set(dates[:split_at])
        valid_dates = set(dates[split_at : split_at + max(1, len(dates) // (fold_count + 1))])
        if not valid_dates:
            valid_dates = {dates[-1]}
        train_ids = [
            int(row["race_id"])
            for row in ordered.iter_rows(named=True)
            if _as_date(row["race_date"]) in train_dates
        ]
        valid_ids = [
            int(row["race_id"])
            for row in ordered.iter_rows(named=True)
            if _as_date(row["race_date"]) in valid_dates
        ]
        if len(train_ids) < min_train_races or not valid_ids:
            continue
        if set(train_ids) & set(valid_ids):
            raise ValueError("time-series fold leaked race IDs")
        folds.append(
            TimeSeriesFold(
                fold=index,
                train_end=max(train_dates),
                validation_start=min(valid_dates),
                validation_end=max(valid_dates),
                train_race_ids=train_ids,
                validation_race_ids=valid_ids,
            )
        )
    return folds


def assert_fold_is_forward_only(fold: TimeSeriesFold) -> None:
    if fold.validation_start <= fold.train_end:
        raise ValueError("validation fold starts on or before the training end")
    if set(fold.train_race_ids) & set(fold.validation_race_ids):
        raise ValueError("train and validation race IDs overlap")
