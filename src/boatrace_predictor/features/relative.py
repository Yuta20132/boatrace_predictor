"""Within-race ranks and differences."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import (
    RELATIVE_SOURCE_HIGHER_BETTER,
    RELATIVE_SOURCE_LOWER_BETTER,
)


def _add_relative(entries: pl.DataFrame, column: str, higher_better: bool) -> pl.DataFrame:
    if column not in entries.columns:
        entries = entries.with_columns(pl.lit(None).cast(pl.Float64).alias(column))
    descending = higher_better
    rank_expr = (
        pl.col(column)
        .rank(method="min", descending=descending)
        .over("race_id")
        .cast(pl.Int64)
        .alias(f"{column}_rank")
    )
    mean_expr = (pl.col(column) - pl.col(column).mean().over("race_id")).alias(
        f"{column}_diff_mean"
    )
    if higher_better:
        best_expr = (pl.col(column).max().over("race_id") - pl.col(column)).alias(
            f"{column}_diff_best"
        )
    else:
        best_expr = (pl.col(column) - pl.col(column).min().over("race_id")).alias(
            f"{column}_diff_best"
        )
    return entries.with_columns(rank_expr, mean_expr, best_expr)


def add_relative_features(entries: pl.DataFrame) -> pl.DataFrame:
    for column in RELATIVE_SOURCE_HIGHER_BETTER:
        entries = _add_relative(entries, column, higher_better=True)
    for column in RELATIVE_SOURCE_LOWER_BETTER:
        entries = _add_relative(entries, column, higher_better=False)
    return entries
