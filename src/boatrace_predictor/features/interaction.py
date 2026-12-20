"""Adjacent-boat exhibition ST and ability differences."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import INTERACTION_COLUMNS


def add_interaction_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in INTERACTION_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if "exhibition_st" not in work.columns:
        work = work.with_columns(pl.lit(None).cast(pl.Float64).alias("exhibition_st"))
    if "national_win_rate" not in work.columns:
        work = work.with_columns(pl.lit(None).cast(pl.Float64).alias("national_win_rate"))
    ordered = work.sort(["race_id", "entry_number"])
    inner = ordered.with_columns(
        (pl.col("exhibition_st") - pl.col("exhibition_st").shift(1).over("race_id")).alias(
            "inner_exhibition_st_diff"
        ),
        (pl.col("national_win_rate").shift(-1).over("race_id") - pl.col("national_win_rate")).alias(
            "outer_win_rate_diff"
        ),
    )
    return inner
