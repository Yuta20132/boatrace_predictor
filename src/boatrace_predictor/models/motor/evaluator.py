"""Driver-adjusted motor scores from published rates.

Generation-aware history is intentionally unused when ``motor_id`` is missing.
Past runs are not chained by motor number alone.
"""

from __future__ import annotations

import polars as pl

MOTOR_OUTPUT_COLUMNS = [
    "motor_published_top2",
    "motor_driver_adjust",
    "motor_generation_id",
    "motor_generation_score",
]


def evaluate_motors(entries: pl.DataFrame) -> pl.DataFrame:
    work = entries
    if "motor_top_2_percent" not in work.columns:
        work = work.with_columns(pl.lit(None).cast(pl.Float64).alias("motor_top_2_percent"))
    if "national_win_rate" not in work.columns:
        work = work.with_columns(pl.lit(None).cast(pl.Float64).alias("national_win_rate"))
    if "motor_id" not in work.columns:
        work = work.with_columns(pl.lit(None).cast(pl.Int64).alias("motor_id"))
    scored = work.with_columns(
        pl.col("motor_top_2_percent").alias("motor_published_top2"),
        (pl.col("motor_top_2_percent") - pl.col("national_win_rate")).alias("motor_driver_adjust"),
        pl.col("motor_id").alias("motor_generation_id"),
    )
    return scored.with_columns(
        pl.when(pl.col("motor_generation_id").is_null())
        .then(None)
        .otherwise(pl.col("motor_published_top2"))
        .alias("motor_generation_score")
    )
