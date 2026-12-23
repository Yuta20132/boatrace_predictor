"""Positive differences indicate a faster or stronger opponent."""

from __future__ import annotations

import polars as pl


def _neighbor(value: pl.Expr, shift: int) -> pl.Expr:
    return value.shift(shift).over("race_id", order_by="_course")


def add_interaction_features(entries: pl.DataFrame) -> pl.DataFrame:
    sources = ["exhibition_course", "exhibition_st", "average_st", "national_win_rate"]
    work = entries.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(c) for c in sources if c not in entries.columns
    )
    course = pl.col("exhibition_course").cast(pl.Int64)
    # Missing or ambiguous courses cannot identify a neighbor. Never bridge a gap.
    known = course.is_between(1, 6) & (pl.len().over("race_id", "exhibition_course") == 1)
    work = work.with_columns(pl.when(known).then(course).alias("_course"))
    lane = pl.col("_course")
    ability = pl.col("national_win_rate")
    diffs = []
    for side, offset in (("inner", 1), ("outer", -1)):
        adjacent = lane - _neighbor(lane, offset) == offset
        for name in ("exhibition_st", "average_st"):
            st = pl.col(name)
            diffs.append(
                pl.when(adjacent).then(st - _neighbor(st, offset)).alias(f"{side}_{name}_diff")
            )
        diffs.append(
            pl.when(adjacent)
            .then(_neighbor(ability, offset) - ability)
            .alias(f"{side}_win_rate_diff")
        )

    best = ability.max().over("race_id")
    runner_up = ability.top_k(2).min().over("race_id")
    rival = pl.when(ability == best).then(runner_up).otherwise(best)
    return work.with_columns(
        *diffs,
        pl.when(ability.count().over("race_id") > 1)
        .then(rival - ability)
        .alias("best_rival_win_rate_diff"),
    ).drop("_course")
