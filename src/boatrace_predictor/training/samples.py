"""Build conditional training rows from labeled entry features."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.models.finish_order.second_place import CONDITION_COLUMN
from boatrace_predictor.models.finish_order.third_place import FIRST_COLUMN, SECOND_COLUMN


def labeled_trainable_entries(entries: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    needed = [
        "race_id",
        "entry_number",
        "finish_place",
        "first_place",
        "second_place",
        "is_trainable",
    ]
    missing = [c for c in needed if c not in entries.columns]
    if missing:
        raise ValueError(f"entries missing label columns: {missing}")
    labels = entries.filter(pl.col("is_trainable")).select(needed)
    return features.join(labels, on=["race_id", "entry_number"], how="inner")


def first_place_training_frame(labeled: pl.DataFrame) -> tuple[pl.DataFrame, list[int]]:
    labels = [1 if int(place) == 1 else 0 for place in labeled["finish_place"].to_list()]
    return labeled, labels


def second_place_training_frame(
    labeled: pl.DataFrame,
) -> tuple[pl.DataFrame, list[int]]:
    rows = labeled.filter(pl.col("entry_number") != pl.col("first_place")).with_columns(
        pl.col("first_place").alias(CONDITION_COLUMN)
    )
    labels = [1 if int(place) == 2 else 0 for place in rows["finish_place"].to_list()]
    return rows, labels


def third_place_training_frame(
    labeled: pl.DataFrame,
) -> tuple[pl.DataFrame, list[int]]:
    rows = labeled.filter(
        (pl.col("entry_number") != pl.col("first_place"))
        & (pl.col("entry_number") != pl.col("second_place"))
    ).with_columns(
        pl.col("first_place").alias(FIRST_COLUMN),
        pl.col("second_place").alias(SECOND_COLUMN),
    )
    labels = [1 if int(place) == 3 else 0 for place in rows["finish_place"].to_list()]
    return rows, labels
