"""Dataset integrity checks."""

from __future__ import annotations

import polars as pl


class DatasetValidationError(ValueError):
    """Raised when assembled data violates uniqueness or split rules."""


def validate_dataset(entries: pl.DataFrame, races: pl.DataFrame) -> None:
    """Reject duplicate race-entry keys and split leakage across race IDs."""
    if entries.height:
        required = {"race_id", "entry_number"}
        missing = required - set(entries.columns)
        if missing:
            raise DatasetValidationError(f"entries missing columns: {sorted(missing)}")
        dup_entries = entries.group_by(["race_id", "entry_number"]).len().filter(pl.col("len") > 1)
        if dup_entries.height:
            raise DatasetValidationError("duplicate race_id/entry_number rows")

    if races.height:
        dup_races = races.group_by("race_id").len().filter(pl.col("len") > 1)
        if dup_races.height:
            raise DatasetValidationError("duplicate race_id rows")

        if "split" in races.columns:
            assigned = races.filter(pl.col("split").is_not_null())
            overlap = (
                assigned.group_by("race_id")
                .agg(pl.col("split").n_unique().alias("n_splits"))
                .filter(pl.col("n_splits") > 1)
            )
            if overlap.height:
                raise DatasetValidationError("race_id appears in more than one split")

            if entries.height and "split" in entries.columns:
                mixed = (
                    entries.group_by("race_id")
                    .agg(pl.col("split").n_unique().alias("n_splits"))
                    .filter(pl.col("n_splits") > 1)
                )
                if mixed.height:
                    raise DatasetValidationError("boats from the same race are in different splits")

        if entries.height:
            counts = entries.group_by("race_id").agg(
                pl.col("entry_number").n_unique().alias("n_entries"),
                pl.len().alias("n_rows"),
            )
            if counts.filter(pl.col("n_entries") != pl.col("n_rows")).height:
                raise DatasetValidationError("duplicate boats inside a race")
