"""Motor statistics published on the race program."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import MOTOR_COLUMNS


def add_motor_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in MOTOR_COLUMNS if c not in entries.columns]
    return entries.with_columns(missing) if missing else entries
