"""Racer program features."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import RACER_COLUMNS


def add_racer_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in RACER_COLUMNS if c not in entries.columns]
    return entries.with_columns(missing) if missing else entries
