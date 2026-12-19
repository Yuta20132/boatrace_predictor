"""Normal exhibition features. Missing pre-exhibition values stay NULL."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import EXHIBITION_COLUMNS


def add_exhibition_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in EXHIBITION_COLUMNS if c not in entries.columns]
    return entries.with_columns(missing) if missing else entries
