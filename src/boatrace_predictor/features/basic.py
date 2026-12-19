"""Basic boat identifiers used as model inputs."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.schema import BASIC_COLUMNS


def add_basic_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [c for c in BASIC_COLUMNS if c not in entries.columns]
    if missing:
        raise ValueError(f"basic features missing columns: {missing}")
    return entries
