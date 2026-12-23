"""Preview-phase weather features."""

from __future__ import annotations

from math import pi

import polars as pl

from boatrace_predictor.features.schema import WEATHER_COLUMNS


def add_weather_features(entries: pl.DataFrame) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in WEATHER_COLUMNS if c not in entries.columns]
    return entries.with_columns(missing) if missing else entries


def add_wind_components(entries: pl.DataFrame) -> pl.DataFrame:
    """Open API v1 start-line codes. Positive axes are 5 (tailwind) and 1 (crosswind)."""
    work = add_weather_features(entries)
    speed = pl.col("wind_speed_mps").cast(pl.Float64)
    direction = pl.col("wind_direction_number").cast(pl.Float64)
    angle = (direction - 1) * (pi / 8)
    valid = direction.is_in([float(i) for i in range(1, 17)]) & speed.is_finite() & (speed >= 0)
    calm = (direction == 17) & (speed == 0)

    def component(axis: pl.Expr) -> pl.Expr:
        return pl.when(calm).then(0.0).when(valid).then((speed * axis).round(10))

    return work.with_columns(
        tailwind_mps=component(angle.sin()),
        crosswind_mps=component(angle.cos()),
    )
