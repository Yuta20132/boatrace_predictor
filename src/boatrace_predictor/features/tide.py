"""Tide level and change known by the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import ensure_datetime_column
from boatrace_predictor.features.schema import TIDE_COLUMNS


def add_tide_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in TIDE_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None:
        return work
    tides = tables.get("tide_observations", pl.DataFrame())
    fetches = tables.get("source_fetches", pl.DataFrame())
    if tides.height == 0 or "prediction_at_utc" not in work.columns:
        return work
    fetch_cols = fetches.select(pl.col("id").alias("fetch_id"), "available_at_utc")
    fetch_cols = ensure_datetime_column(fetch_cols, "available_at_utc")
    observed = tides.join(fetch_cols, on="fetch_id", how="left")
    observed = ensure_datetime_column(observed, "available_at_utc")
    if "observed_at_utc" not in observed.columns and "target_at_utc" in observed.columns:
        observed = observed.rename({"target_at_utc": "observed_at_utc"})
    if "tide_cm" not in observed.columns and "height_cm" in observed.columns:
        observed = observed.rename({"height_cm": "tide_cm"})
    if "observed_at_utc" in observed.columns:
        observed = ensure_datetime_column(observed, "observed_at_utc")
    tide_cm, tide_delta = [], []
    race_times = {
        int(row["race_id"]): row["prediction_at_utc"]
        for row in work.select("race_id", "prediction_at_utc", "stadium_number").unique().iter_rows(
            named=True
        )
    }
    stadiums = {
        int(row["race_id"]): row.get("stadium_number")
        for row in work.select("race_id", "stadium_number").unique().iter_rows(named=True)
    }
    latest: dict[int, tuple[float | None, float | None]] = {}
    for race_id, prediction_at in race_times.items():
        stadium = stadiums.get(race_id)
        eligible = observed.filter(
            pl.col("available_at_utc").is_not_null()
            & (pl.col("available_at_utc") <= prediction_at)
        )
        if stadium is not None and "stadium_number" in eligible.columns:
            eligible = eligible.filter(pl.col("stadium_number") == stadium)
        if eligible.height == 0:
            latest[race_id] = (None, None)
            continue
        sort_cols = [
            c for c in ("observed_at_utc", "available_at_utc", "fetch_id") if c in eligible.columns
        ]
        ordered = eligible.sort(sort_cols)
        last = ordered.row(-1, named=True)
        prev = ordered.row(-2, named=True) if ordered.height > 1 else None
        last_cm = None if last.get("tide_cm") is None else float(last["tide_cm"])
        delta = None
        if prev is not None and last_cm is not None and prev.get("tide_cm") is not None:
            delta = last_cm - float(prev["tide_cm"])
        latest[race_id] = (last_cm, delta)
    for row in work.iter_rows(named=True):
        cm, delta = latest.get(int(row["race_id"]), (None, None))
        tide_cm.append(cm)
        tide_delta.append(delta)
    return work.with_columns(
        pl.Series("tide_cm", tide_cm, dtype=pl.Float64),
        pl.Series("tide_delta_cm", tide_delta, dtype=pl.Float64),
    )
