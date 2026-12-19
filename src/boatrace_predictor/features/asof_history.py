"""Join past results that were available by each race prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import ensure_datetime_column


def _with_available_at(frame: pl.DataFrame, fetches: pl.DataFrame) -> pl.DataFrame:
    if frame.height == 0:
        return frame
    fetch_cols = fetches.select(
        pl.col("id").alias("fetch_id"),
        pl.col("available_at_utc"),
    )
    fetch_cols = ensure_datetime_column(fetch_cols, "available_at_utc")
    joined = frame.join(fetch_cols, on="fetch_id", how="left")
    return ensure_datetime_column(joined, "available_at_utc")


def past_entry_results(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
) -> pl.DataFrame:
    """Return past entry results available at each current race prediction time.

    The current race result is never included. A past row is kept only when
    ``available_at_utc <= prediction_at_utc`` for the race being predicted.
    """
    schema = {
        "target_race_id": pl.Int64,
        "racer_number": pl.Int64,
        "past_race_id": pl.Int64,
        "finish_place": pl.Int64,
        "actual_course": pl.Int64,
        "actual_st": pl.Float64,
        "exhibition_st": pl.Float64,
        "available_at_utc": pl.Datetime,
    }
    results = tables.get("entry_results", pl.DataFrame())
    programs = tables.get("entry_programs", pl.DataFrame())
    previews = tables.get("entry_previews", pl.DataFrame())
    fetches = tables.get("source_fetches", pl.DataFrame())
    if results.height == 0 or programs.height == 0 or entries.height == 0:
        return pl.DataFrame(schema=schema)

    labeled = results
    if "place_code" in labeled.columns and "finish_place" not in labeled.columns:
        labeled = labeled.rename({"place_code": "finish_place"})
    labeled = _with_available_at(labeled, fetches)
    program_cols = [
        c
        for c in ("race_id", "entry_number", "racer_number", "fetch_id")
        if c in programs.columns
    ]
    history = labeled.join(
        programs.select(program_cols).unique(subset=["race_id", "entry_number"], keep="last"),
        on=["race_id", "entry_number"],
        how="left",
    )
    if previews.height and "exhibition_st" in previews.columns:
        preview_st = previews.select("race_id", "entry_number", "exhibition_st")
        history = history.join(preview_st, on=["race_id", "entry_number"], how="left")
    else:
        history = history.with_columns(pl.lit(None).cast(pl.Float64).alias("exhibition_st"))
    if "actual_course" not in history.columns:
        history = history.with_columns(pl.lit(None).cast(pl.Int64).alias("actual_course"))
    if "actual_st" not in history.columns:
        history = history.with_columns(pl.lit(None).cast(pl.Float64).alias("actual_st"))

    current = entries.select(
        pl.col("race_id").alias("target_race_id"),
        "racer_number",
        "prediction_at_utc",
    ).unique()
    current = ensure_datetime_column(current, "prediction_at_utc")
    joined = current.join(history, on="racer_number", how="left")
    kept = joined.filter(
        pl.col("race_id").is_not_null()
        & (pl.col("race_id") != pl.col("target_race_id"))
        & pl.col("available_at_utc").is_not_null()
        & pl.col("prediction_at_utc").is_not_null()
        & (pl.col("available_at_utc") <= pl.col("prediction_at_utc"))
    )
    if kept.height == 0:
        return pl.DataFrame(schema=schema)
    return kept.select(
        "target_race_id",
        "racer_number",
        pl.col("race_id").alias("past_race_id"),
        pl.col("finish_place").cast(pl.Int64, strict=False),
        pl.col("actual_course").cast(pl.Int64, strict=False),
        pl.col("actual_st").cast(pl.Float64, strict=False),
        pl.col("exhibition_st").cast(pl.Float64, strict=False),
        "available_at_utc",
    )
