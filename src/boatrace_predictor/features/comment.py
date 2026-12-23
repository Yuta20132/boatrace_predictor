"""Pre-race comment analysis scores available by the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import ensure_datetime_column, select_latest_as_of
from boatrace_predictor.features.schema import COMMENT_ANALYSIS_COLUMNS, COMMENT_COLUMNS


def add_comment_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in COMMENT_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None:
        return work
    analyses = tables.get("racer_comment_analyses", pl.DataFrame())
    fetches = tables.get("source_fetches", pl.DataFrame())
    if analyses.height == 0 or "prediction_at_utc" not in work.columns:
        return work
    times = work.select("race_id", "prediction_at_utc").unique()
    selected = select_latest_as_of(
        analyses,
        fetches,
        ["race_id", "entry_number"],
        times,
    )
    if "comment_score" not in selected.columns:
        return work
    return work.drop("comment_score").join(
        selected.select("race_id", "entry_number", "comment_score"),
        on=["race_id", "entry_number"],
        how="left",
    )


def add_comment_analysis(
    entries: pl.DataFrame, tables: dict[str, pl.DataFrame] | None
) -> pl.DataFrame:
    """Use one eligible analysis per racer, without combining revisions."""
    keys = ["race_id", "entry_number", "racer_number"]
    work = entries.drop(COMMENT_ANALYSIS_COLUMNS, strict=False)
    analyses = (tables or {}).get("racer_comment_analyses", pl.DataFrame())
    fetches = (tables or {}).get("source_fetches", pl.DataFrame())
    if (
        analyses.is_empty()
        or fetches.is_empty()
        or not set(COMMENT_ANALYSIS_COLUMNS) <= set(analyses.columns)
    ):
        return work.with_columns(
            pl.lit(None, dtype=pl.Float64).alias(c) for c in COMMENT_ANALYSIS_COLUMNS
        )

    times = work.select(*keys, "prediction_at_utc")
    candidates = analyses.join(times, on=keys).join(
        fetches.select(pl.col("id").alias("fetch_id"), "available_at_utc", "fetched_at_utc"),
        on="fetch_id",
    )
    for name in (
        "published_at_utc",
        "analyzed_at_utc",
        "available_at_utc",
        "fetched_at_utc",
        "prediction_at_utc",
    ):
        candidates = ensure_datetime_column(candidates, name)
    cutoff = pl.col("prediction_at_utc")
    published = pl.col("published_at_utc")
    eligible = candidates.filter(
        (published.is_null() | (published <= cutoff)),
        pl.col("available_at_utc") <= cutoff,
        pl.col("fetched_at_utc") <= cutoff,
        pl.col("analyzed_at_utc") <= cutoff,
    )
    selected = eligible.sort(
        pl.coalesce("published_at_utc", "fetched_at_utc"),
        "fetched_at_utc",
        "fetch_id",
        "item_index",
        "analyzed_at_utc",
        "model_version",
        "prompt_hash",
    ).unique(subset=keys, keep="last")
    return work.join(
        selected.select(*keys, *COMMENT_ANALYSIS_COLUMNS), on=keys, how="left", validate="m:1"
    )
