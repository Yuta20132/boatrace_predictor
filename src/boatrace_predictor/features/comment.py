"""Pre-race comment analysis scores available by the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_as_of
from boatrace_predictor.features.schema import COMMENT_COLUMNS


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
