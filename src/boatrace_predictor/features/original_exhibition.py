"""Original exhibition ranks within a race. Missing values stay NULL."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_as_of
from boatrace_predictor.features.schema import ORIGINAL_EXHIBITION_COLUMNS

SOURCE_TO_RANK = {
    "lap_time_sec": "orig_lap_rank",
    "half_lap_time_sec": "orig_half_lap_rank",
    "turn_time_sec": "orig_turn_rank",
    "straight_time_sec": "orig_straight_rank",
}


def add_original_exhibition_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [
        pl.lit(None).alias(c) for c in ORIGINAL_EXHIBITION_COLUMNS if c not in entries.columns
    ]
    work = entries.with_columns(missing) if missing else entries
    if tables is None:
        return work
    original = tables.get("original_exhibitions", pl.DataFrame())
    fetches = tables.get("source_fetches", pl.DataFrame())
    if original.height == 0 or "prediction_at_utc" not in work.columns:
        return work
    times = work.select("race_id", "prediction_at_utc").unique()
    selected = select_latest_as_of(
        original,
        fetches,
        ["race_id", "entry_number"],
        times,
    )
    joined = work.join(
        selected.select(
            ["race_id", "entry_number"]
            + [c for c in SOURCE_TO_RANK if c in selected.columns]
        ),
        on=["race_id", "entry_number"],
        how="left",
    )
    for source, rank_name in SOURCE_TO_RANK.items():
        if source not in joined.columns:
            continue
        joined = joined.with_columns(
            pl.col(source).rank(method="min").over("race_id").cast(pl.Int64).alias(rank_name)
        )
    return joined
