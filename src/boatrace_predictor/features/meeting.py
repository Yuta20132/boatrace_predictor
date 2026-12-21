"""Meeting standings available by the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_as_of
from boatrace_predictor.features.schema import MEETING_COLUMNS


def add_meeting_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in MEETING_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None:
        return work
    standings = tables.get("meeting_standings", pl.DataFrame())
    fetches = tables.get("source_fetches", pl.DataFrame())
    if (
        standings.height == 0
        or "prediction_at_utc" not in work.columns
        or "race_id" not in standings.columns
    ):
        return work
    times = work.select("race_id", "prediction_at_utc").unique()
    keys = ["race_id", "racer_number"] if "racer_number" in standings.columns else ["race_id"]
    selected = select_latest_as_of(standings, fetches, keys, times)
    keep = [
        c
        for c in ("race_id", "racer_number", "meeting_points", "meeting_rank")
        if c in selected.columns
    ]
    join_on = [c for c in ("race_id", "racer_number") if c in keep and c in work.columns]
    if not join_on:
        return work
    return work.drop([c for c in MEETING_COLUMNS if c in work.columns]).join(
        selected.select(keep),
        on=join_on,
        how="left",
    )
