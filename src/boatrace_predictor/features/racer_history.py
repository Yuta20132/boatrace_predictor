"""Recent racer form from results available by the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.asof_history import past_entry_results
from boatrace_predictor.features.schema import RACER_HISTORY_COLUMNS


def _rate(places: list[int], window: int, top: int) -> float | None:
    selected = places[-window:]
    if not selected:
        return None
    hits = sum(1 for place in selected if place <= top)
    return hits / len(selected)


def add_racer_history_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in RACER_HISTORY_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None or "racer_number" not in work.columns:
        return work
    history = past_entry_results(work, tables)
    if history.height == 0:
        return work
    grouped: dict[tuple[int, int], list[int]] = {}
    ordered = history.sort(["available_at_utc", "past_race_id"])
    for row in ordered.iter_rows(named=True):
        if row["finish_place"] is None:
            continue
        key = (int(row["target_race_id"]), int(row["racer_number"]))
        grouped.setdefault(key, []).append(int(row["finish_place"]))
    win5, win20, win50, top2 = [], [], [], []
    for row in work.iter_rows(named=True):
        places = grouped.get((int(row["race_id"]), int(row["racer_number"] or 0)), [])
        win5.append(_rate(places, 5, 1))
        win20.append(_rate(places, 20, 1))
        win50.append(_rate(places, 50, 1))
        top2.append(_rate(places, 20, 2))
    return work.with_columns(
        pl.Series("racer_win_rate_5", win5, dtype=pl.Float64),
        pl.Series("racer_win_rate_20", win20, dtype=pl.Float64),
        pl.Series("racer_win_rate_50", win50, dtype=pl.Float64),
        pl.Series("racer_top2_rate_20", top2, dtype=pl.Float64),
    )
