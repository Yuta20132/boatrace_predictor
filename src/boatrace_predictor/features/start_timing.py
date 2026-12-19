"""Past start-timing summaries. Current-race actual ST is never used."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.asof_history import past_entry_results
from boatrace_predictor.features.schema import START_TIMING_COLUMNS


def add_start_timing_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in START_TIMING_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None:
        return work
    history = past_entry_results(work, tables)
    if history.height == 0:
        return work
    grouped: dict[tuple[int, int], list[tuple[float | None, float | None]]] = {}
    for row in history.iter_rows(named=True):
        key = (int(row["target_race_id"]), int(row["racer_number"]))
        grouped.setdefault(key, []).append((row.get("actual_st"), row.get("exhibition_st")))
    means, stds, diffs = [], [], []
    for row in work.iter_rows(named=True):
        samples = grouped.get((int(row["race_id"]), int(row["racer_number"] or 0)), [])
        actuals = [float(st) for st, _ex in samples if st is not None]
        deltas = [
            float(st) - float(ex)
            for st, ex in samples
            if st is not None and ex is not None
        ]
        if actuals:
            mean = sum(actuals) / len(actuals)
            var = sum((value - mean) ** 2 for value in actuals) / len(actuals)
            means.append(mean)
            stds.append(var**0.5)
        else:
            means.append(None)
            stds.append(None)
        diffs.append(sum(deltas) / len(deltas) if deltas else None)
    return work.with_columns(
        pl.Series("past_st_mean", means, dtype=pl.Float64),
        pl.Series("past_st_std", stds, dtype=pl.Float64),
        pl.Series("past_exhibition_st_diff", diffs, dtype=pl.Float64),
    )
