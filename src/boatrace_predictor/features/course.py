"""Course-specific racer rates from past actual courses available before prediction."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.features.asof_history import past_entry_results
from boatrace_predictor.features.schema import COURSE_COLUMNS


def add_course_features(
    entries: pl.DataFrame,
    tables: dict[str, pl.DataFrame] | None,
) -> pl.DataFrame:
    missing = [pl.lit(None).alias(c) for c in COURSE_COLUMNS if c not in entries.columns]
    work = entries.with_columns(missing) if missing else entries
    if tables is None or "exhibition_course" not in work.columns:
        return work
    history = past_entry_results(work, tables)
    if history.height == 0:
        return work
    stats: dict[tuple[int, int, int], list[int]] = {}
    for row in history.iter_rows(named=True):
        if row["actual_course"] is None or row["finish_place"] is None:
            continue
        key = (int(row["target_race_id"]), int(row["racer_number"]), int(row["actual_course"]))
        stats.setdefault(key, []).append(int(row["finish_place"]))
    wins, top2 = [], []
    for row in work.iter_rows(named=True):
        course = row.get("exhibition_course")
        if course is None:
            wins.append(None)
            top2.append(None)
            continue
        places = stats.get((int(row["race_id"]), int(row["racer_number"] or 0), int(course)), [])
        if not places:
            wins.append(None)
            top2.append(None)
            continue
        wins.append(sum(1 for place in places if place == 1) / len(places))
        top2.append(sum(1 for place in places if place <= 2) / len(places))
    return work.with_columns(
        pl.Series("course_win_rate", wins, dtype=pl.Float64),
        pl.Series("course_top2_rate", top2, dtype=pl.Float64),
    )
