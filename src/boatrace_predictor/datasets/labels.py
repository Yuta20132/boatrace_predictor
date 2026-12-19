"""Finish-order labels from confirmed race results."""

from __future__ import annotations

import polars as pl

FINISH_PLACE_CODES = {1, 2, 3, 4, 5, 6}


def _latest_results(results: pl.DataFrame) -> pl.DataFrame:
    if results.height == 0:
        return results
    sort_cols = [c for c in ("fetch_id",) if c in results.columns]
    if not sort_cols:
        return results.unique(subset=["race_id"], keep="last")
    return results.sort(sort_cols).unique(subset=["race_id"], keep="last", maintain_order=True)


def _latest_entry_results(
    entry_results: pl.DataFrame, latest_race_results: pl.DataFrame
) -> pl.DataFrame:
    if entry_results.height == 0 or latest_race_results.height == 0:
        return entry_results.head(0)
    keys = latest_race_results.select("race_id", "fetch_id")
    return entry_results.join(keys, on=["race_id", "fetch_id"], how="inner")


def race_label_table(
    race_results: pl.DataFrame,
    entry_results: pl.DataFrame,
) -> pl.DataFrame:
    """Return one label row per race from the latest confirmed result version."""
    schema = {
        "race_id": pl.Int64,
        "first_place": pl.Int64,
        "second_place": pl.Int64,
        "third_place": pl.Int64,
        "top3_unique": pl.Boolean,
        "result_status": pl.String,
        "label_exclusion_reason": pl.String,
    }
    if race_results.height == 0:
        return pl.DataFrame(schema=schema)

    latest = _latest_results(race_results)
    latest_entries = _latest_entry_results(entry_results, latest)

    rows: list[dict[str, object]] = []
    entries_by_race: dict[int, list[dict[str, object]]] = {}
    if latest_entries.height:
        for row in latest_entries.iter_rows(named=True):
            entries_by_race.setdefault(int(row["race_id"]), []).append(row)

    for result in latest.iter_rows(named=True):
        race_id = int(result["race_id"])
        status = result.get("result_status")
        status_text = None if status is None else str(status)
        finishers = entries_by_race.get(race_id, [])
        places: dict[int, list[int]] = {1: [], 2: [], 3: []}
        for entry in finishers:
            place = entry.get("place_code")
            if place is None:
                continue
            place_code = int(place)
            if place_code in places:
                places[place_code].append(int(entry["entry_number"]))

        unique = all(len(places[p]) == 1 for p in (1, 2, 3))
        reason = None
        if status_text in {"cancelled", "canceled", "中止", "不成立"}:
            reason = "cancelled_result"
            unique = False
        elif not unique:
            if any(len(places[p]) > 1 for p in (1, 2, 3)):
                reason = "tied_top3"
            else:
                reason = "incomplete_top3"

        rows.append(
            {
                "race_id": race_id,
                "first_place": places[1][0] if len(places[1]) == 1 else None,
                "second_place": places[2][0] if len(places[2]) == 1 else None,
                "third_place": places[3][0] if len(places[3]) == 1 else None,
                "top3_unique": unique,
                "result_status": status_text,
                "label_exclusion_reason": reason,
            }
        )

    return pl.DataFrame(rows, schema=schema)


def attach_finish_labels(
    entries: pl.DataFrame,
    race_results: pl.DataFrame,
    entry_results: pl.DataFrame,
) -> pl.DataFrame:
    """Join race-level labels and per-boat finish place onto entry rows."""
    labels = race_label_table(race_results, entry_results)
    labeled = entries.join(labels, on="race_id", how="left")

    if entry_results.height == 0:
        return labeled.with_columns(pl.lit(None).cast(pl.Int64).alias("finish_place"))

    latest = _latest_results(race_results)
    latest_entries = _latest_entry_results(entry_results, latest)
    place_rows = latest_entries.select(
        pl.col("race_id").cast(pl.Int64),
        pl.col("entry_number").cast(pl.Int64),
        pl.col("place_code").cast(pl.Int64).alias("finish_place"),
    )
    return labeled.join(place_rows, on=["race_id", "entry_number"], how="left")
