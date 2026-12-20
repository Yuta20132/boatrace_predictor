"""Collect fetch IDs used for one race at the prediction time."""

from __future__ import annotations

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_with_exploratory_fallback
from boatrace_predictor.datasets.deadlines import resolve_prediction_times
from boatrace_predictor.datasets.modes import AS_OF_MODE_EXPLORATORY, normalize_as_of_mode


def collect_race_fetch_ids(
    tables: dict[str, pl.DataFrame],
    race_id: int,
    *,
    prediction_minutes_before_deadline: int = 5,
    as_of_mode: str = "strict",
) -> list[int]:
    mode = normalize_as_of_mode(as_of_mode)
    allow_after_prediction = mode == AS_OF_MODE_EXPLORATORY
    races = tables.get("races", pl.DataFrame())
    if races.height == 0:
        return []
    id_col = "id" if "id" in races.columns else "race_id"
    race_rows = races.filter(pl.col(id_col) == race_id)
    if race_rows.height == 0:
        return []

    fetches = tables.get(
        "source_fetches", pl.DataFrame(schema={"id": pl.Int64, "available_at_utc": pl.Datetime})
    )
    programs = tables.get("race_programs", pl.DataFrame())
    times = resolve_prediction_times(
        race_rows.rename({id_col: "id"}) if id_col != "id" else race_rows,
        programs,
        fetches,
        prediction_minutes_before_deadline,
        as_of_mode=mode,
    )
    weather = tables.get("race_weather", pl.DataFrame())
    if weather.height and "phase" in weather.columns:
        weather = weather.filter(pl.col("phase") == "preview")

    selected_frames = []
    for frame, keys in (
        (programs, ["race_id"]),
        (tables.get("entry_programs", pl.DataFrame()), ["race_id", "entry_number"]),
        (tables.get("entry_previews", pl.DataFrame()), ["race_id", "entry_number"]),
        (weather, ["race_id"]),
        (tables.get("race_conditions", pl.DataFrame()), ["race_id"]),
    ):
        if frame.height == 0 or "fetch_id" not in frame.columns:
            continue
        selected = select_latest_with_exploratory_fallback(
            frame,
            fetches,
            keys,
            times,
            allow_after_prediction=allow_after_prediction,
        )
        if selected.height and "race_id" in selected.columns:
            selected_frames.append(selected.filter(pl.col("race_id") == race_id))

    fetch_ids: set[int] = set()
    for selected in selected_frames:
        if selected.height and "fetch_id" in selected.columns:
            fetch_ids.update(int(v) for v in selected["fetch_id"].to_list() if v is not None)
    return sorted(fetch_ids)
