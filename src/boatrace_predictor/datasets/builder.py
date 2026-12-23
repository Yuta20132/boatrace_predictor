"""Assemble one row per race entry from collector tables."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from boatrace_predictor.datasets.asof import select_latest_with_exploratory_fallback
from boatrace_predictor.datasets.conditions import is_cancelled_condition, parse_withdrawn_entries
from boatrace_predictor.datasets.deadlines import resolve_prediction_times
from boatrace_predictor.datasets.labels import attach_finish_labels, race_label_table
from boatrace_predictor.datasets.modes import (
    AS_OF_MODE_EXPLORATORY,
    EVALUATION_EXPLORATORY,
    EVALUATION_RECONSTRUCTED,
    normalize_as_of_mode,
)

PROGRAM_COLUMNS = [
    "grade_number",
    "distance_m",
    "day_number",
    "is_night",
]
ENTRY_PROGRAM_COLUMNS = [
    "racer_number",
    "rank_number",
    "branch_number",
    "birthplace_number",
    "age",
    "weight_kg",
    "flying_count",
    "late_count",
    "average_st",
    "national_win_rate",
    "local_win_rate",
    "national_top_2_percent",
    "national_top_3_percent",
    "local_top_2_percent",
    "local_top_3_percent",
    "motor_number",
    "boat_number",
    "motor_top_2_percent",
    "motor_top_3_percent",
    "boat_top_2_percent",
    "boat_top_3_percent",
    "motor_id",
    "boat_id",
]
PREVIEW_COLUMNS = [
    "exhibition_course",
    "exhibition_st",
    "exhibition_time_sec",
    "weight_adjustment_kg",
    "tilt_deg",
]
WEATHER_COLUMNS = [
    "weather_number",
    "wind_speed_mps",
    "wind_direction_number",
    "wave_height_cm",
    "air_temperature_c",
    "water_temperature_c",
]
ELIGIBILITY_SCHEMA = {
    "race_id": pl.Int64,
    "race_date": pl.Date,
    "stadium_number": pl.Int64,
    "race_number": pl.Int64,
    "prediction_at_utc": pl.Datetime,
    "closed_at_utc": pl.Datetime,
    "closed_at_utc_first": pl.Datetime,
    "deadline_changed": pl.Boolean,
    "entry_count": pl.Int64,
    "withdrawn_entries": pl.List(pl.Int64),
    "is_predictable": pl.Boolean,
    "is_trainable": pl.Boolean,
    "exclusion_reason": pl.String,
    "exclusion_reasons": pl.List(pl.String),
    "first_place": pl.Int64,
    "second_place": pl.Int64,
    "third_place": pl.Int64,
}


@dataclass(frozen=True)
class DatasetBuildResult:
    """Assembled entries, race eligibility, and exclusion counts."""

    entries: pl.DataFrame
    races: pl.DataFrame
    exclusion_counts: dict[str, int]
    evaluation_counts: dict[str, int]
    as_of_mode: str


def _cast_ids(df: pl.DataFrame) -> pl.DataFrame:
    casts = []
    for col in ("race_id", "entry_number", "stadium_number", "race_number", "id", "fetch_id"):
        if col in df.columns:
            casts.append(pl.col(col).cast(pl.Int64, strict=False))
    return df.with_columns(casts) if casts else df


def _race_spine(
    races: pl.DataFrame, stadiums: pl.DataFrame, race_entries: pl.DataFrame
) -> pl.DataFrame:
    races = (
        _cast_ids(races).rename({"id": "race_id"}) if "id" in races.columns else _cast_ids(races)
    )
    stadiums = _cast_ids(stadiums)
    race_entries = _cast_ids(race_entries)
    stadium_cols = stadiums.select(
        pl.col("stadium_number"),
        pl.col("name").alias("stadium_name")
        if "name" in stadiums.columns
        else pl.lit(None).alias("stadium_name"),
    )
    spine = race_entries.join(races, on="race_id", how="inner").join(
        stadium_cols, on="stadium_number", how="left"
    )
    return spine.sort(["race_date", "stadium_number", "race_number", "entry_number"])


def _join_optional(
    base: pl.DataFrame, extra: pl.DataFrame, on: list[str], columns: list[str]
) -> pl.DataFrame:
    if extra.height == 0:
        missing = [pl.lit(None).alias(c) for c in columns if c not in base.columns]
        return base.with_columns(missing) if missing else base
    keep = on + [c for c in columns if c in extra.columns]
    return base.join(extra.select(keep), on=on, how="left")


def _eligibility_rows(
    races: pl.DataFrame,
    entries: pl.DataFrame,
    prediction_times: pl.DataFrame,
    conditions: pl.DataFrame,
    labels: pl.DataFrame,
    include_labels: bool,
) -> pl.DataFrame:
    entry_counts = (
        entries.group_by("race_id").agg(pl.len().alias("entry_count"))
        if entries.height
        else pl.DataFrame(schema={"race_id": pl.Int64, "entry_count": pl.Int64})
    )
    race_base = races.rename({"id": "race_id"}) if "id" in races.columns else races
    race_base = _cast_ids(race_base).select(
        [
            c
            for c in ("race_id", "race_date", "stadium_number", "race_number")
            if c in race_base.columns
        ]
    )
    summary = (
        race_base.join(prediction_times, on="race_id", how="left")
        .join(entry_counts, on="race_id", how="left")
        .join(labels, on="race_id", how="left")
    )
    if conditions.height:
        cond = conditions.select(
            [
                c
                for c in ("race_id", "is_cancelled", "withdrawn_entries", "race_status")
                if c in conditions.columns
            ]
        )
        summary = summary.join(cond, on="race_id", how="left")
    else:
        summary = summary.with_columns(
            pl.lit(None).alias("is_cancelled"),
            pl.lit(None).alias("withdrawn_entries"),
            pl.lit(None).alias("race_status"),
        )

    rows: list[dict[str, object]] = []
    for row in summary.iter_rows(named=True):
        reasons: list[str] = []
        entry_count = int(row["entry_count"] or 0)
        if entry_count != 6:
            reasons.append("not_six_entries")
        if row.get("prediction_at_utc") is None or row.get("closed_at_utc") is None:
            reasons.append("missing_deadline")
        if is_cancelled_condition(row.get("is_cancelled"), row.get("race_status")):
            reasons.append("cancelled")
        withdrawn = parse_withdrawn_entries(row.get("withdrawn_entries"))
        if withdrawn:
            reasons.append("withdrawn")

        predictable = not reasons
        label_reason = row.get("label_exclusion_reason")
        if include_labels:
            if row.get("first_place") is None and label_reason is None:
                reasons.append("missing_result")
            elif label_reason:
                reasons.append(str(label_reason))
            elif not bool(row.get("top3_unique")):
                reasons.append("incomplete_top3")

        trainable = (
            predictable
            and include_labels
            and not any(
                r in reasons
                for r in ("missing_result", "cancelled_result", "tied_top3", "incomplete_top3")
            )
        )
        primary = reasons[0] if reasons else None
        rows.append(
            {
                "race_id": int(row["race_id"]),
                "race_date": row.get("race_date"),
                "stadium_number": row.get("stadium_number"),
                "race_number": row.get("race_number"),
                "prediction_at_utc": row.get("prediction_at_utc"),
                "closed_at_utc": row.get("closed_at_utc"),
                "closed_at_utc_first": row.get("closed_at_utc_first"),
                "deadline_changed": row.get("deadline_changed"),
                "entry_count": entry_count,
                "withdrawn_entries": withdrawn,
                "is_predictable": predictable,
                "is_trainable": bool(trainable),
                "exclusion_reason": primary,
                "exclusion_reasons": reasons,
                "first_place": row.get("first_place"),
                "second_place": row.get("second_place"),
                "third_place": row.get("third_place"),
            }
        )
    return (
        pl.DataFrame(rows, schema=ELIGIBILITY_SCHEMA)
        if rows
        else pl.DataFrame(schema=ELIGIBILITY_SCHEMA)
    )


def count_evaluation_kinds(races: pl.DataFrame) -> dict[str, int]:
    counts = {EVALUATION_RECONSTRUCTED: 0, EVALUATION_EXPLORATORY: 0}
    if races.height == 0 or "evaluation_kind" not in races.columns:
        return counts
    for kind in races["evaluation_kind"].to_list():
        if kind in counts:
            counts[str(kind)] += 1
    return counts


def _late_race_ids(selected: pl.DataFrame, prediction_times: pl.DataFrame) -> set[int]:
    if selected.height == 0 or "available_at_utc" not in selected.columns:
        return set()
    times = prediction_times.select("race_id", "prediction_at_utc")
    joined = selected.join(times, on="race_id", how="inner")
    late = joined.filter(
        pl.col("available_at_utc").is_not_null()
        & pl.col("prediction_at_utc").is_not_null()
        & (pl.col("available_at_utc") > pl.col("prediction_at_utc"))
    )
    if late.height == 0:
        return set()
    return {int(v) for v in late["race_id"].unique().to_list()}


def _attach_evaluation_labels(
    races: pl.DataFrame,
    prediction_times: pl.DataFrame,
    late_race_ids: set[int],
    as_of_mode: str,
) -> pl.DataFrame:
    if races.height == 0:
        return races.with_columns(
            pl.lit(as_of_mode).alias("as_of_mode"),
            pl.lit(None).cast(pl.String).alias("evaluation_kind"),
            pl.lit(None).cast(pl.Boolean).alias("inputs_known_before_deadline"),
            pl.lit(None).cast(pl.Boolean).alias("deadline_known_before_prediction"),
            pl.lit(False).alias("used_late_available_at"),
        )

    labeled = races.join(
        prediction_times.select("race_id", "deadline_known_before_prediction"),
        on="race_id",
        how="left",
    )
    late_ids = sorted(late_race_ids)
    labeled = labeled.with_columns(
        pl.lit(as_of_mode).alias("as_of_mode"),
        pl.col("race_id").is_in(late_ids).alias("used_late_available_at")
        if late_ids
        else pl.lit(False).alias("used_late_available_at"),
    )
    labeled = labeled.with_columns(
        (
            pl.col("prediction_at_utc").is_not_null()
            & pl.col("deadline_known_before_prediction").fill_null(False)
            & ~pl.col("used_late_available_at")
        ).alias("inputs_known_before_deadline")
    )
    return labeled.with_columns(
        pl.when(pl.col("prediction_at_utc").is_null())
        .then(None)
        .when(pl.col("inputs_known_before_deadline"))
        .then(pl.lit(EVALUATION_RECONSTRUCTED))
        .otherwise(pl.lit(EVALUATION_EXPLORATORY))
        .alias("evaluation_kind")
    )


def count_exclusions(races: pl.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {"eligible_predictable": 0, "eligible_trainable": 0}
    if races.height == 0:
        return counts
    counts["eligible_predictable"] = int(races.filter(pl.col("is_predictable")).height)
    counts["eligible_trainable"] = int(races.filter(pl.col("is_trainable")).height)
    if "exclusion_reasons" not in races.columns:
        return counts
    for reasons in races["exclusion_reasons"].to_list():
        if not reasons:
            continue
        for reason in reasons:
            counts[str(reason)] = counts.get(str(reason), 0) + 1
    return counts


def build_race_dataset(
    tables: dict[str, pl.DataFrame],
    *,
    stadium_numbers: list[int],
    prediction_minutes_before_deadline: int = 5,
    include_labels: bool = True,
    as_of_mode: str = "strict",
    result_history: bool = False,
) -> DatasetBuildResult:
    """Join collector tables into one row per race entry at the prediction time.

    The default ``strict`` mode keeps ``available_at_utc <= prediction_at_utc``.
    ``exploratory`` keeps that rule when reconstruction is possible, and only
    then fills missing keys from later bulk rows labeled as exploratory.
    """
    mode = normalize_as_of_mode(as_of_mode)
    allow_after_prediction = mode == AS_OF_MODE_EXPLORATORY
    races = _cast_ids(tables["races"])
    if stadium_numbers:
        races = races.filter(pl.col("stadium_number").is_in(stadium_numbers))
    stadiums = tables.get(
        "stadiums", pl.DataFrame(schema={"stadium_number": pl.Int64, "name": pl.String})
    )
    race_entries = _cast_ids(
        tables.get(
            "race_entries", pl.DataFrame(schema={"race_id": pl.Int64, "entry_number": pl.Int64})
        )
    )
    fetches = tables.get(
        "source_fetches", pl.DataFrame(schema={"id": pl.Int64, "available_at_utc": pl.Datetime})
    )
    programs = _cast_ids(tables.get("race_programs", pl.DataFrame()))
    entry_programs = _cast_ids(tables.get("entry_programs", pl.DataFrame()))
    previews = _cast_ids(tables.get("entry_previews", pl.DataFrame()))
    weather = _cast_ids(tables.get("race_weather", pl.DataFrame()))
    conditions = _cast_ids(tables.get("race_conditions", pl.DataFrame()))
    race_results = _cast_ids(tables.get("race_results", pl.DataFrame()))
    entry_results = _cast_ids(tables.get("entry_results", pl.DataFrame()))

    if races.height:
        race_ids = races["id"].to_list() if "id" in races.columns else races["race_id"].to_list()
        race_entries = race_entries.filter(pl.col("race_id").is_in(race_ids))

    prediction_times = resolve_prediction_times(
        races,
        programs,
        fetches,
        prediction_minutes_before_deadline,
        as_of_mode=mode,
    )

    asof_programs = (
        select_latest_with_exploratory_fallback(
            programs,
            fetches,
            ["race_id"],
            prediction_times,
            allow_after_prediction=allow_after_prediction,
        )
        if programs.height
        else programs
    )
    asof_entry_programs = (
        select_latest_with_exploratory_fallback(
            entry_programs,
            fetches,
            ["race_id", "entry_number"],
            prediction_times,
            allow_after_prediction=allow_after_prediction,
        )
        if entry_programs.height
        else entry_programs
    )
    asof_previews = (
        select_latest_with_exploratory_fallback(
            previews,
            fetches,
            ["race_id", "entry_number"],
            prediction_times,
            allow_after_prediction=allow_after_prediction,
        )
        if previews.height
        else previews
    )
    if weather.height and "phase" in weather.columns:
        weather = weather.filter(pl.col("phase") == "preview")
    asof_weather = (
        select_latest_with_exploratory_fallback(
            weather,
            fetches,
            ["race_id"],
            prediction_times,
            allow_after_prediction=allow_after_prediction,
        )
        if weather.height
        else weather
    )
    asof_conditions = (
        select_latest_with_exploratory_fallback(
            conditions,
            fetches,
            ["race_id"],
            prediction_times,
            allow_after_prediction=allow_after_prediction,
        )
        if conditions.height
        else conditions
    )
    late_race_ids = set()
    for selected in (
        asof_programs,
        asof_entry_programs,
        asof_previews,
        asof_weather,
        asof_conditions,
    ):
        late_race_ids.update(_late_race_ids(selected, prediction_times))

    entries = _race_spine(races, stadiums, race_entries)
    entries = entries.join(
        prediction_times.select(
            "race_id",
            "prediction_at_utc",
            "closed_at_utc",
            "closed_at_utc_first",
            "deadline_changed",
        ),
        on="race_id",
        how="left",
    )
    entries = _join_optional(entries, asof_programs, ["race_id"], PROGRAM_COLUMNS)
    entries = _join_optional(
        entries, asof_entry_programs, ["race_id", "entry_number"], ENTRY_PROGRAM_COLUMNS
    )
    entries = _join_optional(entries, asof_previews, ["race_id", "entry_number"], PREVIEW_COLUMNS)
    if "weight_kg" in asof_previews.columns:
        preview_weight = asof_previews.select(
            "race_id",
            "entry_number",
            pl.col("weight_kg").alias("preview_weight_kg"),
        )
        entries = entries.join(preview_weight, on=["race_id", "entry_number"], how="left")
    else:
        entries = entries.with_columns(pl.lit(None).alias("preview_weight_kg"))
    entries = _join_optional(entries, asof_weather, ["race_id"], WEATHER_COLUMNS)

    labels = (
        race_label_table(race_results, entry_results)
        if include_labels
        else pl.DataFrame(
            schema={
                "race_id": pl.Int64,
                "first_place": pl.Int64,
                "second_place": pl.Int64,
                "third_place": pl.Int64,
                "top3_unique": pl.Boolean,
                "result_status": pl.String,
                "label_exclusion_reason": pl.String,
            }
        )
    )
    if include_labels:
        entries = attach_finish_labels(entries, race_results, entry_results)

    race_summary = _eligibility_rows(
        races,
        entries,
        prediction_times,
        asof_conditions,
        labels,
        include_labels,
    )
    race_summary = _attach_evaluation_labels(
        race_summary,
        prediction_times,
        late_race_ids,
        mode,
    )
    if result_history and allow_after_prediction and race_summary.height:
        # The previous-day proxy cannot certify historical publication times.
        race_summary = race_summary.with_columns(
            pl.when(pl.col("prediction_at_utc").is_not_null())
            .then(pl.lit(EVALUATION_EXPLORATORY)).alias("evaluation_kind"),
            pl.lit(False).alias("inputs_known_before_deadline"),
        )
    if race_summary.height:
        entries = entries.join(
            race_summary.select(
                "race_id",
                "is_predictable",
                "is_trainable",
                "exclusion_reason",
                "as_of_mode",
                "evaluation_kind",
                "inputs_known_before_deadline",
                "deadline_known_before_prediction",
                "used_late_available_at",
            ),
            on="race_id",
            how="left",
        )

    return DatasetBuildResult(
        entries=entries,
        races=race_summary,
        exclusion_counts=count_exclusions(race_summary),
        evaluation_counts=count_evaluation_kinds(race_summary),
        as_of_mode=mode,
    )
