"""Build training and inference features from entry tables. No DB access."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from boatrace_predictor.features.basic import add_basic_features
from boatrace_predictor.features.boat import add_boat_features
from boatrace_predictor.features.comment import add_comment_analysis, add_comment_features
from boatrace_predictor.features.course import add_course_features
from boatrace_predictor.features.derived import add_derived_features
from boatrace_predictor.features.exhibition import add_exhibition_features
from boatrace_predictor.features.interaction import add_interaction_features
from boatrace_predictor.features.meeting import add_meeting_features
from boatrace_predictor.features.motor import add_motor_features
from boatrace_predictor.features.motor_history import add_motor_history_features
from boatrace_predictor.features.original_exhibition import add_original_exhibition_features
from boatrace_predictor.features.racer import add_racer_features
from boatrace_predictor.features.racer_history import add_racer_history_features
from boatrace_predictor.features.registry import resolve_feature_flags
from boatrace_predictor.features.relative import add_relative_features
from boatrace_predictor.features.schema import (
    ID_COLUMNS,
    LEAKY_COLUMNS,
    feature_dtype,
    selected_feature_columns,
)
from boatrace_predictor.features.start_timing import add_start_timing_features
from boatrace_predictor.features.tide import add_tide_features
from boatrace_predictor.features.weather import add_weather_features, add_wind_components


@dataclass(frozen=True)
class FeatureBuildResult:
    frame: pl.DataFrame
    feature_columns: list[str]
    dtypes: dict[str, str]


def _drop_leaky(entries: pl.DataFrame) -> pl.DataFrame:
    drop = [c for c in entries.columns if c in LEAKY_COLUMNS]
    return entries.drop(drop) if drop else entries


def build_features(
    entries: pl.DataFrame,
    feature_flags: dict[str, bool],
    tables: dict[str, pl.DataFrame] | None = None,
) -> FeatureBuildResult:
    """Return ID columns plus selected features in a fixed order."""
    feature_flags = resolve_feature_flags(feature_flags)
    if entries.height == 0:
        columns = selected_feature_columns(feature_flags)
        schema = {"race_id": pl.Int64}
        for name in columns:
            schema[name] = feature_dtype(name)
        empty = pl.DataFrame(schema=schema)
        return FeatureBuildResult(
            frame=empty,
            feature_columns=columns,
            dtypes={name: str(feature_dtype(name)) for name in columns},
        )

    work = _drop_leaky(entries)
    if feature_flags.get("basic", False):
        work = add_basic_features(work)
    if feature_flags.get("racer", False):
        work = add_racer_features(work)
    if feature_flags.get("motor", False):
        work = add_motor_features(work)
    if feature_flags.get("boat", False):
        work = add_boat_features(work)
    if feature_flags.get("exhibition", False):
        work = add_exhibition_features(work)
    if feature_flags.get("weather", False):
        work = add_weather_features(work)
    if feature_flags.get("wind_components", False):
        work = add_wind_components(work)
    if feature_flags.get("relative", False):
        work = add_relative_features(work)
    if feature_flags.get("racer_history", False):
        work = add_racer_history_features(work, tables)
    if feature_flags.get("motor_history", False):
        work = add_motor_history_features(work, tables)
    if feature_flags.get("course", False):
        work = add_course_features(work, tables)
    if feature_flags.get("original_exhibition", False):
        work = add_original_exhibition_features(work, tables)
    if feature_flags.get("start_timing", False):
        work = add_start_timing_features(work, tables)
    if feature_flags.get("tide", False):
        work = add_tide_features(work, tables)
    if feature_flags.get("meeting", False):
        work = add_meeting_features(work, tables)
    if feature_flags.get("interaction", False):
        work = add_interaction_features(work)
    if feature_flags.get("comment", False):
        work = add_comment_features(work, tables)
    if feature_flags.get("comment_analysis", False):
        work = add_comment_analysis(work, tables)

    if feature_flags.get("derived", False):
        work = add_derived_features(work)

    columns = selected_feature_columns(feature_flags)
    missing_ids = [c for c in ID_COLUMNS if c not in work.columns]
    if missing_ids:
        raise ValueError(f"entries missing ID columns: {missing_ids}")

    casts = [pl.col("race_id").cast(pl.Int64, strict=False)]
    for name in columns:
        if name not in work.columns:
            work = work.with_columns(pl.lit(None).alias(name))
        casts.append(pl.col(name).cast(feature_dtype(name), strict=False))
    frame = work.with_columns(casts).select(["race_id"] + columns).sort(["race_id", "entry_number"])
    return FeatureBuildResult(
        frame=frame,
        feature_columns=columns,
        dtypes={name: str(frame.schema[name]) for name in columns},
    )


def features_equal(left: FeatureBuildResult, right: FeatureBuildResult) -> bool:
    if left.feature_columns != right.feature_columns:
        return False
    if left.dtypes != right.dtypes:
        return False
    return left.frame.equals(right.frame)
