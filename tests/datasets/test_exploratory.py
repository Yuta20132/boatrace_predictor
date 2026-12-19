"""Exploratory bulk-history assembly stays separate from the strict as-of path."""

from datetime import datetime

import polars as pl

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import (
    AS_OF_MODE_EXPLORATORY,
    AS_OF_MODE_STRICT,
    EVALUATION_EXPLORATORY,
    EVALUATION_RECONSTRUCTED,
)
from boatrace_predictor.features.builder import build_features
from tests.fixtures.sample_tables import (
    bulk_historical_tables,
    bulk_missing_result_tables,
    sample_tables,
)

V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
}


def test_strict_mode_drops_rows_available_after_prediction() -> None:
    tables = bulk_historical_tables()
    result = build_race_dataset(tables, stadium_numbers=[24], as_of_mode=AS_OF_MODE_STRICT)
    bulk = result.entries.filter(pl.col("race_id") == 301).sort("entry_number")
    reconstructed = result.entries.filter(pl.col("race_id") == 101).sort("entry_number")

    assert result.as_of_mode == AS_OF_MODE_STRICT
    assert bulk["prediction_at_utc"].null_count() == bulk.height
    assert bulk["national_win_rate"].null_count() == bulk.height
    assert bulk["exhibition_time_sec"].null_count() == bulk.height
    assert bulk["wind_speed_mps"].null_count() == bulk.height
    reasons = {
        int(row["race_id"]): row["exclusion_reason"] for row in result.races.iter_rows(named=True)
    }
    assert reasons[301] == "missing_deadline"
    assert reconstructed["exhibition_time_sec"].to_list()[0] == 6.71
    assert reconstructed["wind_speed_mps"].to_list() == [3] * 6
    assert result.evaluation_counts[EVALUATION_EXPLORATORY] == 0
    assert result.evaluation_counts[EVALUATION_RECONSTRUCTED] >= 1


def test_exploratory_mode_keeps_late_preview_rows_and_marks_them() -> None:
    result = build_race_dataset(
        bulk_historical_tables(),
        stadium_numbers=[24],
        as_of_mode=AS_OF_MODE_EXPLORATORY,
    )
    bulk_race = result.races.filter(pl.col("race_id") == 301)
    bulk_entries = result.entries.filter(pl.col("race_id") == 301).sort("entry_number")
    reconstructed = result.races.filter(pl.col("race_id") == 101)

    assert result.as_of_mode == AS_OF_MODE_EXPLORATORY
    assert bulk_race["prediction_at_utc"][0] == datetime(2024, 6, 1, 3, 25, 0)
    assert bulk_race["evaluation_kind"][0] == EVALUATION_EXPLORATORY
    assert bulk_race["inputs_known_before_deadline"][0] is False
    assert bulk_race["deadline_known_before_prediction"][0] is False
    assert bulk_race["used_late_available_at"][0] is True
    assert bulk_entries["evaluation_kind"].to_list() == [EVALUATION_EXPLORATORY] * 6
    assert bulk_entries["inputs_known_before_deadline"].to_list() == [False] * 6
    assert bulk_entries["national_win_rate"].null_count() == 0
    assert bulk_entries["exhibition_time_sec"].to_list()[0] == 6.81
    assert reconstructed["evaluation_kind"][0] == EVALUATION_RECONSTRUCTED
    assert reconstructed["inputs_known_before_deadline"][0] is True
    assert result.evaluation_counts[EVALUATION_EXPLORATORY] == 1
    assert result.evaluation_counts[EVALUATION_RECONSTRUCTED] >= 1


def test_exploratory_mode_does_not_use_result_weather() -> None:
    result = build_race_dataset(
        bulk_historical_tables(),
        stadium_numbers=[24],
        as_of_mode=AS_OF_MODE_EXPLORATORY,
    )
    bulk = result.entries.filter(pl.col("race_id") == 301)
    assert bulk["wind_speed_mps"].to_list() == [4] * 6
    assert bulk["wave_height_cm"].to_list() == [3] * 6
    features = build_features(result.entries, V001_FLAGS)
    feature_bulk = features.frame.filter(pl.col("race_id") == 301)
    assert feature_bulk["wind_speed_mps"].to_list() == [4] * 6
    assert feature_bulk["exhibition_time_sec"].null_count() == 0
    assert "evaluation_kind" not in features.frame.columns


def test_strict_default_matches_explicit_strict_on_sample_tables() -> None:
    default = build_race_dataset(sample_tables(), stadium_numbers=[24])
    strict = build_race_dataset(
        sample_tables(),
        stadium_numbers=[24],
        as_of_mode=AS_OF_MODE_STRICT,
    )
    race_101 = default.entries.filter(pl.col("race_id") == 101).sort("entry_number")
    assert race_101["exhibition_time_sec"].to_list()[0] == 6.71
    assert default.evaluation_counts == strict.evaluation_counts
    assert default.exclusion_counts == strict.exclusion_counts


def test_exploratory_features_are_built_from_late_bulk_rows() -> None:
    strict = build_race_dataset(
        bulk_historical_tables(),
        stadium_numbers=[24],
        as_of_mode=AS_OF_MODE_STRICT,
    )
    exploratory = build_race_dataset(
        bulk_historical_tables(),
        stadium_numbers=[24],
        as_of_mode=AS_OF_MODE_EXPLORATORY,
    )
    strict_features = build_features(
        strict.entries.filter(pl.col("race_id") == 301),
        V001_FLAGS,
    )
    exploratory_features = build_features(
        exploratory.entries.filter(pl.col("race_id") == 301),
        V001_FLAGS,
    )
    assert strict_features.frame["national_win_rate"].null_count() == 6
    assert exploratory_features.frame["national_win_rate"].null_count() == 0
    assert exploratory_features.frame["exhibition_time_sec"].to_list()[0] == 6.81


def test_exploratory_labels_keep_null_reason_then_missing_result() -> None:
    tables = bulk_missing_result_tables(completed_races=120)
    result = build_race_dataset(
        tables,
        stadium_numbers=[24],
        include_labels=True,
        as_of_mode=AS_OF_MODE_EXPLORATORY,
    )
    reasons = result.races.sort("race_id")["exclusion_reason"].to_list()
    assert reasons[:120] == [None] * 120
    assert reasons[-1] == "missing_result"
    assert result.races.schema["exclusion_reason"] == pl.String
    assert result.exclusion_counts["missing_result"] == 1
    assert result.exclusion_counts["eligible_trainable"] == 120
    assert result.evaluation_counts[EVALUATION_EXPLORATORY] == 121
    features = build_features(result.entries, V001_FLAGS)
    assert features.frame.height == result.entries.height
    assert features.frame["national_win_rate"].null_count() == 0


def test_strict_mode_on_bulk_missing_result_fixture_still_uses_missing_deadline() -> None:
    result = build_race_dataset(
        bulk_missing_result_tables(completed_races=120),
        stadium_numbers=[24],
        include_labels=True,
        as_of_mode=AS_OF_MODE_STRICT,
    )
    reasons = set(result.races["exclusion_reason"].to_list())
    assert reasons == {"missing_deadline"}
    assert result.evaluation_counts[EVALUATION_EXPLORATORY] == 0
    assert result.races["prediction_at_utc"].null_count() == result.races.height
