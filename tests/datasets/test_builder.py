"""Dataset assembly tests using fixture tables only."""

from datetime import date, datetime

import polars as pl

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.splitter import assign_splits, attach_split_to_entries
from boatrace_predictor.datasets.validator import DatasetValidationError, validate_dataset
from tests.fixtures.sample_tables import sample_tables


def test_builder_keeps_one_row_per_entry_and_omura_only() -> None:
    result = build_race_dataset(
        sample_tables(),
        stadium_numbers=[24],
        prediction_minutes_before_deadline=5,
        include_labels=True,
    )
    assert set(result.entries["stadium_number"].unique().to_list()) == {24}
    assert result.entries.select(["race_id", "entry_number"]).n_unique() == result.entries.height
    race_101 = result.entries.filter(result.entries["race_id"] == 101)
    assert race_101.height == 6
    assert race_101["entry_number"].to_list() == [1, 2, 3, 4, 5, 6]


def test_late_preview_and_result_weather_are_excluded() -> None:
    result = build_race_dataset(
        sample_tables(),
        stadium_numbers=[24],
        prediction_minutes_before_deadline=5,
    )
    race_101 = result.entries.filter(result.entries["race_id"] == 101).sort("entry_number")
    assert race_101["exhibition_time_sec"].to_list()[0] == 6.71
    assert race_101["exhibition_course"].to_list() == [1, 2, 3, 4, 5, 6]
    assert race_101["wind_speed_mps"].to_list() == [3] * 6
    prediction_at = race_101["prediction_at_utc"][0]
    assert prediction_at == datetime(2024, 6, 1, 3, 25, 0)


def test_exclusion_reasons_are_counted() -> None:
    result = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True)
    reasons = {
        int(row["race_id"]): row["exclusion_reason"] for row in result.races.iter_rows(named=True)
    }
    assert reasons[101] is None
    assert reasons[102] is None
    assert reasons[103] == "not_six_entries"
    assert reasons[104] == "tied_top3"
    assert result.exclusion_counts["not_six_entries"] == 1
    assert result.exclusion_counts["tied_top3"] == 1
    assert result.exclusion_counts["eligible_trainable"] == 2


def test_splits_do_not_share_race_ids() -> None:
    built = build_race_dataset(sample_tables(), stadium_numbers=[24])
    races = assign_splits(
        built.races,
        train_start=date(2022, 1, 1),
        train_end=date(2024, 12, 31),
        validation_start=date(2025, 1, 1),
        validation_end=date(2025, 12, 31),
        test_start=date(2026, 1, 1),
        test_end=date(2026, 11, 30),
    )
    entries = attach_split_to_entries(built.entries, races)
    validate_dataset(entries, races)
    train_ids = set(races.filter(races["split"] == "train")["race_id"].to_list())
    val_ids = set(races.filter(races["split"] == "validation")["race_id"].to_list())
    test_ids = set(races.filter(races["split"] == "test")["race_id"].to_list())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    mixed = entries.group_by("race_id").agg(pl.col("split").n_unique().alias("n_splits"))
    assert mixed.filter(pl.col("n_splits") > 1).height == 0


def test_validator_rejects_duplicate_entries() -> None:
    built = build_race_dataset(sample_tables(), stadium_numbers=[24])
    duplicated = built.entries.vstack(built.entries.head(1))
    try:
        validate_dataset(duplicated, built.races)
    except DatasetValidationError:
        return
    raise AssertionError("expected duplicate detection")
