"""Feature builder tests. Tables in, tables out, no database."""

import polars as pl

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.features.builder import build_features, features_equal
from boatrace_predictor.features.schema import LEAKY_COLUMNS, selected_feature_columns
from tests.fixtures.sample_tables import sample_tables

V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
    "racer_history": False,
    "course": False,
}


def _omura_entries() -> pl.DataFrame:
    return build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True).entries


def test_training_and_inference_features_match() -> None:
    entries = _omura_entries()
    train = build_features(entries, V001_FLAGS)
    inference_input = entries.drop([c for c in entries.columns if c in LEAKY_COLUMNS])
    infer = build_features(inference_input, V001_FLAGS)
    assert features_equal(train, infer)
    assert train.feature_columns == selected_feature_columns(V001_FLAGS)


def test_six_boats_share_column_order_and_types() -> None:
    entries = _omura_entries().filter(pl.col("race_id") == 101)
    result = build_features(entries, V001_FLAGS)
    assert result.frame.height == 6
    assert result.frame.columns == ["race_id"] + result.feature_columns
    for name in result.feature_columns:
        assert str(result.frame.schema[name]) == result.dtypes[name]


def test_leaky_columns_are_not_emitted() -> None:
    result = build_features(_omura_entries(), V001_FLAGS)
    assert LEAKY_COLUMNS.isdisjoint(result.frame.columns)


def test_relative_rank_prefers_faster_exhibition_time() -> None:
    result = build_features(
        _omura_entries().filter(pl.col("race_id") == 101),
        V001_FLAGS,
    )
    ranks = result.frame.sort("entry_number")["exhibition_time_sec_rank"].to_list()
    assert ranks[0] == 1
    assert ranks[-1] == 6


def test_missing_exhibition_stays_null() -> None:
    entries = _omura_entries().filter(pl.col("race_id") == 103)
    result = build_features(entries, V001_FLAGS)
    assert result.frame["exhibition_time_sec"].null_count() == result.frame.height


def test_later_preview_does_not_change_features() -> None:
    tables = sample_tables()
    baseline = build_features(
        build_race_dataset(tables, stadium_numbers=[24]).entries,
        V001_FLAGS,
    )
    late = tables["entry_previews"].with_columns(
        pl.when(pl.col("fetch_id") == 3)
        .then(5.0)
        .otherwise(pl.col("exhibition_time_sec"))
        .alias("exhibition_time_sec")
    )
    tables["entry_previews"] = late
    rebuilt = build_features(
        build_race_dataset(tables, stadium_numbers=[24]).entries,
        V001_FLAGS,
    )
    assert features_equal(baseline, rebuilt)
