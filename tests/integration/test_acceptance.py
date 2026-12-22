"""Acceptance checks that synthetic fixtures can support on this tree."""

from datetime import date, datetime
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.splitter import assign_splits, attach_split_to_entries
from boatrace_predictor.datasets.validator import validate_dataset
from boatrace_predictor.features.builder import build_features, features_equal
from boatrace_predictor.features.schema import LEAKY_COLUMNS
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import validate_trifecta_probs
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.training.trainer import (
    load_finish_order_models,
    save_finish_order_models,
    train_finish_order_models,
)
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite

V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
}
TINY_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 1,
    "n_estimators": 8,
    "verbosity": -1,
}
CONFIG = Path("configs/experiments/v001_baseline.yaml")


def test_later_rows_do_not_change_past_features() -> None:
    tables = sample_tables()
    baseline = build_features(build_race_dataset(tables, stadium_numbers=[24]).entries, V001_FLAGS)
    tables["entry_previews"] = tables["entry_previews"].with_columns(
        pl.when(pl.col("fetch_id") == 3)
        .then(5.0)
        .otherwise(pl.col("exhibition_time_sec"))
        .alias("exhibition_time_sec")
    )
    rebuilt = build_features(build_race_dataset(tables, stadium_numbers=[24]).entries, V001_FLAGS)
    assert features_equal(baseline, rebuilt)


def test_split_race_ids_stay_disjoint() -> None:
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


def test_labeled_and_unlabeled_feature_columns_match() -> None:
    labeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True)
    unlabeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=False)
    train = build_features(labeled.entries, V001_FLAGS)
    infer_input = unlabeled.entries.drop(
        [c for c in unlabeled.entries.columns if c in LEAKY_COLUMNS]
    )
    infer = build_features(infer_input, V001_FLAGS)
    race_train = train.frame.filter(pl.col("race_id") == 101)
    race_infer = infer.frame.filter(pl.col("race_id") == 101)
    assert train.feature_columns == infer.feature_columns
    assert train.dtypes == infer.dtypes
    assert race_train.columns == race_infer.columns
    assert race_train.height == 6
    assert race_infer.height == 6
    for name in train.feature_columns:
        assert str(race_train.schema[name]) == str(race_infer.schema[name])
    assert features_equal(
        train.__class__(race_train, train.feature_columns, train.dtypes),
        infer.__class__(race_infer, infer.feature_columns, infer.dtypes),
    )


def _training_rows() -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    labeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True)
    race_entries = labeled.entries.filter(pl.col("race_id") == 101)
    features = build_features(race_entries, V001_FLAGS)
    entry_rows = []
    feature_rows = []
    for offset in range(24):
        race_id = 2000 + offset
        winner = (offset % 6) + 1
        order = [winner] + [boat for boat in range(1, 7) if boat != winner]
        place = {boat: idx + 1 for idx, boat in enumerate(order)}
        for row in features.frame.iter_rows(named=True):
            boat = int(row["entry_number"])
            entry_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": boat,
                    "finish_place": place[boat],
                    "first_place": order[0],
                    "second_place": order[1],
                    "is_trainable": True,
                }
            )
            copied = dict(row)
            copied["race_id"] = race_id
            feature_rows.append(copied)
    return pl.DataFrame(entry_rows), pl.DataFrame(feature_rows), features.feature_columns


def test_120_probabilities_and_reloaded_models(tmp_path: Path) -> None:
    entries, features, columns = _training_rows()
    models = train_finish_order_models(entries, features, columns, TINY_PARAMS, seed=7)
    save_finish_order_models(models, tmp_path)
    unlabeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=False)
    race = build_features(
        unlabeled.entries.filter(pl.col("race_id") == 101),
        V001_FLAGS,
    ).frame
    predicted = TrifectaPredictor(models).predict_race(race)
    validate_trifecta_probs(predicted)
    assert len(predicted) == 120
    assert abs(sum(row.probability for row in predicted) - 1.0) < 1e-6
    reloaded = TrifectaPredictor(load_finish_order_models(tmp_path)).predict_race(race)
    for left, right in zip(predicted, reloaded, strict=True):
        assert (left.first, left.second, left.third) == (right.first, right.second, right.third)
        assert abs(left.probability - right.probability) < 1e-12


def test_empty_collector_tables_build_zero_races(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    empty = {name: frame.head(0) for name, frame in sample_tables().items()}
    write_tables_to_sqlite(engine, empty)
    result = run_build_dataset(engine, CONFIG, output_dir=tmp_path)
    assert result.races.height == 0
    assert result.entries.height == 0
    assert result.as_of_mode == "exploratory"


def test_preview_weather_only() -> None:
    result = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=False)
    race_101 = result.entries.filter(pl.col("race_id") == 101)
    assert race_101["wind_speed_mps"].to_list() == [3] * 6
    assert race_101["prediction_at_utc"][0] == datetime(2024, 6, 1, 3, 25, 0)
