"""Time-series CV and validation-only search on synthetic rows."""

from datetime import date

import polars as pl

from boatrace_predictor.training.cross_validation import (
    assert_fold_is_forward_only,
    time_series_folds,
)
from boatrace_predictor.training.hyperparameter import search_hyperparameters
from tests.models.test_trifecta import _synthetic_training_tables


def test_time_series_folds_do_not_train_on_future_races() -> None:
    races = pl.DataFrame(
        {
            "race_id": list(range(1, 13)),
            "race_date": [date(2024, 1, day) for day in range(1, 13)],
        }
    )
    folds = time_series_folds(races, n_folds=3, min_train_races=2)
    assert folds
    for fold in folds:
        assert_fold_is_forward_only(fold)
        assert max(fold.train_race_ids) < min(fold.validation_race_ids)


def test_search_uses_validation_labels_only() -> None:
    entries, features, feature_columns = _synthetic_training_tables(24)
    train_entries = entries.filter(pl.col("race_id") <= 16)
    train_features = features.filter(pl.col("race_id") <= 16)
    validation_entries = entries.filter(pl.col("race_id") > 16).with_columns(
        pl.col("first_place"),
        pl.col("second_place"),
        pl.lit(None).alias("third_place"),
    )
    # Restore third place from finish labels.
    third = (
        entries.filter(pl.col("finish_place") == 3)
        .select("race_id", pl.col("entry_number").alias("third_place"))
    )
    validation_entries = (
        entries.filter(pl.col("race_id") > 16)
        .drop("third_place", strict=False)
        .join(third, on="race_id", how="left")
    )
    validation_features = features.filter(pl.col("race_id") > 16)
    base = {
        "objective": "binary",
        "learning_rate": 0.1,
        "num_leaves": 8,
        "min_child_samples": 1,
        "n_estimators": 8,
        "verbosity": -1,
    }
    result = search_hyperparameters(
        train_entries,
        train_features,
        validation_entries,
        validation_features,
        feature_columns,
        base,
        grid=[{"num_leaves": 8}, {"num_leaves": 12}],
        seed=42,
    )
    assert len(result.trials) == 2
    assert result.validation_log_loss < float("inf")
    assert result.params["num_leaves"] in {8, 12}
