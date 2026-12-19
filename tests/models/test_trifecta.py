"""Conditional trifecta tests with synthetic inputs. Not real race accuracy."""

from pathlib import Path

import polars as pl

from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import (
    combine_conditional_trifecta,
    normalize_candidate_probs,
    validate_trifecta_probs,
)
from boatrace_predictor.training.trainer import (
    load_finish_order_models,
    save_finish_order_models,
    train_finish_order_models,
)


def test_example_conditional_product() -> None:
    first = {1: 0.60, 2: 0.10, 3: 0.10, 4: 0.10, 5: 0.05, 6: 0.05}
    second = {
        i: normalize_candidate_probs({b: 0.30 if b == 2 else 0.14 for b in range(1, 7) if b != i})
        for i in range(1, 7)
    }
    # Force the documented example path 1-2-3 after the first-stage mass is set.
    second[1] = normalize_candidate_probs({2: 0.30, 3: 0.175, 4: 0.175, 5: 0.175, 6: 0.175})
    third = {}
    for i in range(1, 7):
        for j in range(1, 7):
            if i == j:
                continue
            remaining = [b for b in range(1, 7) if b not in (i, j)]
            scores = {b: 0.25 for b in remaining}
            if (i, j) == (1, 2):
                scores = {3: 0.25, 4: 0.25, 5: 0.25, 6: 0.25}
            third[(i, j)] = normalize_candidate_probs(scores)
    rows = combine_conditional_trifecta(first, second, third)
    validate_trifecta_probs(rows)
    target = next(row for row in rows if (row.first, row.second, row.third) == (1, 2, 3))
    assert abs(target.probability - 0.045) < 1e-12


def test_120_combinations_are_complete() -> None:
    first = {b: 1 / 6 for b in range(1, 7)}
    second = {i: {b: 0.2 for b in range(1, 7) if b != i} for i in range(1, 7)}
    third = {
        (i, j): {b: 0.25 for b in range(1, 7) if b not in (i, j)}
        for i in range(1, 7)
        for j in range(1, 7)
        if i != j
    }
    rows = combine_conditional_trifecta(first, second, third)
    validate_trifecta_probs(rows)
    assert abs(sum(row.probability for row in rows) - 1.0) < 1e-6


def _synthetic_training_tables(
    race_count: int = 24,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    feature_columns = ["entry_number", "national_win_rate", "exhibition_time_sec"]
    entry_rows = []
    feature_rows = []
    for race_id in range(1, race_count + 1):
        winner = (race_id % 6) + 1
        order = [winner] + [b for b in range(1, 7) if b != winner]
        place = {boat: idx + 1 for idx, boat in enumerate(order)}
        for boat in range(1, 7):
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
            feature_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": boat,
                    "national_win_rate": 8.0 - boat * 0.2 + (0.5 if boat == winner else 0.0),
                    "exhibition_time_sec": 6.7 + boat * 0.02,
                }
            )
    return pl.DataFrame(entry_rows), pl.DataFrame(feature_rows), feature_columns


def test_trained_models_emit_120_probs_and_reload(tmp_path: Path) -> None:
    entries, features, feature_columns = _synthetic_training_tables()
    params = {
        "objective": "binary",
        "learning_rate": 0.1,
        "num_leaves": 8,
        "min_child_samples": 1,
        "n_estimators": 12,
        "verbosity": -1,
    }
    models = train_finish_order_models(entries, features, feature_columns, params, seed=42)
    save_finish_order_models(models, tmp_path)
    race = features.filter(pl.col("race_id") == 1)
    predicted = TrifectaPredictor(models).predict_race(race)
    validate_trifecta_probs(predicted)
    reloaded = TrifectaPredictor(load_finish_order_models(tmp_path)).predict_race(race)
    for left, right in zip(predicted, reloaded, strict=True):
        assert (left.first, left.second, left.third) == (right.first, right.second, right.third)
        assert abs(left.probability - right.probability) < 1e-12
