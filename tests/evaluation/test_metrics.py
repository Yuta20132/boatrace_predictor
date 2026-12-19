"""Metric tests on synthetic probabilities. Not real-data accuracy."""

from boatrace_predictor.evaluation.comparison import compare_experiments
from boatrace_predictor.evaluation.metrics import evaluate_races, race_brier, race_log_loss
from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    combine_conditional_trifecta,
)


def _uniform_rows() -> list[TrifectaProbability]:
    first = {b: 1 / 6 for b in range(1, 7)}
    second = {i: {b: 0.2 for b in range(1, 7) if b != i} for i in range(1, 7)}
    third = {
        (i, j): {b: 0.25 for b in range(1, 7) if b not in (i, j)}
        for i in range(1, 7)
        for j in range(1, 7)
        if i != j
    }
    return combine_conditional_trifecta(first, second, third)


def _peaked_rows(actual: tuple[int, int, int]) -> list[TrifectaProbability]:
    rows = _uniform_rows()
    peaked = []
    for row in rows:
        probability = 0.88 if (row.first, row.second, row.third) == actual else 0.12 / 119
        peaked.append(TrifectaProbability(row.first, row.second, row.third, probability))
    return peaked


def test_perfectish_prediction_beats_uniform() -> None:
    actual = (1, 2, 3)
    uniform = _uniform_rows()
    peaked = _peaked_rows(actual)
    assert race_log_loss(peaked, actual) < race_log_loss(uniform, actual)
    assert race_brier(peaked, actual) < race_brier(uniform, actual)


def test_evaluate_races_reports_hit_rates() -> None:
    labels = {1: (1, 2, 3), 2: (2, 1, 3)}
    predictions = {1: _peaked_rows((1, 2, 3)), 2: _peaked_rows((2, 1, 3))}
    metrics = evaluate_races(predictions, labels)
    assert metrics["race_count"] == 2
    assert metrics["trifecta_top1"] == 1.0
    assert metrics["first_place_accuracy"] == 1.0
    assert len(metrics["calibration"]) == 10


def test_compare_experiments_uses_shared_races_only() -> None:
    labels = {1: (1, 2, 3), 2: (2, 1, 3), 3: (3, 1, 2)}
    left = {1: _uniform_rows(), 2: _uniform_rows()}
    right = {2: _peaked_rows((2, 1, 3)), 3: _peaked_rows((3, 1, 2))}
    compared = compare_experiments(left, right, labels)
    assert compared["race_ids"] == [2]
    assert compared["race_count"] == 1
    assert compared["delta_log_loss"] < 0
