"""Calibration, ensemble, importance, and report wiring on synthetic inputs."""

from pathlib import Path

import polars as pl

from boatrace_predictor.evaluation.calibration import write_calibration_plot
from boatrace_predictor.evaluation.feature_importance import write_feature_importance
from boatrace_predictor.evaluation.report import write_evaluation_report
from boatrace_predictor.models.calibration import ProbabilityCalibrator
from boatrace_predictor.models.ensemble import ensemble_trifecta
from boatrace_predictor.models.finish_order.trifecta import validate_trifecta_probs
from boatrace_predictor.training.trainer import train_finish_order_models
from tests.evaluation.test_metrics import _peaked_rows, _uniform_rows
from tests.models.test_trifecta import _synthetic_training_tables


def test_calibrator_keeps_120_valid_probabilities() -> None:
    predicted = []
    hits = []
    for race in range(20):
        rows = _peaked_rows((1, 2, 3)) if race % 2 == 0 else _uniform_rows()
        actual = (1, 2, 3)
        for row in rows:
            predicted.append(row.probability)
            hits.append(int((row.first, row.second, row.third) == actual))
    calibrator = ProbabilityCalibrator.fit(predicted, hits)
    adjusted = calibrator.transform_race(_uniform_rows())
    validate_trifecta_probs(adjusted)


def test_ensemble_averages_member_probabilities() -> None:
    left = _uniform_rows()
    right = _peaked_rows((1, 2, 3))
    mixed = ensemble_trifecta([left, right])
    validate_trifecta_probs(mixed)
    peaked = next(row for row in right if (row.first, row.second, row.third) == (1, 2, 3))
    blended = next(row for row in mixed if (row.first, row.second, row.third) == (1, 2, 3))
    uniform = next(row for row in left if (row.first, row.second, row.third) == (1, 2, 3))
    assert uniform.probability < blended.probability < peaked.probability


def test_importance_calibration_plot_and_report(tmp_path: Path) -> None:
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
    importance = write_feature_importance(models, tmp_path / "feature_importance.csv")
    table = pl.read_csv(importance)
    assert table.height > 0
    plot = write_calibration_plot([0.1, 0.8], [0, 1], tmp_path / "calibration.png")
    assert plot.exists()
    report = write_evaluation_report(
        {"race_count": 2, "log_loss": 1.23},
        tmp_path / "evaluation.html",
    )
    text = report.read_text(encoding="utf-8")
    assert "wiring checks" in text
