"""Evaluate a synthetically trained run. Metrics here are wiring checks only."""

from pathlib import Path

import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.evaluation.metrics import group_metric_by_key
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import run_train
from tests.evaluation.test_metrics import _peaked_rows, _uniform_rows
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v001_baseline.yaml")
runner = CliRunner()


def _write_fast_configs(tmp_path: Path) -> Path:
    model_path = tmp_path / "lightgbm_fast.yaml"
    model_path.write_text(
        yaml.safe_dump(
            {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.1,
                "num_leaves": 8,
                "min_child_samples": 1,
                "n_estimators": 20,
                "early_stopping_rounds": 3,
                "verbose": -1,
            }
        ),
        encoding="utf-8",
    )
    experiment = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    experiment["model"]["config"] = str(model_path)
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment, allow_unicode=True), encoding="utf-8")
    return experiment_path


def test_evaluate_writes_metrics_and_predictions(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    trained = run_train(
        engine,
        config_path,
        artifact_dir=artifact_dir,
        run_id="eval_run",
    )
    result = run_evaluate(
        engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=artifact_dir,
        config_path=config_path,
        split="test",
    )
    assert result.race_count == 4
    assert (trained.run_dir / "metrics.json").exists()
    predictions = trained.run_dir / "predictions" / "test.parquet"
    assert predictions.exists()
    assert "log_loss" in result.metrics
    assert "24" in result.metrics["by_stadium"]
    assert result.metrics["split"] == "test"
    assert "payouts" in result.metrics
    assert result.metrics["payouts"]["evaluation"] == "confirmed_payout_settlement"
    assert result.metrics["payouts"]["uses_pre_deadline_odds"] is False
    assert result.metrics["payouts"]["skipped_no_payout"] == 4
    assert result.metrics["payouts"]["bet_count"] == 0
    assert "odds" in result.metrics
    assert result.metrics["odds"]["skipped_no_odds"] == 4
    assert result.metrics["odds"]["bet_count"] == 0


def test_evaluate_cli(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "cli-artifacts"
    trained = run_train(engine, config_path, artifact_dir=artifact_dir, run_id="cli_eval")
    result = runner.invoke(
        app,
        [
            "evaluate",
            "--experiment",
            trained.experiment,
            "--run-id",
            trained.run_id,
            "--artifact-dir",
            str(artifact_dir),
            "--config",
            str(config_path),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "log_loss=" in result.stdout
    assert "payout_evaluation=confirmed_payout_settlement" in result.stdout
    assert "skipped_no_odds=" in result.stdout


def test_group_metric_by_key_splits_races() -> None:
    labels = {1: (1, 2, 3), 2: (2, 1, 3)}
    predictions = {1: _peaked_rows((1, 2, 3)), 2: _uniform_rows()}
    grouped = group_metric_by_key(predictions, labels, {1: "2026-02", 2: "2026-03"})
    assert set(grouped) == {"2026-02", "2026-03"}
    assert grouped["2026-02"]["trifecta_top1"] == 1.0
    assert grouped["2026-02"]["race_count"] == 1
