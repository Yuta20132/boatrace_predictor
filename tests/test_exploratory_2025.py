"""Exploratory 2025 fixture checks. These are wiring tests, not live accuracy."""

from pathlib import Path

import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import (
    bulk_validation_year_tables,
    trainable_split_tables,
    write_tables_to_sqlite,
)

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


def test_dataset_cli_builds_2025_exploratory_bulk(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, bulk_validation_year_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    output_dir = tmp_path / "exploratory-2025"
    result = runner.invoke(
        app,
        [
            "dataset",
            "--config",
            str(CONFIG),
            "--output-dir",
            str(output_dir),
            "--as-of-mode",
            "exploratory",
            "--start-date",
            "2025-01-01",
            "--end-date",
            "2025-12-31",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "as_of_mode=exploratory" in result.stdout
    assert "races=4" in result.stdout
    assert "exploratory_bulk" in result.stdout
    assert (output_dir / "features.parquet").exists()


def test_evaluate_cli_scores_2025_validation_exploratory(tmp_path: Path, monkeypatch) -> None:
    train_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(train_engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    trained = run_train(train_engine, config_path, artifact_dir=artifact_dir, run_id="eval_2025")

    eval_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(eval_engine, bulk_validation_year_tables())
    monkeypatch.setattr(
        "boatrace_predictor.cli.open_readonly_engine",
        lambda _settings: eval_engine,
    )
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
            "--split",
            "validation",
            "--as-of-mode",
            "exploratory",
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "log_loss=" in result.stdout
    metrics = (trained.run_dir / "metrics.json").read_text(encoding="utf-8")
    assert '"split": "validation"' in metrics
    assert "exploratory_bulk" in metrics


def test_train_fails_when_only_2025_rows_exist(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, bulk_validation_year_tables())
    config_path = _write_fast_configs(tmp_path)
    try:
        run_train(
            engine,
            config_path,
            artifact_dir=tmp_path / "artifacts",
            as_of_mode="exploratory",
        )
    except ValueError as exc:
        assert "no trainable labeled rows" in str(exc)
    else:
        raise AssertionError("train should fail when the 2022-2024 window is empty")


def test_evaluate_pipeline_reads_2025_validation_from_engine(tmp_path: Path) -> None:
    train_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(train_engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    trained = run_train(
        train_engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="lib_2025",
    )
    eval_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(eval_engine, bulk_validation_year_tables())
    result = run_evaluate(
        eval_engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=tmp_path / "artifacts",
        config_path=config_path,
        split="validation",
        as_of_mode="exploratory",
    )
    assert result.race_count == 4
    assert result.metrics["split"] == "validation"
    assert result.metrics["evaluation_counts"]["exploratory_bulk"] == 4
