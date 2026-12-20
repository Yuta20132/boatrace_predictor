"""Unlabeled predict pipeline on synthetic fixtures. Not live inference."""

from datetime import date
from pathlib import Path

import polars as pl
import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import EVALUATION_EXPLORATORY
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.models.finish_order.trifecta import validate_trifecta_probs
from boatrace_predictor.pipelines.predict import run_predict
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import (
    bulk_historical_tables,
    trainable_split_tables,
    write_tables_to_sqlite,
)

CONFIG = Path("configs/experiments/v001_baseline.yaml")
runner = CliRunner()
V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
}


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


def test_predict_emits_120_probs_without_labels(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = trainable_split_tables()
    write_tables_to_sqlite(engine, tables)
    config_path = _write_fast_configs(tmp_path)
    trained = run_train(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="predict_run",
    )
    unlabeled = build_race_dataset(tables, stadium_numbers=[24], include_labels=False)
    labeled = build_race_dataset(tables, stadium_numbers=[24], include_labels=True)
    left = build_features(unlabeled.entries.filter(pl.col("race_id") == 400), V001_FLAGS)
    right = build_features(labeled.entries.filter(pl.col("race_id") == 400), V001_FLAGS)
    assert left.feature_columns == right.feature_columns
    result = run_predict(
        engine,
        trained.experiment,
        trained.run_id,
        stadium=24,
        race_date=date(2026, 2, 1),
        race_number=1,
        artifact_dir=tmp_path / "artifacts",
        config_path=config_path,
        output_dir=tmp_path / "predictions",
    )
    validate_trifecta_probs(result.probabilities)
    assert result.as_of_mode == "strict"
    assert result.output_path is not None
    written = pl.read_parquet(result.output_path)
    assert written.height == 120
    assert written["run_id"].unique().to_list() == ["predict_run"]


def test_predict_strict_default_does_not_use_late_bulk_rows(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    trained = run_train(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="strict_predict",
    )
    bulk_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(bulk_engine, bulk_historical_tables())
    try:
        run_predict(
            bulk_engine,
            trained.experiment,
            trained.run_id,
            stadium=24,
            race_date=date(2024, 6, 1),
            race_number=3,
            artifact_dir=tmp_path / "artifacts",
            config_path=config_path,
        )
    except ValueError as exc:
        assert "not predictable" in str(exc) or "not found" in str(exc)
    else:
        raise AssertionError("strict predict must not score a late bulk race")


def test_predict_exploratory_is_explicit_and_labeled(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    trained = run_train(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="exp_predict",
    )
    bulk_engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(bulk_engine, bulk_historical_tables())
    result = run_predict(
        bulk_engine,
        trained.experiment,
        trained.run_id,
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=3,
        artifact_dir=tmp_path / "artifacts",
        config_path=config_path,
        as_of_mode="exploratory",
    )
    assert result.as_of_mode == "exploratory"
    assert result.evaluation_kind == EVALUATION_EXPLORATORY
    validate_trifecta_probs(result.probabilities)


def test_predict_cli(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    monkeypatch.setattr("boatrace_predictor.cli.create_readonly_engine", lambda _settings: engine)
    config_path = _write_fast_configs(tmp_path)
    trained = run_train(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="cli_predict",
    )
    result = runner.invoke(
        app,
        [
            "predict",
            "--experiment",
            trained.experiment,
            "--run-id",
            trained.run_id,
            "--stadium",
            "24",
            "--date",
            "2026-02-01",
            "--race",
            "1",
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--config",
            str(config_path),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "combinations=120" in result.stdout
    assert "as_of_mode=strict" in result.stdout
