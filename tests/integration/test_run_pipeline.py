"""Combined run pipeline and run-ID artifact tracing on fixtures."""

from pathlib import Path

import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.pipelines.run import run_experiment, trace_run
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


def test_run_traces_config_model_races_and_metrics(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    result = run_experiment(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        data_dir=tmp_path / "data",
        run_id="trace_run",
    )
    traced = trace_run(tmp_path / "artifacts", result.experiment, result.run_id)
    metadata = traced["metadata"].read_text(encoding="utf-8")
    assert '"run_id": "trace_run"' in metadata
    assert traced["predictions"].exists()
    assert (result.dataset_dir / "features.parquet").exists()
    report = traced["report"].read_text(encoding="utf-8")
    assert "not real-data accuracy" in report


def test_run_cli(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    monkeypatch.setattr("boatrace_predictor.cli.create_readonly_engine", lambda _settings: engine)
    config_path = _write_fast_configs(tmp_path)
    result = runner.invoke(
        app,
        [
            "run",
            "--config",
            str(config_path),
            "--artifact-dir",
            str(tmp_path / "cli-artifacts"),
            "--data-dir",
            str(tmp_path / "cli-data"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "run_id=" in result.stdout
