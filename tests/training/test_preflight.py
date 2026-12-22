"""Preflight and empty-window training failures on fixtures. Not real-data accuracy."""

import json
from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
import yaml
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.experiment_config import dataset_as_of_mode
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.preflight import run_preflight
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import (
    empty_collector_tables,
    sample_tables,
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


def _late_bulk_tables() -> dict[str, pl.DataFrame]:
    """v001 windows with labels, but every fetch arrives after the deadline."""
    tables = trainable_split_tables()
    late = datetime(2026, 12, 19, 14, 0, 0)
    tables["source_fetches"] = tables["source_fetches"].with_columns(
        pl.lit(late).alias("available_at_utc"),
        pl.lit(late).alias("fetched_at_utc"),
    )
    return tables


def test_preflight_ready_when_yaml_windows_have_labeled_rows() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    result = run_preflight(engine, CONFIG)
    assert result.ready_to_train is True
    assert result.as_of_mode == "exploratory"
    assert result.required_tables_missing == []
    assert result.windows["train"].labeled_trainable == 18
    assert result.windows["validation"].labeled_trainable == 8
    assert result.windows["test"].labeled_trainable == 4
    assert result.strict_train_labeled == 18
    assert result.weather_preview_rows > 0
    assert result.optional_tables["motors"] == "absent"
    assert result.optional_tables["boats"] == "absent"
    report = result.report()
    assert "ready_to_train=true" in report
    assert "train window=2022-01-01..2024-12-31" in report
    assert "weather_phase=preview" in report


def test_preflight_reports_empty_windows_without_training() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, empty_collector_tables())
    result = run_preflight(engine, CONFIG)
    assert result.ready_to_train is False
    assert result.windows["train"].race_count == 0
    assert result.windows["validation"].race_count == 0
    assert result.windows["test"].race_count == 0
    report = result.report()
    assert "ready_to_train=false" in report
    assert "train window 2022-01-01..2024-12-31 has 0 races" in report
    assert "no trainable labeled rows" in report
    assert "validation window=2025-01-01..2025-12-31" in report
    assert "test window=2026-01-01..2026-11-30" in report


def test_preflight_reports_missing_required_table() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE entry_results"))
    result = run_preflight(engine, CONFIG)
    assert result.ready_to_train is False
    assert "entry_results" in result.required_tables_missing
    assert "required table missing: entry_results" in result.report()
    assert "no trainable labeled rows" in result.report()


def test_preflight_strict_reports_late_fetches_and_exploratory_can_train() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _late_bulk_tables())
    strict = run_preflight(engine, CONFIG, as_of_mode="point_in_time")
    assert strict.ready_to_train is False
    assert strict.windows["train"].race_count == 18
    assert strict.windows["train"].labeled_trainable == 0
    assert strict.strict_train_labeled == 0
    assert strict.exploratory_train_labeled == 18
    report = strict.report()
    assert "strict as-of left 0 trainable labeled races" in report
    assert "available_at_utc <= prediction_at_utc" in report
    assert "--data-mode historical" in report
    assert "no trainable labeled rows" in report

    default = run_preflight(engine, CONFIG)
    assert default.ready_to_train is True
    assert default.as_of_mode == "exploratory"
    assert default.windows["train"].labeled_trainable == 18
    assert default.windows["train"].exploratory_bulk == 18
    assert default.windows["train"].reconstructed_pre_deadline == 0
    assert "evaluation_kind" not in default.report()
    assert "exploratory_bulk=18" in default.report()
    assert "weather_phase=preview" in default.report()


def test_train_empty_window_fails_with_preflight_reason(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    config_path = _write_fast_configs(tmp_path)
    experiment = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment["dataset"]["train"] = {"start_date": "2020-01-01", "end_date": "2020-12-31"}
    config_path.write_text(yaml.safe_dump(experiment, allow_unicode=True), encoding="utf-8")
    artifact_dir = tmp_path / "artifacts"
    try:
        run_train(engine, config_path, artifact_dir=artifact_dir, run_id="empty_train")
    except ValueError as exc:
        message = str(exc)
        assert "no trainable labeled rows" in message
        assert "train window 2020-01-01..2020-12-31 has 0 races" in message
        assert "ready_to_train=false" in message
        assert not (artifact_dir / "v001_baseline" / "empty_train").exists()
        return
    raise AssertionError("expected train to refuse an empty train window")


def test_train_empty_database_fails_with_preflight_reason(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, empty_collector_tables())
    config_path = _write_fast_configs(tmp_path)
    try:
        run_train(engine, config_path, artifact_dir=tmp_path / "empty", run_id="empty_db")
    except ValueError as exc:
        message = str(exc)
        assert "no trainable labeled rows" in message
        assert "ready_to_train=false" in message
        assert "train window=2022-01-01..2024-12-31 races=0" in message
        return
    raise AssertionError("expected empty database to fail preflight")


def test_preflight_cli_exits_nonzero_when_train_window_is_empty(monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, empty_collector_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    result = runner.invoke(app, ["preflight", "--config", str(CONFIG)])
    assert result.exit_code == 1, result.stdout
    assert "ready_to_train=false" in result.stdout
    assert "no trainable labeled rows" in result.stdout


def test_preflight_cli_succeeds_on_trainable_fixture(monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    result = runner.invoke(app, ["preflight", "--config", str(CONFIG)])
    assert result.exit_code == 0, result.stdout
    assert "ready_to_train=true" in result.stdout
    assert "labeled_trainable=18" in result.stdout


def test_default_train_uses_stored_past_rows_and_labels_exploratory_bulk(
    tmp_path: Path, monkeypatch
) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _late_bulk_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    config = _write_fast_configs(tmp_path)
    args = ["--config", str(config)]
    result = runner.invoke(app, ["preflight", *args])
    assert result.exit_code == 0, result.output
    assert "as_of_mode=exploratory" in result.output
    assert "exploratory_bulk=18" in result.output
    assert "weather_phase=preview" in result.output
    result = runner.invoke(app, ["train", *args, "--artifact-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    run = next(tmp_path.rglob("metadata.json")).parent
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["train_entry_rows"] == 18 * 6
    assert metadata["data_mode"] == "historical"
    assert metadata["as_of_mode"] == "exploratory"
    assert metadata["evaluation_counts"]["exploratory_bulk"] == 30
    assert metadata["evaluation_counts"].get("reconstructed_pre_deadline", 0) == 0
    assert (run / "models/third_place.txt").exists()
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["dataset"]["data_mode"] == "historical"
    assert dataset_as_of_mode(saved) == "exploratory"
    evaluated = run_evaluate(
        engine,
        metadata["experiment"],
        metadata["run_id"],
        config_path=config,
        artifact_dir=tmp_path,
        split="validation",
    )
    assert evaluated.metrics["data_mode"] == "historical"
    assert evaluated.metrics["evaluation_counts"] == {"exploratory_bulk": evaluated.race_count}


def test_historical_cli_trains_bulk_and_saves_effective_mode(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _late_bulk_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    config = _write_fast_configs(tmp_path)
    args = ["--config", str(config), "--data-mode", "historical"]
    result = runner.invoke(app, ["preflight", *args])
    assert result.exit_code == 0, result.output
    assert "exploratory_bulk=18" in result.output
    result = runner.invoke(app, ["train", *args, "--artifact-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    run = next(tmp_path.rglob("metadata.json")).parent
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["train_entry_rows"] == 18 * 6
    assert metadata["data_mode"] == "historical"
    assert metadata["as_of_mode"] == "exploratory"
    assert (run / "models/third_place.txt").exists()
    saved = yaml.safe_load((run / "config.yaml").read_text())
    assert saved["dataset"]["data_mode"] == "historical"
    assert dataset_as_of_mode(saved) == "exploratory"
    evaluated = run_evaluate(
        engine,
        metadata["experiment"],
        metadata["run_id"],
        config_path=config,
        artifact_dir=tmp_path,
        split="validation",
        as_of_mode="historical",
    )
    assert evaluated.metrics["data_mode"] == "historical"
    assert evaluated.metrics["evaluation_counts"] == {"exploratory_bulk": evaluated.race_count}


def test_historical_yaml_and_point_in_time_override(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _late_bulk_tables())
    path = _write_fast_configs(tmp_path)
    assert run_preflight(engine, path).ready_to_train
    assert not run_preflight(engine, path, as_of_mode="point_in_time").ready_to_train
    config = yaml.safe_load(path.read_text())
    config["dataset"]["data_mode"] = "point_in_time"
    point_in_time_path = tmp_path / "point_in_time.yaml"
    point_in_time_path.write_text(yaml.safe_dump(config))
    assert not run_preflight(engine, point_in_time_path).ready_to_train
    assert run_preflight(engine, point_in_time_path, as_of_mode="historical").ready_to_train
    run_build_dataset(engine, path, output_dir=tmp_path)
    with pytest.raises(ValueError, match="does not match"):
        run_train(engine, path, dataset_dir=tmp_path, as_of_mode="point_in_time")


def test_mode_compatibility_and_errors() -> None:
    assert dataset_as_of_mode({"dataset": {"as_of_mode": "exploratory"}}) == "exploratory"
    with pytest.raises(ValueError, match="Conflicting"):
        dataset_as_of_mode({"dataset": {"as_of_mode": "strict", "data_mode": "historical"}})
    with pytest.raises(ValueError, match="Unsupported"):
        dataset_as_of_mode({"dataset": {"data_mode": "history"}})
