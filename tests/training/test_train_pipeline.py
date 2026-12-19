"""Train pipeline tests on synthetic labeled fixtures. Not real-data accuracy."""

from pathlib import Path

import polars as pl
import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.training.trainer import select_split_frames, train_finish_order_models
from tests.fixtures.sample_tables import (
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


def test_train_uses_only_train_split_and_writes_run_artifacts(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    config_path = _write_fast_configs(tmp_path)
    result = run_train(
        engine,
        config_path,
        artifact_dir=tmp_path / "artifacts",
        run_id="20261220_010000",
    )
    assert result.run_id == "20261220_010000"
    run_dir = result.run_dir
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metadata.json").exists()
    assert (run_dir / "features.json").exists()
    assert (run_dir / "models" / "first_place.txt").exists()
    metadata = (run_dir / "metadata.json").read_text(encoding="utf-8")
    assert '"run_id": "20261220_010000"' in metadata
    assert "secret" not in (run_dir / "config.yaml").read_text(encoding="utf-8")
    built = run_build_dataset(engine, config_path)
    train_entries, _ = select_split_frames(built.entries, built.features, "train")
    test_entries, _ = select_split_frames(built.entries, built.features, "test")
    assert train_entries.height == result.train_rows
    assert set(train_entries["split"].unique().to_list()) == {"train"}
    assert test_entries.height > 0
    features_payload = (run_dir / "features.json").read_text(encoding="utf-8")
    assert "feature_columns" in features_payload
    assert "dtypes" in features_payload


def test_train_refuses_when_train_split_has_no_labeled_rows(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    config_path = _write_fast_configs(tmp_path)
    experiment = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment["dataset"]["train"] = {"start_date": "2020-01-01", "end_date": "2020-12-31"}
    config_path.write_text(yaml.safe_dump(experiment, allow_unicode=True), encoding="utf-8")
    try:
        run_train(engine, config_path, artifact_dir=tmp_path / "artifacts", run_id="empty_train")
    except ValueError as exc:
        assert "no trainable labeled rows" in str(exc)
        return
    raise AssertionError("expected train to refuse an empty train split")


def test_train_refuses_empty_database(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(
        engine,
        {name: frame.head(0) for name, frame in sample_tables().items()},
    )
    config_path = _write_fast_configs(tmp_path)
    try:
        run_train(engine, config_path, artifact_dir=tmp_path / "empty", run_id="empty_db")
    except ValueError as exc:
        assert "no trainable labeled rows" in str(exc)
        return
    raise AssertionError("expected empty database to produce no trainable rows")


def test_validation_early_stopping_accepts_eval_frames() -> None:
    entries_rows = []
    feature_rows = []
    for race_id in range(1, 25):
        split = "train" if race_id <= 18 else "validation"
        winner = (race_id % 6) + 1
        order = [winner] + [boat for boat in range(1, 7) if boat != winner]
        place = {boat: idx + 1 for idx, boat in enumerate(order)}
        for boat in range(1, 7):
            entries_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": boat,
                    "finish_place": place[boat],
                    "first_place": order[0],
                    "second_place": order[1],
                    "is_trainable": True,
                    "split": split,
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
    entries = pl.DataFrame(entries_rows)
    features = pl.DataFrame(feature_rows)
    params = {
        "objective": "binary",
        "learning_rate": 0.1,
        "num_leaves": 8,
        "min_child_samples": 1,
        "n_estimators": 30,
        "early_stopping_rounds": 3,
        "metric": "binary_logloss",
        "verbosity": -1,
    }
    train_entries, train_features = select_split_frames(entries, features, "train")
    val_entries, val_features = select_split_frames(entries, features, "validation")
    models = train_finish_order_models(
        train_entries,
        train_features,
        ["entry_number", "national_win_rate", "exhibition_time_sec"],
        params,
        seed=42,
        validation_entries=val_entries,
        validation_features=val_features,
    )
    assert models.feature_columns[0] == "entry_number"


def test_train_cli_emits_run_id(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, trainable_split_tables())
    monkeypatch.setattr("boatrace_predictor.cli.create_readonly_engine", lambda _settings: engine)
    config_path = _write_fast_configs(tmp_path)
    result = runner.invoke(
        app,
        ["train", "--config", str(config_path), "--artifact-dir", str(tmp_path / "cli-artifacts")],
    )
    assert result.exit_code == 0, result.stdout
    assert "run_id=" in result.stdout
