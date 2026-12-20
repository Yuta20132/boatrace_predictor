"""CLI dataset command against SQLite fixtures. No live MySQL."""

from datetime import date
from pathlib import Path

from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from tests.fixtures.sample_tables import (
    empty_collector_tables,
    sample_tables,
    write_tables_to_sqlite,
)

runner = CliRunner()
CONFIG = Path("configs/experiments/v001_baseline.yaml")


def test_dataset_cli_help_lists_date_range() -> None:
    result = runner.invoke(app, ["dataset", "--help"])
    assert result.exit_code == 0
    assert "--start-date" in result.stdout
    assert "--no-labels" in result.stdout


def test_dataset_cli_builds_fixture_window(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    monkeypatch.setattr("boatrace_predictor.cli.create_readonly_engine", lambda _settings: engine)
    output_dir = tmp_path / "cli-dataset"
    result = runner.invoke(
        app,
        [
            "dataset",
            "--config",
            str(CONFIG),
            "--output-dir",
            str(output_dir),
            "--start-date",
            date(2024, 6, 1).isoformat(),
            "--end-date",
            date(2024, 6, 1).isoformat(),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert "races=2" in result.stdout
    assert (output_dir / "features.parquet").exists()


def test_dataset_cli_empty_tables_return_zero_races(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, empty_collector_tables())
    monkeypatch.setattr("boatrace_predictor.cli.create_readonly_engine", lambda _settings: engine)
    result = runner.invoke(
        app,
        ["dataset", "--config", str(CONFIG), "--output-dir", str(tmp_path / "empty-cli")],
    )
    assert result.exit_code == 0, result.stdout
    assert "races=0" in result.stdout
