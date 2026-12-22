"""Saved-run evaluation with fixture odds. Not a real return rate."""

from datetime import datetime
from pathlib import Path

import polars as pl
import yaml
from sqlalchemy import create_engine
from typer.testing import CliRunner

from boatrace_predictor.cli import app
from boatrace_predictor.pipelines.backtest import run_backtest_pipeline
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import run_train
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


def _odds_tables() -> dict[str, pl.DataFrame]:
    """Test-split races 426-429. Prediction time is 03:25 UTC on 2026-02-01."""
    tables = trainable_split_tables()
    fetches = tables["source_fetches"].vstack(
        pl.DataFrame(
            {
                "id": [50, 51, 52],
                "source_kind": ["odds3t", "odds3t", "odds3t"],
                "fetched_at_utc": [
                    datetime(2026, 2, 1, 3, 20, 0),
                    datetime(2026, 2, 1, 3, 40, 0),
                    datetime(2026, 2, 1, 3, 20, 0),
                ],
                "available_at_utc": [
                    datetime(2026, 2, 1, 3, 20, 0),
                    datetime(2026, 2, 1, 3, 40, 0),
                    datetime(2026, 2, 1, 3, 20, 0),
                ],
            }
        )
    )
    snapshots = pl.DataFrame(
        {
            "race_id": [426, 426, 427, 428, 429],
            "fetch_id": [50, 51, 51, 52, 50],
            "source_updated_at_utc": [None, None, None, None, None],
            "is_closing": [0, 0, 0, 1, 0],
            "page_kind": ["odds3t"] * 5,
            "scheduled_at_utc": [None, None, None, None, None],
            "deadline_at_utc": [None, None, None, None, None],
        }
    )
    odds_rows = []
    for race_id, fetch_id, price in (
        (426, 50, 18.0),
        (426, 51, 4.0),
        (427, 51, 20.0),
        (428, 52, 15.0),
        (429, 50, 16.0),
    ):
        for first in range(1, 7):
            for second in range(1, 7):
                if second == first:
                    continue
                for third in range(1, 7):
                    if third in (first, second):
                        continue
                    odds_rows.append(
                        {
                            "race_id": race_id,
                            "fetch_id": fetch_id,
                            "first_entry": first,
                            "second_entry": second,
                            "third_entry": third,
                            "odds": price,
                            "raw_odds": str(price),
                        }
                    )
    tables["source_fetches"] = fetches
    tables["odds_snapshots"] = snapshots
    tables["trifecta_odds"] = pl.DataFrame(odds_rows)
    tables["payouts"] = pl.DataFrame(
        {
            "race_id": [426, 427, 428, 429],
            "fetch_id": [40, 40, 40, 40],
            "bet_type": ["trifecta", "trifecta", "trifecta", "trifecta"],
            "item_index": [0, 0, 0, 0],
            "combination": ["1-2-3", "2-1-3", "3-1-2", "4-1-2"],
            "amount_yen": [1800, 2100, 900, 1600],
            "label": [None, None, None, None],
            "popularity": [1, 1, 1, 1],
        }
    )
    return tables


def test_evaluate_reports_odds_metrics_separately(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _odds_tables())
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    trained = run_train(engine, config_path, artifact_dir=artifact_dir, run_id="odds_eval")
    result = run_evaluate(
        engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=artifact_dir,
        config_path=config_path,
        split="test",
    )
    assert "log_loss" in result.metrics
    payouts = result.metrics["payouts"]
    odds = result.metrics["odds"]
    assert payouts["evaluation"] == "confirmed_payout_settlement"
    assert payouts["uses_pre_deadline_odds"] is False
    assert payouts["bet_count"] == 4
    assert payouts["skipped_no_payout"] == 0
    assert "return_rate" not in {key for key in result.metrics if key not in {"odds", "payouts"}}
    assert odds["race_count"] == 4
    assert odds["skipped_no_odds"] >= 2
    assert (trained.run_dir / "reports" / "payouts.csv").exists()
    payout_bets = pl.read_csv(trained.run_dir / "reports" / "payouts.csv")
    assert "odds" not in payout_bets.columns
    assert payout_bets.height == 4
    assert (trained.run_dir / "reports" / "backtest.csv").exists()
    bets = pl.read_csv(trained.run_dir / "reports" / "backtest.csv")
    if bets.height:
        assert 4.0 not in bets["odds"].to_list()
        assert set(bets["race_id"].to_list()) <= {426, 429}


def test_confirmed_payouts_without_odds_still_settle_return(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = _odds_tables()
    tables["odds_snapshots"] = tables["odds_snapshots"].head(0)
    tables["trifecta_odds"] = tables["trifecta_odds"].head(0)
    write_tables_to_sqlite(engine, tables)
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    trained = run_train(engine, config_path, artifact_dir=artifact_dir, run_id="payouts_only")
    result = run_evaluate(
        engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=artifact_dir,
        config_path=config_path,
        split="test",
    )
    payouts = result.metrics["payouts"]
    odds = result.metrics["odds"]
    assert payouts["evaluation"] == "confirmed_payout_settlement"
    assert payouts["uses_pre_deadline_odds"] is False
    assert payouts["bet_count"] == 4
    assert payouts["skipped_no_payout"] == 0
    assert odds["bet_count"] == 0
    assert odds["skipped_no_odds"] == 4
    assert "log_loss" in result.metrics
    payout_bets = pl.read_csv(trained.run_dir / "reports" / "payouts.csv")
    assert "odds" not in payout_bets.columns


def test_later_odds_do_not_fill_missing_pre_deadline_prices(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    tables = _odds_tables()
    tables["odds_snapshots"] = tables["odds_snapshots"].filter(pl.col("fetch_id") == 51)
    tables["trifecta_odds"] = tables["trifecta_odds"].filter(pl.col("fetch_id") == 51)
    write_tables_to_sqlite(engine, tables)
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "artifacts"
    trained = run_train(engine, config_path, artifact_dir=artifact_dir, run_id="late_odds")
    result = run_backtest_pipeline(
        engine,
        trained.experiment,
        trained.run_id,
        artifact_dir=artifact_dir,
        config_path=config_path,
        split="test",
    )
    assert result.metrics["payouts"]["bet_count"] == 4
    assert result.metrics["odds"]["bet_count"] == 0
    assert result.metrics["odds"]["skipped_no_odds"] == 4


def test_backtest_cli(tmp_path: Path, monkeypatch) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, _odds_tables())
    monkeypatch.setattr("boatrace_predictor.cli.open_readonly_engine", lambda _settings: engine)
    config_path = _write_fast_configs(tmp_path)
    artifact_dir = tmp_path / "cli-artifacts"
    trained = run_train(engine, config_path, artifact_dir=artifact_dir, run_id="cli_backtest")
    result = runner.invoke(
        app,
        [
            "backtest",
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
    assert "payout_evaluation=confirmed_payout_settlement" in result.stdout
    assert "payout_return_rate=" in result.stdout
