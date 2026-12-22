"""Evaluate a saved run with pre-deadline odds and confirmed payouts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.backtesting.simulator import BacktestResult, run_backtest
from boatrace_predictor.config import Settings
from boatrace_predictor.datasets.modes import data_mode_name
from boatrace_predictor.experiment_config import dataset_as_of_mode, load_experiment_config
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability
from boatrace_predictor.pipelines.build_dataset import check_processed_mode, run_build_dataset
from boatrace_predictor.repositories.odds import OddsRepository
from boatrace_predictor.training.artifacts import load_json, run_directory
from boatrace_predictor.training.trainer import load_finish_order_models, select_split_frames


@dataclass(frozen=True)
class BacktestPipelineResult:
    experiment: str
    run_id: str
    run_dir: Path
    metrics: dict[str, object]
    race_count: int
    bet_count: int


def odds_metrics(result: BacktestResult) -> dict[str, object]:
    """Odds-based return metrics, separate from probability accuracy."""
    return {
        "race_count": int(result.bets.height) + result.skipped_no_odds + result.skipped_no_ticket,
        "bet_count": int(result.bets.height),
        "skipped_no_odds": result.skipped_no_odds,
        "skipped_no_ticket": result.skipped_no_ticket,
        "stake": result.stake,
        "returned": result.returned,
        "return_rate": result.return_rate,
        "max_drawdown": result.max_drawdown,
        "refunds": result.refunds,
    }


def score_predictions_with_odds(
    engine: Engine,
    predictions: dict[int, list[TrifectaProbability]],
    races: pl.DataFrame,
) -> BacktestResult:
    """Score saved-run probabilities with odds available by prediction time."""
    race_ids = sorted(predictions)
    repo = OddsRepository(engine)
    odds = repo.fetch_odds(race_ids)
    payouts = repo.fetch_payouts(race_ids)
    refunds = repo.fetch_refunds(race_ids)
    fetch_ids = (
        sorted({int(v) for v in odds["fetch_id"].to_list() if v is not None})
        if odds.height
        else []
    )
    fetches = repo.fetch_fetches(fetch_ids)
    if races.height and {"race_id", "prediction_at_utc"} <= set(races.columns):
        times = races.filter(pl.col("race_id").is_in(race_ids)).select(
            "race_id",
            "prediction_at_utc",
        )
    else:
        times = pl.DataFrame(schema={"race_id": pl.Int64, "prediction_at_utc": pl.Datetime})
    return run_backtest(predictions, odds, fetches, times, payouts, refunds)


def write_backtest_csv(result: BacktestResult, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    result.bets.write_csv(path)
    return path


def attach_odds_evaluation(
    engine: Engine,
    run_dir: Path,
    predictions: dict[int, list[TrifectaProbability]],
    races: pl.DataFrame,
    metrics: dict[str, object],
) -> dict[str, object]:
    """Add odds metrics without mixing them into accuracy scores."""
    result = score_predictions_with_odds(engine, predictions, races)
    metrics["odds"] = odds_metrics(result)
    write_backtest_csv(result, run_dir / "reports" / "backtest.csv")
    return metrics


def _labels_from_races(races: pl.DataFrame) -> dict[int, tuple[int, int, int]]:
    labels: dict[int, tuple[int, int, int]] = {}
    if races.height == 0:
        return labels
    for row in races.iter_rows(named=True):
        if row.get("first_place") is None or row.get("second_place") is None:
            continue
        if row.get("third_place") is None:
            continue
        labels[int(row["race_id"])] = (
            int(row["first_place"]),
            int(row["second_place"]),
            int(row["third_place"]),
        )
    return labels


def _predict_races(
    predictor: TrifectaPredictor,
    features: pl.DataFrame,
    race_ids: list[int],
) -> dict[int, list[TrifectaProbability]]:
    predictions: dict[int, list[TrifectaProbability]] = {}
    for race_id in race_ids:
        race = features.filter(pl.col("race_id") == race_id).sort("entry_number")
        if race.height != 6:
            continue
        predictions[race_id] = predictor.predict_race(race)
    return predictions


def run_backtest_pipeline(
    engine: Engine,
    experiment: str,
    run_id: str,
    *,
    artifact_dir: Path | None = None,
    config_path: Path | None = None,
    split: str = "test",
    as_of_mode: str | None = None,
    dataset_dir: Path | None = None,
) -> BacktestPipelineResult:
    settings = Settings()
    root = Path(artifact_dir) if artifact_dir is not None else Path(settings.artifact_dir)
    run_dir = run_directory(root, experiment, run_id)
    if not run_dir.exists():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    metadata = load_json(run_dir / "metadata.json")
    models = load_finish_order_models(run_dir / "models")
    predictor = TrifectaPredictor(models)

    resolved = config_path or Path(f"configs/experiments/{experiment}.yaml")
    if dataset_dir is not None:
        config = load_experiment_config(resolved) if config_path or resolved.exists() else {}
        mode = dataset_as_of_mode(config, as_of_mode)
        entries = pl.read_parquet(dataset_dir / "entries.parquet")
        check_processed_mode(entries, mode)
        races = pl.read_parquet(dataset_dir / "races.parquet")
        features = pl.read_parquet(dataset_dir / "features.parquet")
    else:
        built = run_build_dataset(engine, resolved, as_of_mode=as_of_mode)
        mode = built.as_of_mode
        entries = built.entries
        races = built.races
        features = built.features

    split_races = races.filter(pl.col("split") == split) if "split" in races.columns else races
    _split_entries, split_features = select_split_frames(entries, features, split)
    labels = _labels_from_races(split_races)
    predictable_ids = []
    if split_races.height:
        predictable_ids = [
            int(v)
            for v in split_races.filter(pl.col("is_predictable"))["race_id"].to_list()
            if int(v) in labels
        ]
    predictions = _predict_races(predictor, split_features, predictable_ids)
    labeled_predictions = {
        race_id: rows for race_id, rows in predictions.items() if race_id in labels
    }
    if not labeled_predictions:
        raise ValueError("no overlapping race IDs to evaluate")

    result = score_predictions_with_odds(engine, labeled_predictions, split_races)
    metrics = odds_metrics(result)
    metrics["split"] = split
    metrics["run_id"] = run_id
    metrics["experiment"] = experiment
    metrics["training_as_of_mode"] = metadata.get("as_of_mode")
    metrics["as_of_mode"] = mode
    metrics["data_mode"] = data_mode_name(mode)
    write_backtest_csv(result, run_dir / "reports" / "backtest.csv")
    (run_dir / "odds_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return BacktestPipelineResult(
        experiment=experiment,
        run_id=run_id,
        run_dir=run_dir,
        metrics=metrics,
        race_count=int(metrics["race_count"]),
        bet_count=int(metrics["bet_count"]),
    )
