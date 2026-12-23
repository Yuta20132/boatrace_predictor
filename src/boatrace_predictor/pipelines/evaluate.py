"""Evaluate a saved run on labeled races and write metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings
from boatrace_predictor.datasets.modes import data_mode_name
from boatrace_predictor.evaluation.metrics import evaluate_races, group_metric_by_key
from boatrace_predictor.experiment_config import dataset_as_of_mode, load_experiment_config
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability
from boatrace_predictor.pipelines.backtest import attach_return_evaluation
from boatrace_predictor.pipelines.build_dataset import check_processed_mode, run_build_dataset
from boatrace_predictor.training.artifacts import load_json, run_directory
from boatrace_predictor.training.start_timing import SCORE, score_start_timing
from boatrace_predictor.training.trainer import load_finish_order_models, select_split_frames


@dataclass(frozen=True)
class EvaluatePipelineResult:
    experiment: str
    run_id: str
    run_dir: Path
    metrics: dict[str, object]
    race_count: int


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


def _prediction_rows(
    predictions: dict[int, list[TrifectaProbability]],
    races: pl.DataFrame,
    run_id: str,
) -> pl.DataFrame:
    times = {}
    kinds = {}
    if races.height:
        for row in races.iter_rows(named=True):
            times[int(row["race_id"])] = row.get("prediction_at_utc")
            kinds[int(row["race_id"])] = row.get("evaluation_kind")
    rows = []
    for race_id, combos in predictions.items():
        for combo in combos:
            rows.append(
                {
                    "race_id": race_id,
                    "prediction_at_utc": times.get(race_id),
                    "run_id": run_id,
                    "first": combo.first,
                    "second": combo.second,
                    "third": combo.third,
                    "probability": combo.probability,
                    "evaluation_kind": kinds.get(race_id),
                }
            )
    schema = {
        "race_id": pl.Int64,
        "prediction_at_utc": pl.Datetime,
        "run_id": pl.String,
        "first": pl.Int64,
        "second": pl.Int64,
        "third": pl.Int64,
        "probability": pl.Float64,
        "evaluation_kind": pl.String,
    }
    return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)


def run_evaluate(
    engine: Engine,
    experiment: str,
    run_id: str,
    *,
    artifact_dir: Path | None = None,
    config_path: Path | None = None,
    split: str = "test",
    as_of_mode: str | None = None,
    dataset_dir: Path | None = None,
) -> EvaluatePipelineResult:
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
    if SCORE in models.feature_columns and split_features.height:
        split_features = score_start_timing(
            split_features, run_dir / "models", split_races["race_date"].min()
        )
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
    metrics: dict[str, object] = dict(evaluate_races(labeled_predictions, labels))
    stadium_keys = {}
    month_keys = {}
    if split_races.height:
        for row in split_races.iter_rows(named=True):
            race_id = int(row["race_id"])
            if race_id not in labeled_predictions:
                continue
            stadium_keys[race_id] = str(row.get("stadium_number"))
            race_date = row.get("race_date")
            month_keys[race_id] = str(race_date)[:7] if race_date is not None else "unknown"
    metrics["by_stadium"] = group_metric_by_key(labeled_predictions, labels, stadium_keys)
    metrics["by_month"] = group_metric_by_key(labeled_predictions, labels, month_keys)
    metrics["split"] = split
    metrics["run_id"] = run_id
    metrics["experiment"] = experiment
    metrics["training_as_of_mode"] = metadata.get("as_of_mode")
    metrics["as_of_mode"] = mode
    metrics["data_mode"] = data_mode_name(mode)
    if split_races.height and "evaluation_kind" in split_races.columns:
        counts: dict[str, int] = {}
        for kind in split_races["evaluation_kind"].to_list():
            if kind is None:
                continue
            counts[str(kind)] = counts.get(str(kind), 0) + 1
        metrics["evaluation_counts"] = counts
    attach_return_evaluation(engine, run_dir, labeled_predictions, split_races, metrics)

    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    prediction_dir = run_dir / "predictions"
    prediction_dir.mkdir(exist_ok=True)
    _prediction_rows(labeled_predictions, split_races, run_id).write_parquet(
        prediction_dir / f"{split}.parquet"
    )
    return EvaluatePipelineResult(
        experiment=experiment,
        run_id=run_id,
        run_dir=run_dir,
        metrics=metrics,
        race_count=int(metrics["race_count"]),
    )
