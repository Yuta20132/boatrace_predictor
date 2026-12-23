"""Predict one race from a saved run without using finish labels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings
from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import normalize_as_of_mode
from boatrace_predictor.experiment_config import load_experiment_config, parse_period
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.registry import uses_result_history
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability
from boatrace_predictor.repositories.history import with_prior_history
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from boatrace_predictor.training.artifacts import load_json, run_directory
from boatrace_predictor.training.start_timing import SCORE, score_start_timing
from boatrace_predictor.training.trainer import load_finish_order_models


@dataclass(frozen=True)
class PredictPipelineResult:
    race_id: int
    run_id: str
    as_of_mode: str
    evaluation_kind: str | None
    prediction_at_utc: object
    probabilities: list[TrifectaProbability]
    output_path: Path | None


def run_predict(
    engine: Engine,
    experiment: str,
    run_id: str,
    *,
    stadium: int,
    race_date: date,
    race_number: int,
    artifact_dir: Path | None = None,
    config_path: Path | None = None,
    as_of_mode: str | None = None,
    output_dir: Path | None = None,
) -> PredictPipelineResult:
    settings = Settings()
    root = Path(artifact_dir) if artifact_dir is not None else Path(settings.artifact_dir)
    run_dir = run_directory(root, experiment, run_id)
    if not (run_dir / "models").exists():
        raise FileNotFoundError(f"saved models not found for run {run_id}")
    schema = load_json(run_dir / "features.json")
    feature_columns = list(schema["feature_columns"])
    models = load_finish_order_models(run_dir / "models")
    if models.feature_columns != feature_columns:
        raise ValueError("saved feature schema does not match model feature columns")

    resolved = config_path or Path(f"configs/experiments/{experiment}.yaml")
    config = load_experiment_config(resolved)
    # Historical training alone must never enable late observations for inference.
    mode = normalize_as_of_mode(as_of_mode)
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[stadium],
        start_date=race_date,
        end_date=race_date,
    )
    built = build_race_dataset(
        tables,
        stadium_numbers=[stadium],
        prediction_minutes_before_deadline=int(
            config["dataset"]["prediction_minutes_before_deadline"]
        ),
        include_labels=False,
        as_of_mode=mode,
        result_history=uses_result_history(config["features"]),
    )
    races = built.races.filter(pl.col("race_number") == race_number)
    if races.height == 0:
        raise ValueError(f"race not found stadium={stadium} date={race_date} race={race_number}")
    race = races.row(0, named=True)
    if not bool(race["is_predictable"]):
        raise ValueError(f"race is not predictable: {race.get('exclusion_reason')}")
    race_id = int(race["race_id"])
    entries = built.entries.filter(pl.col("race_id") == race_id)
    flags = {name: bool(value) for name, value in config["features"].items()}
    if uses_result_history(flags):
        tables = with_prior_history(
            engine, tables, race_date, parse_period(config["dataset"]["train"])[0], [stadium]
        )
    features = build_features(entries, flags, tables=tables)
    frame = features.frame
    if SCORE in feature_columns:
        frame = score_start_timing(frame, run_dir / "models", race_date)
    if frame.columns != ["race_id", *feature_columns]:
        raise ValueError("inference feature columns do not match the saved training schema")
    predicted = TrifectaPredictor(models).predict_race(frame.sort("entry_number"))

    output_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{race_id}_{run_id}.parquet"
        pl.DataFrame(
            {
                "race_id": [race_id] * len(predicted),
                "prediction_at_utc": [race.get("prediction_at_utc")] * len(predicted),
                "run_id": [run_id] * len(predicted),
                "first": [row.first for row in predicted],
                "second": [row.second for row in predicted],
                "third": [row.third for row in predicted],
                "probability": [row.probability for row in predicted],
                "as_of_mode": [mode] * len(predicted),
                "evaluation_kind": [race.get("evaluation_kind")] * len(predicted),
            }
        ).write_parquet(output_path)

    return PredictPipelineResult(
        race_id=race_id,
        run_id=run_id,
        as_of_mode=mode,
        evaluation_kind=(
            None if race.get("evaluation_kind") is None else str(race["evaluation_kind"])
        ),
        prediction_at_utc=race.get("prediction_at_utc"),
        probabilities=predicted,
        output_path=output_path,
    )
