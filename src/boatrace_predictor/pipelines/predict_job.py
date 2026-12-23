"""Scheduled predict-job skeleton. Fixture-tested; not live mini-PC inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import normalize_as_of_mode
from boatrace_predictor.experiment_config import load_experiment_config, parse_period
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.registry import uses_result_history
from boatrace_predictor.inference.clock import Clock, naive_utc, utc_now
from boatrace_predictor.inference.fetch_ids import collect_race_fetch_ids
from boatrace_predictor.inference.predictor import TrifectaPredictor
from boatrace_predictor.inference.provenance import (
    PredictionProvenance,
    isoformat_utc,
    prediction_frame,
    write_job_record,
)
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability
from boatrace_predictor.repositories.history import with_prior_history
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from boatrace_predictor.training.start_timing import SCORE, score_start_timing
from boatrace_predictor.training.trainer import load_finish_order_models

MODEL_FILES = ("first_place.txt", "second_place.txt", "third_place.txt", "features.json")


@dataclass(frozen=True)
class PredictJobResult:
    status: str
    failure_reason: str | None
    delayed: bool
    missed_deadline: bool
    provenance: PredictionProvenance
    probabilities: list[TrifectaProbability]
    output_dir: Path | None


def _load_tables(
    *,
    engine: Engine | None,
    tables: dict[str, pl.DataFrame] | None,
    stadium: int,
    race_date: date,
) -> dict[str, pl.DataFrame]:
    if tables is not None:
        return tables
    if engine is None:
        raise ValueError("predict job needs collector tables or a read-only engine")
    return SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=[stadium],
        start_date=race_date,
        end_date=race_date,
    )


def model_files_present(model_dir: Path) -> bool:
    return all((model_dir / name).exists() for name in MODEL_FILES)


def _as_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return naive_utc(value)
    return None


def _base_provenance(
    *,
    stadium: int,
    race_date: date,
    race_number: int,
    model_run: str,
    as_of_mode: str,
    started: datetime,
    finished: datetime,
    status: str,
    failure_reason: str | None,
    race_id: int | None = None,
    prediction_at: datetime | None = None,
    closed_at: datetime | None = None,
    fetch_ids: list[int] | None = None,
    feature_schema: list[str] | None = None,
    evaluation_kind: str | None = None,
    delayed: bool = False,
    missed_deadline: bool = False,
) -> PredictionProvenance:
    latency = max((finished - started).total_seconds(), 0.0)
    return PredictionProvenance(
        race_id=race_id,
        stadium_number=stadium,
        race_date=race_date.isoformat(),
        race_number=race_number,
        prediction_at_utc=isoformat_utc(prediction_at),
        closed_at_utc=isoformat_utc(closed_at),
        started_at_utc=isoformat_utc(started) or "",
        finished_at_utc=isoformat_utc(finished) or "",
        latency_seconds=latency,
        fetch_ids=list(fetch_ids or []),
        model_run=model_run,
        feature_schema=list(feature_schema or []),
        as_of_mode=as_of_mode,
        evaluation_kind=evaluation_kind,
        delayed=delayed,
        missed_deadline=missed_deadline,
        status=status,
        failure_reason=failure_reason,
    )


def _write_outputs(
    output_dir: Path | None,
    provenance: PredictionProvenance,
    predictions: pl.DataFrame | None,
) -> None:
    if output_dir is None:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    write_job_record(output_dir / "job.json", provenance)
    if predictions is not None:
        predictions.write_parquet(output_dir / "predictions.parquet")


def run_predict_job(
    *,
    stadium: int,
    race_date: date,
    race_number: int,
    model_dir: Path,
    engine: Engine | None = None,
    tables: dict[str, pl.DataFrame] | None = None,
    config_path: Path | None = None,
    as_of_mode: str | None = None,
    output_dir: Path | None = None,
    clock: Clock | None = None,
    timeout_seconds: float | None = None,
    model_run: str | None = None,
) -> PredictJobResult:
    """Predict one race from available rows and record provenance.

    Strict as-of remains the default. Exploratory mode must be requested.
    This skeleton detects missing models, missing inputs, delay, and timeout.
    It does not claim a live mini-PC prediction.
    """
    now = clock or utc_now
    started = naive_utc(now())
    mode = normalize_as_of_mode(as_of_mode)
    run_name = model_run or model_dir.name
    config = load_experiment_config(config_path or Path("configs/experiments/v001_baseline.yaml"))
    minutes = int(config["dataset"]["prediction_minutes_before_deadline"])
    flags = config["features"]

    def finish(
        *,
        status: str,
        failure_reason: str | None,
        race_id: int | None = None,
        prediction_at: datetime | None = None,
        closed_at: datetime | None = None,
        fetch_ids: list[int] | None = None,
        feature_schema: list[str] | None = None,
        evaluation_kind: str | None = None,
        delayed: bool = False,
        missed_deadline: bool = False,
        probabilities: list[TrifectaProbability] | None = None,
        predictions: pl.DataFrame | None = None,
    ) -> PredictJobResult:
        finished = naive_utc(now())
        elapsed = (finished - started).total_seconds()
        if timeout_seconds is not None and elapsed > timeout_seconds:
            status = "failed"
            failure_reason = "timeout"
            probabilities = []
            predictions = None
        provenance = _base_provenance(
            stadium=stadium,
            race_date=race_date,
            race_number=race_number,
            model_run=run_name,
            as_of_mode=mode,
            started=started,
            finished=finished,
            status=status,
            failure_reason=failure_reason,
            race_id=race_id,
            prediction_at=prediction_at,
            closed_at=closed_at,
            fetch_ids=fetch_ids,
            feature_schema=feature_schema,
            evaluation_kind=evaluation_kind,
            delayed=delayed,
            missed_deadline=missed_deadline,
        )
        _write_outputs(output_dir, provenance, predictions)
        return PredictJobResult(
            status=status,
            failure_reason=failure_reason,
            delayed=delayed,
            missed_deadline=missed_deadline,
            provenance=provenance,
            probabilities=list(probabilities or []),
            output_dir=output_dir,
        )

    if not model_files_present(model_dir):
        return finish(status="failed", failure_reason="missing_model")

    try:
        models = load_finish_order_models(model_dir)
    except (OSError, ValueError, json.JSONDecodeError):
        return finish(status="failed", failure_reason="missing_model")

    loaded_tables = _load_tables(engine=engine, tables=tables, stadium=stadium, race_date=race_date)
    races = loaded_tables.get("races", pl.DataFrame())
    if races.height == 0:
        return finish(status="failed", failure_reason="missing_race")

    race_match = races.filter(
        (pl.col("stadium_number") == stadium)
        & (pl.col("race_date") == race_date)
        & (pl.col("race_number") == race_number)
    )
    if race_match.height == 0:
        return finish(status="failed", failure_reason="missing_race")
    race_id = int(race_match["id"][0] if "id" in race_match.columns else race_match["race_id"][0])

    built = build_race_dataset(
        loaded_tables,
        stadium_numbers=[stadium],
        prediction_minutes_before_deadline=minutes,
        include_labels=False,
        as_of_mode=mode,
        result_history=uses_result_history(config["features"]),
    )
    race_rows = built.races.filter(pl.col("race_id") == race_id)
    if race_rows.height == 0:
        return finish(status="failed", failure_reason="missing_race", race_id=race_id)

    race_info = race_rows.row(0, named=True)
    prediction_at = _as_datetime(race_info.get("prediction_at_utc"))
    closed_at = _as_datetime(race_info.get("closed_at_utc"))
    evaluation_kind = race_info.get("evaluation_kind")
    fetch_ids = collect_race_fetch_ids(
        loaded_tables,
        race_id,
        prediction_minutes_before_deadline=minutes,
        as_of_mode=mode,
    )
    delayed = prediction_at is not None and started > prediction_at
    missed_deadline = closed_at is not None and started > closed_at

    if prediction_at is None:
        return finish(
            status="failed",
            failure_reason="missing_deadline",
            race_id=race_id,
            fetch_ids=fetch_ids,
            evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
            delayed=delayed,
            missed_deadline=missed_deadline,
        )

    if not bool(race_info.get("is_predictable")):
        reason = str(race_info.get("exclusion_reason") or "missing_inputs")
        return finish(
            status="failed",
            failure_reason=reason,
            race_id=race_id,
            prediction_at=prediction_at,
            closed_at=closed_at,
            fetch_ids=fetch_ids,
            evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
            delayed=delayed,
            missed_deadline=missed_deadline,
        )

    if uses_result_history(flags) and tables is None:
        loaded_tables = with_prior_history(
            engine, loaded_tables, race_date, parse_period(config["dataset"]["train"])[0], [stadium]
        )
    feature_result = build_features(
        built.entries.filter(pl.col("race_id") == race_id),
        flags,
        tables=loaded_tables,
    )
    frame = feature_result.frame
    if SCORE in models.feature_columns:
        try:
            frame = score_start_timing(frame, model_dir, race_date)
        except (OSError, ValueError):
            return finish(
                status="failed",
                failure_reason="invalid_start_timing_model",
                race_id=race_id,
                prediction_at=prediction_at,
                closed_at=closed_at,
                fetch_ids=fetch_ids,
                evaluation_kind=evaluation_kind,
                delayed=delayed,
                missed_deadline=missed_deadline,
            )
    if frame.columns != ["race_id", *models.feature_columns]:
        return finish(
            status="failed",
            failure_reason="schema_mismatch",
            race_id=race_id,
            prediction_at=prediction_at,
            closed_at=closed_at,
            fetch_ids=fetch_ids,
            feature_schema=list(models.feature_columns),
            evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
            delayed=delayed,
            missed_deadline=missed_deadline,
        )

    if frame.height != 6:
        return finish(
            status="failed",
            failure_reason="missing_inputs",
            race_id=race_id,
            prediction_at=prediction_at,
            closed_at=closed_at,
            fetch_ids=fetch_ids,
            feature_schema=list(models.feature_columns),
            evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
            delayed=delayed,
            missed_deadline=missed_deadline,
        )

    probabilities = TrifectaPredictor(models).predict_race(frame)
    finished_probe = naive_utc(now())
    missed_deadline = closed_at is not None and finished_probe >= closed_at
    predictions = prediction_frame(
        race_id=race_id,
        prediction_at_utc=prediction_at,
        run_id=run_name,
        rows=probabilities,
        as_of_mode=mode,
        evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
    )
    return finish(
        status="ok",
        failure_reason=None,
        race_id=race_id,
        prediction_at=prediction_at,
        closed_at=closed_at,
        fetch_ids=fetch_ids,
        feature_schema=list(models.feature_columns),
        evaluation_kind=str(evaluation_kind) if evaluation_kind else None,
        delayed=delayed,
        missed_deadline=missed_deadline,
        probabilities=probabilities,
        predictions=predictions,
    )


def races_due_for_prediction(
    tables: dict[str, pl.DataFrame],
    now: datetime,
    *,
    stadium_numbers: list[int],
    prediction_minutes_before_deadline: int = 5,
    as_of_mode: str | None = None,
) -> pl.DataFrame:
    """Return predictable races whose prediction time has arrived and deadline has not."""
    mode = normalize_as_of_mode(as_of_mode)
    current = naive_utc(now)
    built = build_race_dataset(
        tables,
        stadium_numbers=stadium_numbers,
        prediction_minutes_before_deadline=prediction_minutes_before_deadline,
        include_labels=False,
        as_of_mode=mode,
    )
    if built.races.height == 0:
        return built.races
    return built.races.filter(
        pl.col("is_predictable")
        & pl.col("prediction_at_utc").is_not_null()
        & pl.col("closed_at_utc").is_not_null()
        & (pl.col("prediction_at_utc") <= current)
        & (pl.col("closed_at_utc") > current)
    )
