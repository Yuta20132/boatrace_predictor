"""Predict-job skeleton tests on synthetic fixtures. Not live inference."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import EVALUATION_EXPLORATORY
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.schema import selected_feature_columns
from boatrace_predictor.models.finish_order.trifecta import validate_trifecta_probs
from boatrace_predictor.pipelines.predict_job import races_due_for_prediction, run_predict_job
from boatrace_predictor.training.trainer import save_finish_order_models, train_finish_order_models
from tests.fixtures.sample_tables import (
    bulk_historical_tables,
    sample_tables,
    write_tables_to_sqlite,
)

V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
}
TINY_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 8,
    "min_child_samples": 1,
    "n_estimators": 8,
    "verbosity": -1,
}


class SequenceClock:
    def __init__(self, times: list[datetime]) -> None:
        self._times = list(times)

    def __call__(self) -> datetime:
        if len(self._times) > 1:
            return self._times.pop(0)
        return self._times[0]


def _replicate_training_rows() -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    built = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True)
    race_entries = built.entries.filter(pl.col("race_id") == 101)
    features = build_features(race_entries, V001_FLAGS).frame
    columns = selected_feature_columns(V001_FLAGS)
    entry_rows = []
    feature_rows = []
    for offset in range(24):
        race_id = 1000 + offset
        winner = (offset % 6) + 1
        order = [winner] + [boat for boat in range(1, 7) if boat != winner]
        place = {boat: idx + 1 for idx, boat in enumerate(order)}
        for row in features.iter_rows(named=True):
            boat = int(row["entry_number"])
            entry_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": boat,
                    "finish_place": place[boat],
                    "first_place": order[0],
                    "second_place": order[1],
                    "is_trainable": True,
                }
            )
            copied = dict(row)
            copied["race_id"] = race_id
            copied["national_win_rate"] = float(row["national_win_rate"]) + (
                0.4 if boat == winner else 0.0
            )
            feature_rows.append(copied)
    return pl.DataFrame(entry_rows), pl.DataFrame(feature_rows), columns


def _save_fixture_model(tmp_path: Path) -> Path:
    entries, features, columns = _replicate_training_rows()
    models = train_finish_order_models(entries, features, columns, TINY_PARAMS, seed=42)
    model_dir = tmp_path / "model"
    save_finish_order_models(models, model_dir)
    return model_dir


def test_predict_job_records_provenance_on_fixture_race(tmp_path: Path) -> None:
    model_dir = _save_fixture_model(tmp_path)
    output_dir = tmp_path / "out"
    clock = SequenceClock(
        [datetime(2024, 6, 1, 3, 25, 0), datetime(2024, 6, 1, 3, 25, 1)]
    )
    result = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=1,
        model_dir=model_dir,
        tables=sample_tables(),
        output_dir=output_dir,
        clock=clock,
        model_run="fixture_run",
    )
    assert result.status == "ok"
    assert result.failure_reason is None
    assert result.delayed is False
    assert result.missed_deadline is False
    assert result.provenance.as_of_mode == "strict"
    assert result.provenance.evaluation_kind == "reconstructed_pre_deadline"
    assert result.provenance.prediction_at_utc == "2024-06-01 03:25:00"
    assert result.provenance.model_run == "fixture_run"
    assert result.provenance.feature_schema
    assert 1 in result.provenance.fetch_ids
    assert 2 in result.provenance.fetch_ids
    assert 3 not in result.provenance.fetch_ids
    validate_trifecta_probs(result.probabilities)
    assert len(result.probabilities) == 120
    written = pl.read_parquet(output_dir / "predictions.parquet")
    assert written.height == 120
    assert written["run_id"].unique().to_list() == ["fixture_run"]
    job = (output_dir / "job.json").read_text(encoding="utf-8")
    assert "fixture_run" in job
    assert "prediction_at_utc" in job


def test_predict_job_detects_missing_model(tmp_path: Path) -> None:
    result = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=1,
        model_dir=tmp_path / "missing",
        tables=sample_tables(),
        clock=SequenceClock([datetime(2024, 6, 1, 3, 25, 0)]),
    )
    assert result.status == "failed"
    assert result.failure_reason == "missing_model"


def test_predict_job_detects_missing_inputs_and_empty_tables(tmp_path: Path) -> None:
    model_dir = _save_fixture_model(tmp_path)
    short_field = run_predict_job(
        stadium=24,
        race_date=date(2025, 3, 1),
        race_number=1,
        model_dir=model_dir,
        tables=sample_tables(),
        clock=SequenceClock([datetime(2025, 3, 1, 3, 25, 0)]),
    )
    assert short_field.status == "failed"
    assert short_field.failure_reason == "not_six_entries"

    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, {name: frame.head(0) for name, frame in sample_tables().items()})
    empty = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=1,
        model_dir=model_dir,
        engine=engine,
        clock=SequenceClock([datetime(2024, 6, 1, 3, 25, 0)]),
    )
    assert empty.status == "failed"
    assert empty.failure_reason == "missing_race"


def test_predict_job_detects_delay_and_timeout(tmp_path: Path) -> None:
    model_dir = _save_fixture_model(tmp_path)
    late = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=1,
        model_dir=model_dir,
        tables=sample_tables(),
        clock=SequenceClock(
            [datetime(2024, 6, 1, 3, 26, 0), datetime(2024, 6, 1, 3, 26, 1)]
        ),
    )
    assert late.status == "ok"
    assert late.delayed is True
    assert late.missed_deadline is False

    timed_out = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=1,
        model_dir=model_dir,
        tables=sample_tables(),
        timeout_seconds=0.5,
        clock=SequenceClock(
            [
                datetime(2024, 6, 1, 3, 25, 0),
                datetime(2024, 6, 1, 3, 25, 0) + timedelta(seconds=2),
            ]
        ),
    )
    assert timed_out.status == "failed"
    assert timed_out.failure_reason == "timeout"


def test_predict_job_keeps_exploratory_opt_in(tmp_path: Path) -> None:
    model_dir = _save_fixture_model(tmp_path)
    tables = bulk_historical_tables()
    strict = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=3,
        model_dir=model_dir,
        tables=tables,
        clock=SequenceClock([datetime(2024, 6, 1, 3, 40, 0)]),
    )
    assert strict.status == "failed"
    assert strict.provenance.as_of_mode == "strict"

    exploratory = run_predict_job(
        stadium=24,
        race_date=date(2024, 6, 1),
        race_number=3,
        model_dir=model_dir,
        tables=tables,
        as_of_mode="exploratory",
        clock=SequenceClock(
            [datetime(2024, 6, 1, 4, 0, 0), datetime(2024, 6, 1, 4, 0, 1)]
        ),
    )
    assert exploratory.provenance.as_of_mode == "exploratory"
    assert exploratory.provenance.evaluation_kind == EVALUATION_EXPLORATORY


def test_due_races_use_prediction_window() -> None:
    before = races_due_for_prediction(
        sample_tables(),
        datetime(2024, 6, 1, 3, 20, 0),
        stadium_numbers=[24],
    )
    due = races_due_for_prediction(
        sample_tables(),
        datetime(2024, 6, 1, 3, 25, 0),
        stadium_numbers=[24],
    )
    assert 101 not in before["race_id"].to_list() if before.height else True
    assert 101 in due["race_id"].to_list()
