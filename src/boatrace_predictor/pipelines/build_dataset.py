"""Build a dataset from read-only collector tables."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.modes import data_mode_name
from boatrace_predictor.datasets.splitter import assign_splits, attach_split_to_entries
from boatrace_predictor.datasets.validator import validate_dataset
from boatrace_predictor.experiment_config import (
    dataset_as_of_mode,
    dataset_date_bounds,
    load_experiment_config,
    parse_period,
)
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.features.registry import uses_result_history
from boatrace_predictor.repositories.history import with_prior_history
from boatrace_predictor.repositories.snapshot import SnapshotRepository
from boatrace_predictor.training.start_timing import st_labels


@dataclass(frozen=True)
class DatasetPipelineResult:
    entries: pl.DataFrame
    races: pl.DataFrame
    features: pl.DataFrame
    exclusion_counts: dict[str, int]
    evaluation_counts: dict[str, int]
    as_of_mode: str
    output_dir: Path | None
    timing_labels: pl.DataFrame | None = None


def check_processed_mode(entries: pl.DataFrame, mode: str) -> None:
    if entries.height and "as_of_mode" in entries.columns:
        if set(entries["as_of_mode"].unique()) != {mode}:
            raise ValueError(f"Processed dataset does not match --data-mode {data_mode_name(mode)}")


def run_build_dataset(
    engine: Engine,
    config_path: Path,
    output_dir: Path | None = None,
    include_labels: bool = True,
    as_of_mode: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> DatasetPipelineResult:
    config = load_experiment_config(config_path)
    dataset_cfg = config["dataset"]
    mode = dataset_as_of_mode(config, as_of_mode)
    start_date, end_date = dataset_date_bounds(config, start_date, end_date)
    tables = SnapshotRepository(engine).fetch_dataset_tables(
        stadium_numbers=list(dataset_cfg["stadium_numbers"]),
        start_date=start_date,
        end_date=end_date,
    )
    built = build_race_dataset(
        tables,
        stadium_numbers=list(dataset_cfg["stadium_numbers"]),
        prediction_minutes_before_deadline=int(dataset_cfg["prediction_minutes_before_deadline"]),
        include_labels=include_labels,
        as_of_mode=mode,
        result_history=uses_result_history(config["features"]),
    )
    train = parse_period(dataset_cfg["train"])
    validation = parse_period(dataset_cfg["validation"])
    test = parse_period(dataset_cfg["test"])
    races = assign_splits(
        built.races,
        train_start=train[0],
        train_end=train[1],
        validation_start=validation[0],
        validation_end=validation[1],
        test_start=test[0],
        test_end=test[1],
    )
    entries = (
        attach_split_to_entries(built.entries, races) if built.entries.height else built.entries
    )
    validate_dataset(entries, races)
    feature_flags = {name: bool(value) for name, value in config["features"].items()}
    if uses_result_history(feature_flags):
        tables = with_prior_history(
            engine, tables, start_date, train[0], dataset_cfg["stadium_numbers"]
        )
    features = build_features(entries, feature_flags, tables=tables).frame

    timing_labels = None
    if include_labels and config.get("auxiliary", {}).get("predict_start_timing"):
        timing_labels = st_labels(tables)
    written_dir = None
    if output_dir is not None:
        written_dir = output_dir
        written_dir.mkdir(parents=True, exist_ok=True)
        entries.write_parquet(written_dir / "entries.parquet")
        races.write_parquet(written_dir / "races.parquet")
        features.write_parquet(written_dir / "features.parquet")
        if timing_labels is not None:
            timing_labels.write_parquet(written_dir / "start_timing_labels.parquet")
        payload = {
            "experiment": config["experiment"]["name"],
            "built_at_utc": datetime.now(UTC).isoformat(),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "include_labels": include_labels,
            "as_of_mode": mode,
            "data_mode": data_mode_name(mode),
            "race_count": races.height,
            "entry_count": entries.height,
            "exclusion_counts": built.exclusion_counts,
            "evaluation_counts": built.evaluation_counts,
        }
        (written_dir / "exclusions.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return DatasetPipelineResult(
        entries=entries,
        races=races,
        features=features,
        exclusion_counts=built.exclusion_counts,
        evaluation_counts=built.evaluation_counts,
        as_of_mode=mode,
        output_dir=written_dir,
        timing_labels=timing_labels,
    )
