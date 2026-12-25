"""Train split-aware finish-order models and write a run artifact directory."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings, load_yaml_config
from boatrace_predictor.datasets.builder import count_evaluation_kinds
from boatrace_predictor.datasets.modes import data_mode_name
from boatrace_predictor.experiment_config import (
    dataset_as_of_mode,
    load_experiment_config,
    parse_period,
)
from boatrace_predictor.features.schema import (
    COMMENT_ANALYSIS_COLUMNS,
    COURSE_COLUMNS,
    MOTOR_HISTORY_COLUMNS,
    RACER_HISTORY_COLUMNS,
    selected_feature_columns,
)
from boatrace_predictor.pipelines.build_dataset import check_processed_mode, run_build_dataset
from boatrace_predictor.pipelines.preflight import processed_dataset_train_failure, run_preflight
from boatrace_predictor.training.artifacts import (
    git_commit,
    new_run_id,
    run_directory,
    write_metadata,
    write_resolved_config,
)
from boatrace_predictor.training.params import load_model_params
from boatrace_predictor.training.start_timing import SCORE, fit_start_timing
from boatrace_predictor.training.trainer import (
    save_feature_schema,
    save_finish_order_models,
    select_split_frames,
    train_finish_order_models,
)


@dataclass(frozen=True)
class TrainPipelineResult:
    experiment: str
    run_id: str
    run_dir: Path
    train_rows: int
    validation_rows: int


def _resolved_config(experiment_path: Path, experiment: dict[str, object]) -> dict[str, object]:
    base_path = Path("configs/base.yaml")
    resolved: dict[str, object] = {}
    if base_path.exists():
        resolved.update(load_yaml_config(base_path))
    resolved.update(experiment)
    resolved["source_experiment_path"] = str(experiment_path)
    return resolved


def model_inputs(available: list[str], selection: list[str] | None) -> list[str]:
    if selection is None:
        return available
    if not isinstance(selection, list) or not selection or not all(
        isinstance(c, str) for c in selection
    ):
        raise ValueError("特徴量を1列以上、列名のリストで指定してください")
    if len(set(selection)) != len(selection):
        raise ValueError("特徴量が重複しています")
    if unknown := set(selection) - set(available):
        raise ValueError(f"選択できない特徴量: {sorted(unknown)}")
    return [c for c in available if c in selection]


def run_train(
    engine: Engine,
    config_path: Path,
    *,
    artifact_dir: Path | None = None,
    as_of_mode: str | None = None,
    run_id: str | None = None,
    dataset_dir: Path | None = None,
) -> TrainPipelineResult:
    experiment = load_experiment_config(config_path)
    if experiment["model"].get("type") == "ensemble":
        raise ValueError("Use the ensemble command to combine saved predictions")
    experiment_name = str(experiment["experiment"]["name"])
    seed = int(experiment["experiment"].get("seed", 42))
    params = load_model_params(config_path, experiment)
    settings = Settings()
    root = Path(artifact_dir) if artifact_dir is not None else Path(settings.artifact_dir)
    run = run_id or new_run_id()
    run_dir = run_directory(root, experiment_name, run)
    resolved_mode = dataset_as_of_mode(experiment, as_of_mode)

    experiment["dataset"].update(data_mode=data_mode_name(resolved_mode), as_of_mode=resolved_mode)
    if dataset_dir is not None:
        entries = pl.read_parquet(dataset_dir / "entries.parquet")
        check_processed_mode(entries, resolved_mode)
        failure = processed_dataset_train_failure(entries, experiment, as_of_mode=as_of_mode)
        if failure is not None:
            raise ValueError(failure)
        features = pl.read_parquet(dataset_dir / "features.parquet")
        exclusion_counts: dict[str, int] = {}
        evaluation_counts = count_evaluation_kinds(entries.unique(subset=["race_id"]))
        race_count = int(entries["race_id"].n_unique()) if entries.height else 0
    else:
        preflight = run_preflight(engine, config_path, as_of_mode=as_of_mode)
        if not preflight.ready_to_train:
            raise ValueError(preflight.failure_reason())
        built = run_build_dataset(engine, config_path, as_of_mode=as_of_mode)
        entries = built.entries
        features = built.features
        exclusion_counts = built.exclusion_counts
        evaluation_counts = built.evaluation_counts
        race_count = built.races.height

    feature_columns = [c for c in features.columns if c != "race_id"]
    if feature_columns != selected_feature_columns(experiment["features"]):
        raise ValueError("dataset feature columns do not match experiment")
    if experiment.get("auxiliary", {}).get("predict_start_timing"):
        feature_columns.append(SCORE)
    feature_columns = model_inputs(feature_columns, experiment["model"].get("input_columns"))
    if SCORE in feature_columns:
        labels = (
            pl.read_parquet(dataset_dir / "start_timing_labels.parquet")
            if dataset_dir is not None
            else built.timing_labels
        )
        if labels is None:
            raise ValueError("missing ST training labels")
        features = fit_start_timing(
            entries,
            features,
            labels,
            parse_period(experiment["dataset"]["train"])[1],
            resolved_mode,
            seed,
            run_dir / "models",
        )
    dtypes = {name: str(features.schema[name]) for name in feature_columns}
    train_entries, train_features = select_split_frames(entries, features, "train")
    validation_entries, validation_features = select_split_frames(entries, features, "validation")
    if train_entries.height == 0 or "is_trainable" not in train_entries.columns:
        raise ValueError("no trainable labeled rows")
    if train_entries.filter(pl.col("is_trainable")).height == 0:
        raise ValueError("no trainable labeled rows")

    if experiment["features"].get("comment_analysis"):
        eligible = train_entries.filter(pl.col("is_trainable")).select("race_id").unique()
        scores = train_features.join(eligible, on="race_id", how="semi").select(
            COMMENT_ANALYSIS_COLUMNS
        )
        if not any(scores[col].count() for col in scores.columns):
            raise ValueError("comment_analysis has no usable scores in the training split")

    for group, columns in (
        ("racer_history", RACER_HISTORY_COLUMNS),
        ("course", COURSE_COLUMNS),
        ("motor_history", MOTOR_HISTORY_COLUMNS),
    ):
        if not experiment["features"].get(group):
            continue
        eligible = train_entries.filter(pl.col("is_trainable")).select("race_id").unique()
        history = train_features.join(eligible, on="race_id", how="semi")[columns[0]]
        if history.null_count() == len(history):
            raise ValueError(f"{group} has no usable prior results in the training split")

    run_dir.mkdir(parents=True, exist_ok=True)

    models = train_finish_order_models(
        train_entries,
        train_features,
        feature_columns,
        params,
        seed,
        validation_entries=validation_entries if validation_entries.height else None,
        validation_features=validation_features if validation_features.height else None,
    )
    model_dir = run_dir / "models"
    save_finish_order_models(models, model_dir)
    save_feature_schema(run_dir / "features.json", feature_columns, dtypes)
    write_resolved_config(run_dir / "config.yaml", _resolved_config(config_path, experiment))
    write_metadata(
        run_dir / "metadata.json",
        {
            "experiment": experiment_name,
            "run_id": run,
            "git_commit": git_commit(),
            "trained_at_utc": datetime.now(UTC).isoformat(),
            "seed": seed,
            "as_of_mode": resolved_mode,
            "data_mode": data_mode_name(resolved_mode),
            "python": platform.python_version(),
            "race_count": race_count,
            "train_entry_rows": train_entries.height,
            "validation_entry_rows": validation_entries.height,
            "exclusion_counts": exclusion_counts,
            "evaluation_counts": evaluation_counts,
            "model_params": params,
            "dataset_dir": str(dataset_dir) if dataset_dir is not None else None,
        },
    )
    (run_dir / "predictions").mkdir(exist_ok=True)
    (run_dir / "reports").mkdir(exist_ok=True)
    return TrainPipelineResult(
        experiment=experiment_name,
        run_id=run,
        run_dir=run_dir,
        train_rows=train_entries.height,
        validation_rows=validation_entries.height,
    )
