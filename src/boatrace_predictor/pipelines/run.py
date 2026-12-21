"""Run dataset, train, and evaluate as one experiment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings
from boatrace_predictor.experiment_config import load_experiment_config
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.preflight import run_preflight
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.training.artifacts import new_run_id, run_directory


@dataclass(frozen=True)
class RunPipelineResult:
    experiment: str
    run_id: str
    run_dir: Path
    dataset_dir: Path
    race_count: int


def run_experiment(
    engine: Engine,
    config_path: Path,
    *,
    artifact_dir: Path | None = None,
    data_dir: Path | None = None,
    as_of_mode: str | None = None,
    run_id: str | None = None,
) -> RunPipelineResult:
    experiment = load_experiment_config(config_path)
    experiment_name = str(experiment["experiment"]["name"])
    settings = Settings()
    artifacts = Path(artifact_dir) if artifact_dir is not None else Path(settings.artifact_dir)
    processed_root = Path(data_dir) if data_dir is not None else Path(settings.data_dir)
    run = run_id or new_run_id()
    dataset_dir = processed_root / "processed" / experiment_name / run
    preflight = run_preflight(engine, config_path, as_of_mode=as_of_mode)
    if not preflight.ready_to_train:
        raise ValueError(preflight.failure_reason())
    built = run_build_dataset(
        engine,
        config_path,
        output_dir=dataset_dir,
        as_of_mode=as_of_mode,
    )
    trained = run_train(
        engine,
        config_path,
        artifact_dir=artifacts,
        as_of_mode=as_of_mode,
        run_id=run,
        dataset_dir=dataset_dir,
    )
    evaluated = run_evaluate(
        engine,
        experiment_name,
        trained.run_id,
        artifact_dir=artifacts,
        config_path=config_path,
        split="test",
        as_of_mode=as_of_mode,
        dataset_dir=dataset_dir,
    )
    run_dir = run_directory(artifacts, experiment_name, trained.run_id)
    report_dir = run_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evaluation.html").write_text(
        (
            "<html><body><h1>Evaluation wiring report</h1>"
            f"<p>experiment={experiment_name} run_id={trained.run_id}</p>"
            f"<p>races={evaluated.race_count}</p>"
            "<p>Fixture or synthetic scores are not real-data accuracy.</p>"
            "</body></html>"
        ),
        encoding="utf-8",
    )
    return RunPipelineResult(
        experiment=experiment_name,
        run_id=trained.run_id,
        run_dir=run_dir,
        dataset_dir=dataset_dir,
        race_count=built.races.height,
    )


def trace_run(artifact_dir: Path, experiment: str, run_id: str) -> dict[str, Path]:
    run_dir = run_directory(artifact_dir, experiment, run_id)
    required = {
        "config": run_dir / "config.yaml",
        "metadata": run_dir / "metadata.json",
        "features": run_dir / "features.json",
        "metrics": run_dir / "metrics.json",
        "first_place": run_dir / "models" / "first_place.txt",
        "predictions": run_dir / "predictions" / "test.parquet",
        "report": run_dir / "reports" / "evaluation.html",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"run {run_id} is missing {missing}")
    return required
