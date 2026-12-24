"""Command-line interface for boatrace_predictor."""

from datetime import date
from pathlib import Path

import typer
from sqlalchemy.engine import Engine

from boatrace_predictor.config import Settings
from boatrace_predictor.database import DatabaseConnectionError, open_readonly_engine
from boatrace_predictor.pipelines.backtest import run_backtest_pipeline
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.ensemble import run_ensemble
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.predict import run_predict
from boatrace_predictor.pipelines.predict_job import run_predict_job
from boatrace_predictor.pipelines.preflight import run_preflight
from boatrace_predictor.pipelines.run import run_experiment
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.repositories.race import RaceRepository

app = typer.Typer(help="Boatrace trifecta prediction CLI.")


def _mode_option():
    return typer.Option(
        None,
        "--data-mode",
        "--as-of-mode",
        help=(
            "point_in_time (strict) or historical (exploratory, allows later bulk rows). "
            "v001 training defaults to historical. predict stays point_in_time unless set."
        ),
    )


def _cli_engine() -> Engine:
    """Open the collector database read-only, or exit with a clear error."""
    try:
        return open_readonly_engine(Settings())
    except DatabaseConnectionError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from None


@app.command("db-check")
def db_check() -> None:
    """Verify read-only connection to the shared MySQL database."""
    engine = _cli_engine()
    repo = RaceRepository(engine)
    info = repo.check_connection()
    typer.echo(
        f"Connected to database={info['db_name']} "
        f"version={info['db_version']} "
        f"read_only={bool(info['read_only'])}"
    )


@app.command("fetch-day")
def fetch_day(
    stadium: int = typer.Option(24, help="Stadium number (default: 24 Omura)."),
    race_date: str | None = typer.Option(
        None,
        "--date",
        help="Race date in YYYY-MM-DD format. Uses latest available date when omitted.",
    ),
) -> None:
    """Fetch one day of races for a stadium using read-only queries."""
    engine = _cli_engine()
    repo = RaceRepository(engine)

    target_date: date | None
    if race_date is not None:
        target_date = date.fromisoformat(race_date)
    else:
        target_date = repo.fetch_latest_race_date(stadium)

    if target_date is None:
        typer.echo(f"No race records found for stadium={stadium}.")
        return

    df = repo.fetch_races_by_date(stadium_number=stadium, race_date=target_date)
    race_count = df["race_id"].n_unique() if df.height > 0 else 0
    typer.echo(
        f"stadium={stadium} date={target_date.isoformat()} races={race_count} rows={df.height}"
    )
    if df.height > 0:
        typer.echo(str(df.head(12)))


@app.command("dataset")
def dataset(
    config: Path = typer.Option(
        Path("configs/experiments/v001_baseline.yaml"),
        "--config",
        help="Experiment YAML path.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Directory for Parquet output. Defaults to DATA_DIR/processed/<experiment>.",
    ),
    as_of_mode: str | None = _mode_option(),
    start_date: str | None = typer.Option(
        None,
        "--start-date",
        help="Inclusive fetch start date (YYYY-MM-DD). Defaults to the YAML period min.",
    ),
    end_date: str | None = typer.Option(
        None,
        "--end-date",
        help="Inclusive fetch end date (YYYY-MM-DD). Defaults to the YAML period max.",
    ),
    include_labels: bool = typer.Option(
        True,
        "--include-labels/--no-labels",
        help="Attach finish labels. Inference assembly uses --no-labels.",
    ),
) -> None:
    """Build a dataset with read-only queries using the experiment data mode."""
    settings = Settings()
    engine = _cli_engine()
    target = output_dir
    parsed_start = date.fromisoformat(start_date) if start_date else None
    parsed_end = date.fromisoformat(end_date) if end_date else None
    try:
        if target is None:
            from boatrace_predictor.experiment_config import (
                dataset_as_of_mode,
                load_experiment_config,
            )

            experiment = load_experiment_config(config)
            experiment_name = experiment["experiment"]["name"]
            mode = dataset_as_of_mode(experiment, as_of_mode)
            target = Path(settings.data_dir) / "processed" / experiment_name
            if mode != "strict":
                target = target / mode
        result = run_build_dataset(
            engine,
            config,
            output_dir=target,
            as_of_mode=as_of_mode,
            include_labels=include_labels,
            start_date=parsed_start,
            end_date=parsed_end,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"as_of_mode={result.as_of_mode} races={result.races.height} "
        f"entries={result.entries.height} features={result.features.height} "
        f"exclusions={result.exclusion_counts} "
        f"evaluation={result.evaluation_counts}"
    )
    if result.output_dir is not None:
        typer.echo(f"wrote={result.output_dir}")


@app.command("preflight")
def preflight(
    config: Path = typer.Option(
        Path("configs/experiments/v001_baseline.yaml"),
        "--config",
        help="Experiment YAML path.",
    ),
    as_of_mode: str | None = _mode_option(),
) -> None:
    """Report missing tables, date windows, labels, and as-of conditions.

    Does not fit models. Exits 1 when the configured train window cannot train.
    """
    engine = _cli_engine()
    try:
        result = run_preflight(engine, config, as_of_mode=as_of_mode)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(result.report())
    if not result.ready_to_train:
        raise typer.Exit(code=1)


@app.command("train")
def train(
    config: Path = typer.Option(
        Path("configs/experiments/v001_baseline.yaml"),
        "--config",
        help="Experiment YAML path.",
    ),
    artifact_dir: Path | None = typer.Option(
        None,
        "--artifact-dir",
        help="Root artifact directory. Defaults to ARTIFACT_DIR.",
    ),
    as_of_mode: str | None = _mode_option(),
    dataset_dir: Path | None = typer.Option(
        None,
        "--dataset-dir",
        help="Optional processed dataset directory. Rebuilds from the database when omitted.",
    ),
) -> None:
    """Train finish-order models on the train split and write a run ID.

    v001 uses stored past rows in historical mode by default. Those races stay
    labeled exploratory_bulk.
    """
    engine = _cli_engine()
    try:
        result = run_train(
            engine,
            config,
            artifact_dir=artifact_dir,
            as_of_mode=as_of_mode,
            dataset_dir=dataset_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"experiment={result.experiment} run_id={result.run_id} "
        f"train_rows={result.train_rows} validation_rows={result.validation_rows} "
        f"wrote={result.run_dir}"
    )


@app.command("evaluate")
def evaluate(
    experiment: str = typer.Option("v001_baseline", "--experiment", help="Experiment name."),
    run_id: str = typer.Option(..., "--run-id", help="Training run ID."),
    artifact_dir: Path | None = typer.Option(None, "--artifact-dir"),
    config: Path | None = typer.Option(None, "--config"),
    split: str = typer.Option("test", "--split", help="Split to score: validation or test."),
    as_of_mode: str | None = _mode_option(),
    dataset_dir: Path | None = typer.Option(None, "--dataset-dir"),
) -> None:
    """Score a saved run on labeled races from one split."""
    engine = _cli_engine()
    try:
        result = run_evaluate(
            engine,
            experiment,
            run_id,
            artifact_dir=artifact_dir,
            config_path=config,
            split=split,
            as_of_mode=as_of_mode,
            dataset_dir=dataset_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    payouts = result.metrics.get("payouts") or {}
    odds = result.metrics.get("odds") or {}
    typer.echo(
        f"experiment={result.experiment} run_id={result.run_id} "
        f"races={result.race_count} log_loss={result.metrics['log_loss']} "
        f"payout_evaluation={payouts.get('evaluation')} "
        f"payout_bets={payouts.get('bet_count')} "
        f"payout_return_rate={payouts.get('return_rate')} "
        f"odds_bets={odds.get('bet_count')} skipped_no_odds={odds.get('skipped_no_odds')} "
        f"wrote={result.run_dir / 'metrics.json'}"
    )


@app.command("backtest")
def backtest(
    experiment: str = typer.Option("v001_baseline", "--experiment", help="Experiment name."),
    run_id: str = typer.Option(..., "--run-id", help="Training run ID."),
    artifact_dir: Path | None = typer.Option(None, "--artifact-dir"),
    config: Path | None = typer.Option(None, "--config"),
    split: str = typer.Option("test", "--split", help="Split to score: validation or test."),
    as_of_mode: str | None = _mode_option(),
    dataset_dir: Path | None = typer.Option(None, "--dataset-dir"),
) -> None:
    """Score a saved run with confirmed payouts. Odds return stays separate."""
    engine = _cli_engine()
    try:
        result = run_backtest_pipeline(
            engine,
            experiment,
            run_id,
            artifact_dir=artifact_dir,
            config_path=config,
            split=split,
            as_of_mode=as_of_mode,
            dataset_dir=dataset_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    payouts = result.metrics["payouts"]
    typer.echo(
        f"experiment={result.experiment} run_id={result.run_id} "
        f"races={result.race_count} bets={result.bet_count} "
        f"payout_evaluation={payouts['evaluation']} "
        f"skipped_no_payout={payouts['skipped_no_payout']} "
        f"payout_return_rate={payouts['return_rate']} "
        f"wrote={result.run_dir / 'reports' / 'payouts.csv'}"
    )


@app.command("predict")
def predict(
    experiment: str = typer.Option("v001_baseline", "--experiment"),
    run_id: str = typer.Option(..., "--run-id"),
    stadium: int = typer.Option(24, "--stadium"),
    race_date: str = typer.Option(..., "--date"),
    race_number: int = typer.Option(..., "--race"),
    artifact_dir: Path | None = typer.Option(None, "--artifact-dir"),
    config: Path | None = typer.Option(None, "--config"),
    as_of_mode: str | None = _mode_option(),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
) -> None:
    """Predict 120 trifecta probabilities for one race without finish labels."""
    engine = _cli_engine()
    try:
        result = run_predict(
            engine,
            experiment,
            run_id,
            stadium=stadium,
            race_date=date.fromisoformat(race_date),
            race_number=race_number,
            artifact_dir=artifact_dir,
            config_path=config,
            as_of_mode=as_of_mode,
            output_dir=output_dir,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    top = max(result.probabilities, key=lambda row: row.probability)
    typer.echo(
        f"race_id={result.race_id} run_id={result.run_id} as_of_mode={result.as_of_mode} "
        f"evaluation_kind={result.evaluation_kind} combinations={len(result.probabilities)} "
        f"top={top.first}-{top.second}-{top.third} p={top.probability:.6f}"
    )
    if result.output_path is not None:
        typer.echo(f"wrote={result.output_path}")


@app.command("run")
def run(
    config: Path = typer.Option(
        Path("configs/experiments/v001_baseline.yaml"),
        "--config",
    ),
    artifact_dir: Path | None = typer.Option(None, "--artifact-dir"),
    data_dir: Path | None = typer.Option(None, "--data-dir"),
    as_of_mode: str | None = _mode_option(),
) -> None:
    """Build a dataset, train, and evaluate under one run ID."""
    engine = _cli_engine()
    try:
        result = run_experiment(
            engine,
            config,
            artifact_dir=artifact_dir,
            data_dir=data_dir,
            as_of_mode=as_of_mode,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"experiment={result.experiment} run_id={result.run_id} "
        f"races={result.race_count} wrote={result.run_dir}"
    )


@app.command("predict-job")
def predict_job(
    model_dir: Path = typer.Option(
        ...,
        "--model-dir",
        help="Directory with saved finish-order models.",
    ),
    stadium: int = typer.Option(24, "--stadium"),
    race_date: str = typer.Option(..., "--date"),
    race_number: int = typer.Option(..., "--race"),
    config: Path = typer.Option(
        Path("configs/experiments/v001_baseline.yaml"),
        "--config",
        help="Experiment YAML path.",
    ),
    as_of_mode: str | None = _mode_option(),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
    timeout_seconds: float | None = typer.Option(None, "--timeout-seconds"),
    model_run: str | None = typer.Option(None, "--model-run"),
) -> None:
    """Run the predict-job skeleton for one race and record provenance."""
    engine = _cli_engine()
    try:
        result = run_predict_job(
            stadium=stadium,
            race_date=date.fromisoformat(race_date),
            race_number=race_number,
            model_dir=model_dir,
            engine=engine,
            config_path=config,
            as_of_mode=as_of_mode,
            output_dir=output_dir,
            timeout_seconds=timeout_seconds,
            model_run=model_run,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"status={result.status} failure={result.failure_reason} "
        f"delayed={result.delayed} missed_deadline={result.missed_deadline} "
        f"as_of_mode={result.provenance.as_of_mode} "
        f"combinations={len(result.probabilities)}"
    )
    if result.output_dir is not None:
        typer.echo(f"wrote={result.output_dir}")
    if result.status != "ok":
        raise typer.Exit(code=1)


@app.command()
def ensemble(
    config: Path = Path("configs/experiments/v010_ensemble.yaml"),
    artifact_dir: Path = Path("artifacts"),
) -> None:
    """Compare historical saved predictions with their equal-weight mean."""
    typer.echo(run_ensemble(config, artifact_dir))


if __name__ == "__main__":
    app()
