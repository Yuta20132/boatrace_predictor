"""Command-line interface for boatrace_predictor."""

from datetime import date
from pathlib import Path

import typer

from boatrace_predictor.config import Settings
from boatrace_predictor.database import create_readonly_engine
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.predict_job import run_predict_job
from boatrace_predictor.repositories.race import RaceRepository

app = typer.Typer(help="Boatrace trifecta prediction CLI.")


@app.command("db-check")
def db_check() -> None:
    """Verify read-only connection to the shared MySQL database."""
    settings = Settings()
    engine = create_readonly_engine(settings)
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
    settings = Settings()
    engine = create_readonly_engine(settings)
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
    as_of_mode: str | None = typer.Option(
        None,
        "--as-of-mode",
        help=(
            "Point-in-time mode: strict (default) keeps available_at_utc <= "
            "prediction_at_utc. exploratory builds from later bulk historical rows "
            "and labels them separately from reconstructed pre-deadline rows."
        ),
    ),
) -> None:
    """Build a point-in-time dataset with read-only queries."""
    settings = Settings()
    engine = create_readonly_engine(settings)
    target = output_dir
    if target is None:
        from boatrace_predictor.experiment_config import dataset_as_of_mode, load_experiment_config

        experiment = load_experiment_config(config)
        experiment_name = experiment["experiment"]["name"]
        mode = dataset_as_of_mode(experiment, as_of_mode)
        target = Path(settings.data_dir) / "processed" / experiment_name
        if mode != "strict":
            target = target / mode
    try:
        result = run_build_dataset(engine, config, output_dir=target, as_of_mode=as_of_mode)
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
    as_of_mode: str | None = typer.Option(
        None,
        "--as-of-mode",
        help="Default is strict. exploratory must be requested explicitly.",
    ),
    output_dir: Path | None = typer.Option(None, "--output-dir"),
    timeout_seconds: float | None = typer.Option(None, "--timeout-seconds"),
    model_run: str | None = typer.Option(None, "--model-run"),
) -> None:
    """Run the predict-job skeleton for one race and record provenance."""
    settings = Settings()
    engine = create_readonly_engine(settings)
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


if __name__ == "__main__":
    app()
