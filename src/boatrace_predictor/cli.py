"""Command-line interface for boatrace_predictor."""

from datetime import date
from pathlib import Path

import typer

from boatrace_predictor.config import Settings
from boatrace_predictor.database import create_readonly_engine
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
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
) -> None:
    """Build a point-in-time dataset with read-only queries."""
    settings = Settings()
    engine = create_readonly_engine(settings)
    target = output_dir
    if target is None:
        from boatrace_predictor.experiment_config import load_experiment_config

        experiment_name = load_experiment_config(config)["experiment"]["name"]
        target = Path(settings.data_dir) / "processed" / experiment_name
    result = run_build_dataset(engine, config, output_dir=target)
    typer.echo(
        f"races={result.races.height} entries={result.entries.height} "
        f"exclusions={result.exclusion_counts}"
    )
    if result.output_dir is not None:
        typer.echo(f"wrote={result.output_dir}")


if __name__ == "__main__":
    app()
