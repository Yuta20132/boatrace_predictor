"""Rebuild a feature experiment from a labeled historical v001 dataset without a database."""

import argparse
import json
import shutil
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine

from boatrace_predictor.datasets.loader import load_processed_dataset
from boatrace_predictor.features.course import previous_day_course
from boatrace_predictor.features.interaction import add_interaction_features
from boatrace_predictor.features.motor_history import previous_day_motor
from boatrace_predictor.features.racer_history import previous_day_history
from boatrace_predictor.features.schema import (
    COURSE_COLUMNS,
    INTERACTION_COLUMNS,
    MOTOR_HISTORY_COLUMNS,
    RACER_HISTORY_COLUMNS,
    WIND_COMPONENT_COLUMNS,
)
from boatrace_predictor.features.weather import add_wind_components
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.training.artifacts import new_run_id


def verified_finishes(entries: pl.DataFrame, path: Path) -> pl.DataFrame:
    courses = pl.read_csv(path, separator="\t", null_values="NULL", try_parse_dates=True)
    keys = ["race_id", "race_date", "race_number", "entry_number", "racer_number", "finish_place"]
    labels = entries.filter(pl.col("finish_place").is_not_null())
    matched = labels.join(
        courses.rename({"place_code": "finish_place"}), on=keys, how="inner", validate="1:1"
    )
    if matched.height != labels.height or matched.height != courses.height:
        raise ValueError("result rows and v001 labels do not match")
    return matched


def timing_report(history: pl.DataFrame, run_dir: Path) -> list[dict]:
    scores = pl.read_parquet(run_dir / "start_timing_scores.parquet")
    paired = history.join(scores, on=["race_id", "entry_number"], validate="1:1").drop_nulls(
        ["actual_st", "average_st", "predicted_st"]
    )
    return (
        paired.group_by("split")
        .agg(
            rows=pl.len(),
            predicted_st_mae=(pl.col("predicted_st") - pl.col("actual_st")).abs().mean(),
            average_st_mae=(pl.col("average_st") - pl.col("actual_st")).abs().mean(),
        )
        .sort("split")
        .to_dicts()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--wind", action="store_true", help="Compare wind components for v008")
    variants.add_argument("--interaction", action="store_true", help="Compare neighbors for v007")
    variants.add_argument("--st", type=Path, help="Use verified actual ST labels for v006")
    variants.add_argument("--motor", action="store_true", help="Use Omura fleet dates for v004")
    variants.add_argument("--courses", type=Path, help="Use a matching course TSV for v003")
    args = parser.parse_args()
    source = load_processed_dataset(args.dataset)
    if source.exclusions.get("experiment") != "v001_baseline" or set(
        source.entries["evaluation_kind"].unique()
    ) != {"exploratory_bulk"}:
        raise ValueError("expected a bulk v001 baseline dataset")
    if args.wind:
        experiment = "v008_weather"
        columns = WIND_COMPONENT_COLUMNS
        history = add_wind_components(source.entries)
    elif args.interaction:
        experiment = "v007_interaction"
        columns = INTERACTION_COLUMNS
        history = add_interaction_features(source.entries)
    elif args.st:
        experiment = "v006_start_timing"
        columns = ["actual_st"]
        history = verified_finishes(source.entries, args.st)
    elif args.motor:
        experiment = "v004_motor"
        columns = MOTOR_HISTORY_COLUMNS
        history = previous_day_motor(source.entries, source.entries)
    elif args.courses:
        experiment = "v003_course"
        columns = COURSE_COLUMNS
        history = previous_day_course(
            source.entries, verified_finishes(source.entries, args.courses)
        )
    else:
        experiment = "v002_racer_history"
        columns = RACER_HISTORY_COLUMNS
        history = previous_day_history(source.entries, source.entries)
    features = (
        source.features
        if args.st
        else source.features.join(
            history.select("race_id", "entry_number", *columns),
            on=["race_id", "entry_number"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
    )
    print(history.group_by("split").agg(pl.len(), pl.col(columns[0]).count()))
    run = new_run_id()
    dest = Path("data/processed") / experiment / run
    dest.mkdir(parents=True)
    for name in ("entries.parquet", "races.parquet"):
        shutil.copyfile(source.output_dir / name, dest / name)
    features.write_parquet(dest / "features.parquet")
    metadata = dict(source.exclusions, experiment=experiment, source_dataset=str(source.output_dir))
    if args.st:
        metadata["st_source"] = str(args.st)
        history.select(
            "race_id",
            "entry_number",
            "actual_st",
            "available_at_utc",
            "result_status",
            "fetch_id",
        ).write_parquet(dest / "start_timing_labels.parquet")
    if args.courses:
        metadata["course_source"] = str(args.courses)
    (dest / "exclusions.json").write_text(json.dumps(metadata, indent=2))
    engine = create_engine("sqlite://")
    config = Path("configs/experiments") / f"{experiment}.yaml"
    trained = run_train(
        engine,
        config,
        artifact_dir=Path("artifacts"),
        dataset_dir=dest,
        run_id=run,
        as_of_mode="exploratory",
    )
    if args.st:
        report = timing_report(history, trained.run_dir)
        (trained.run_dir / "reports" / "start_timing.json").write_text(json.dumps(report, indent=2))
    print(trained.run_dir)
    for split in ("validation", "test"):
        result = run_evaluate(
            engine,
            experiment,
            run,
            artifact_dir=Path("artifacts"),
            split=split,
            dataset_dir=dest,
            as_of_mode="exploratory",
        )
        shutil.copyfile(result.run_dir / "metrics.json", result.run_dir / f"metrics_{split}.json")
        print(split, result.race_count, result.metrics["log_loss"])


if __name__ == "__main__":
    main()
