"""Rebuild v002 from a labeled historical v001 dataset without a database."""

import argparse
import json
import shutil
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine

from boatrace_predictor.datasets.loader import load_processed_dataset
from boatrace_predictor.features.racer_history import previous_day_history
from boatrace_predictor.features.schema import RACER_HISTORY_COLUMNS
from boatrace_predictor.pipelines.evaluate import run_evaluate
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.training.artifacts import new_run_id

EXPERIMENT = "v002_racer_history"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    source = load_processed_dataset(parser.parse_args().dataset)
    if source.exclusions.get("experiment") != "v001_baseline" or set(
        source.entries["evaluation_kind"].unique()
    ) != {"exploratory_bulk"}:
        raise ValueError("expected a bulk v001 baseline dataset")
    history = previous_day_history(source.entries, source.entries)
    features = source.features.join(
        history.select("race_id", "entry_number", *RACER_HISTORY_COLUMNS),
        on=["race_id", "entry_number"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    print(history.group_by("split").agg(pl.len(), pl.col("racer_win_rate_5").count()))
    run = new_run_id()
    dest = Path("data/processed") / EXPERIMENT / run
    dest.mkdir(parents=True)
    for name in ("entries.parquet", "races.parquet"):
        shutil.copyfile(source.output_dir / name, dest / name)
    features.write_parquet(dest / "features.parquet")
    metadata = dict(source.exclusions, experiment=EXPERIMENT, source_dataset=str(source.output_dir))
    (dest / "exclusions.json").write_text(json.dumps(metadata, indent=2))
    engine = create_engine("sqlite://")
    config = Path("configs/experiments") / f"{EXPERIMENT}.yaml"
    trained = run_train(
        engine,
        config,
        artifact_dir=Path("artifacts"),
        dataset_dir=dest,
        run_id=run,
        as_of_mode="exploratory",
    )
    print(trained.run_dir)
    for split in ("validation", "test"):
        result = run_evaluate(
            engine,
            EXPERIMENT,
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
