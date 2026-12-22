from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.features.racer_history import (
    add_racer_history_features,
    previous_day_history,
)
from boatrace_predictor.features.schema import RACER_HISTORY_COLUMNS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import (
    sample_tables,
    trainable_split_tables,
    write_tables_to_sqlite,
)

CONFIG = Path("configs/experiments/v002_racer_history.yaml")


def test_bulk_windows_exclude_target_day_and_invalid_places() -> None:
    day = date(2025, 3, 1)
    places = [1] + [3] * 30 + [2] * 15 + [1] * 5 + [11, 1, 1, 1]
    finishes = pl.DataFrame(
        {
            "race_date": [day - timedelta(days=53 - i) for i in range(len(places))],
            "finish_place": places,
        }
    ).with_columns(
        stadium_number=24,
        racer_number=4001,
        race_number=1,
        result_status=pl.when(pl.col("race_date") == day - timedelta(days=1))
        .then(pl.lit("cancelled"))
        .otherwise(None),
    )
    target = finishes.filter(pl.col("race_date") == day).with_columns(
        race_id=99, entry_number=1, race_number=12, as_of_mode=pl.lit("exploratory")
    )
    actual = previous_day_history(target, finishes.reverse())
    assert actual.select(RACER_HISTORY_COLUMNS).row(0) == (1, 0.25, 0.1, 1)
    with pytest.raises(ValueError, match="exploratory"):
        previous_day_history(target.with_columns(as_of_mode=pl.lit("strict")), finishes)


def test_strict_result_revisions_and_late_program_are_not_double_counted() -> None:
    tables = sample_tables()
    entries = build_race_dataset(tables, stadium_numbers=[24]).entries
    for name in ("race_results", "entry_results"):
        old = tables[name].filter(pl.col("race_id") == 101)
        for fetch in (1, 3):
            version = old.with_columns(pl.lit(fetch, dtype=pl.Int64).alias("fetch_id"))
            if name == "entry_results" and fetch == 3:
                version = version.with_columns((7 - pl.col("place_code")).alias("place_code"))
            tables[name] = pl.concat([tables[name], version])
    programs = tables["entry_programs"]
    late = programs.filter(pl.col("race_id") == 101).with_columns(
        pl.lit(4, dtype=pl.Int64).alias("fetch_id"),
        (pl.col("racer_number") + 100).alias("racer_number"),
    )
    tables["entry_programs"] = pl.concat([programs, late])
    actual = add_racer_history_features(entries, tables)
    assert actual.filter(pl.col("race_id") == 101)["racer_win_rate_5"].null_count() == 6
    later = actual.filter(pl.col("race_id") == 102).sort("entry_number")
    assert later["racer_win_rate_5"].to_list() == [0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("mode", ["strict", "exploratory"])
def test_partial_unlabeled_history_matches_full_dataset(mode: str) -> None:
    engine = create_engine("sqlite://")
    tables = trainable_split_tables(5, 2, 1)
    write_tables_to_sqlite(engine, tables)
    full = run_build_dataset(engine, CONFIG, as_of_mode=mode)
    day = date(2025, 3, 1)
    partial = run_build_dataset(
        engine, CONFIG, start_date=day, end_date=day, include_labels=False, as_of_mode=mode
    )
    assert partial.races.height == 2
    assert partial.features.equals(full.features.filter(pl.col("race_id").is_in([405, 406])))
    assert partial.features["racer_win_rate_5"].null_count() == 0
    if mode == "exploratory":
        assert partial.evaluation_counts["exploratory_bulk"] == 2
    else:
        assert partial.evaluation_counts["reconstructed_pre_deadline"] == 2


def test_empty_train_history_fails_before_fitting(tmp_path: Path) -> None:
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, trainable_split_tables(5, 2, 1))
    with pytest.raises(ValueError, match="no usable prior results"):
        run_train(engine, CONFIG, artifact_dir=tmp_path, as_of_mode="exploratory")
