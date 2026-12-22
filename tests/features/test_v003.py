from datetime import date
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.features.course import previous_day_course
from boatrace_predictor.features.schema import COURSE_COLUMNS, RACER_HISTORY_COLUMNS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v003_course.yaml")


def test_course_uses_prior_days_same_stadium_racer_and_actual_course() -> None:
    day = date(2025, 3, 3)
    past = pl.DataFrame(
        {
            "race_date": [date(2025, 3, 1)] * 2 + [date(2025, 3, 2)] * 6 + [day, date(2025, 3, 4)],
            "stadium_number": [24] * 4 + [12] + [24] * 5,
            "racer_number": [4001] * 5 + [4002] + [4001] * 4,
            "actual_course": [2, 2, 2, 3, 2, 2, 2, 2, 2, 2],
            "finish_place": [1, 2, 3, 1, 1, 1, 11, 1, 1, 1],
            "result_status": [None] * 7 + ["cancelled", None, None],
        }
    )
    target = pl.DataFrame(
        {
            "race_id": [20] * 3,
            "entry_number": [1, 2, 3],
            "racer_number": [4001] * 3,
            "exhibition_course": [2, 3, None],
        }
    ).with_columns(
        race_date=pl.lit(day),
        stadium_number=pl.lit(24, dtype=pl.Int64),
        as_of_mode=pl.lit("exploratory"),
    )
    result = previous_day_course(target, past.reverse()).select(COURSE_COLUMNS)
    assert result.rows() == [(1 / 3, 2 / 3), (1, 1), (None, None)]
    with pytest.raises(ValueError, match="exploratory"):
        previous_day_course(target.with_columns(as_of_mode=pl.lit("strict")), past)


@pytest.mark.parametrize("mode", ["strict", "exploratory"])
def test_course_only_partial_prediction_matches_training(mode: str) -> None:
    tables = trainable_split_tables(5, 2, 1)
    tables["entry_results"] = tables["entry_results"].with_columns(
        pl.when(pl.col("entry_number") == 2)
        .then(3)
        .otherwise(pl.col("entry_number"))
        .alias("actual_course")
    )
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, tables)
    full = run_build_dataset(engine, CONFIG, as_of_mode=mode)
    day = date(2025, 3, 1)
    partial = run_build_dataset(
        engine, CONFIG, as_of_mode=mode, start_date=day, end_date=day, include_labels=False
    )
    assert partial.features.equals(full.features.filter(pl.col("race_id").is_in([405, 406])))
    assert not set(RACER_HISTORY_COLUMNS).intersection(partial.features.columns)
    assert "actual_course" not in partial.features.columns
    assert partial.features["course_win_rate"][0] == 0.2
    assert partial.features["course_win_rate"][1] is None
    if mode == "exploratory":
        assert partial.evaluation_counts["exploratory_bulk"] == 2
        assert full.features.head(30)["course_win_rate"].null_count() == 30
    else:
        assert partial.evaluation_counts["reconstructed_pre_deadline"] == 2
        assert full.features.head(6)["course_win_rate"].null_count() == 6


def test_missing_actual_course_stops_training(tmp_path: Path) -> None:
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, trainable_split_tables(5, 2, 1))
    with pytest.raises(ValueError, match="course has no usable"):
        run_train(engine, CONFIG, artifact_dir=tmp_path, as_of_mode="exploratory")
