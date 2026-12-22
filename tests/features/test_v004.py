from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.features.motor_history import previous_day_motor
from boatrace_predictor.features.schema import MOTOR_HISTORY_COLUMNS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v004_motor.yaml")


def test_bulk_motor_resets_at_fleet_change_and_excludes_target_day() -> None:
    start = date(2025, 6, 22)
    rows = pl.DataFrame(
        {
            "race_date": [start + timedelta(days=d) for d in [-1, 0, 0, 1, 1, 2]],
            "race_number": [1, 1, 2, 1, 2, 1],
            "race_id": range(6),
            "national_top_2_percent": [10, 20, 60, 90, 80, 70],
            "finish_place": [1, 1, 3, 1, 11, 2],
        }
    ).with_columns(
        stadium_number=24,
        motor_number=12,
        entry_number=1,
        motor_id=None,
        result_status=None,
        as_of_mode=pl.lit("exploratory"),
    )
    rates = previous_day_motor(rows, rows.reverse()).select(MOTOR_HISTORY_COLUMNS)
    assert rates.head(3).rows() == [(None, None)] * 3
    assert rates.row(3) == pytest.approx((0.5, 0.1))
    assert rates.row(4) == pytest.approx((0.5, 0.1))
    assert rates.row(5) == pytest.approx((2 / 3, 0.1))
    other = rows.with_columns(stadium_number=12)
    assert previous_day_motor(other, other)["motor_top2_rate_20"].null_count() == 6
    with pytest.raises(ValueError, match="exploratory"):
        previous_day_motor(rows.with_columns(as_of_mode=pl.lit("strict")), rows)


def test_last_twenty_valid_finishes_with_distinct_ids() -> None:
    rows = pl.DataFrame(
        {
            "race_id": range(23),
            "race_date": [date(2024, 8, 1) + timedelta(days=i) for i in range(23)],
            "motor_id": [1] * 22 + [2],
            "finish_place": [1] + [3] * 22,
        }
    ).with_columns(
        motor_number=7,
        stadium_number=24,
        entry_number=1,
        race_number=1,
        national_top_2_percent=30,
        result_status=None,
        as_of_mode=pl.lit("exploratory"),
    )
    rates = previous_day_motor(rows, rows).select(MOTOR_HISTORY_COLUMNS)
    assert rates.row(20) == pytest.approx((0.05, -0.25))
    assert rates.row(21) == pytest.approx((0, -0.30))
    assert rates.row(22) == (None, None)


@pytest.mark.parametrize("mode", ["strict", "exploratory"])
def test_motor_matches_across_drivers_and_partial_ranges(mode: str) -> None:
    tables = trainable_split_tables(5, 2, 1)
    # All dates belong to different fleet years. Strict relies solely on collector IDs.
    tables["entry_programs"] = tables["entry_programs"].with_columns(
        motor_id=pl.col("entry_number") + 100,
        racer_number=pl.col("racer_number") + pl.col("race_id") * 10,
    )
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, tables)
    full = run_build_dataset(engine, CONFIG, as_of_mode=mode)
    day = date(2025, 3, 1)
    partial = run_build_dataset(
        engine, CONFIG, start_date=day, end_date=day, include_labels=False, as_of_mode=mode
    )
    assert partial.features.equals(full.features.filter(pl.col("race_id").is_in([405, 406])))
    assert partial.features.select(MOTOR_HISTORY_COLUMNS).row(0) == pytest.approx((1, 0.6))
    assert "motor_id" not in partial.features.columns
    if mode == "exploratory":
        assert partial.evaluation_counts["exploratory_bulk"] == 2
        assert full.features.head(30)["motor_top2_rate_20"].null_count() == 30


def test_strict_does_not_infer_generations_from_numbers(tmp_path: Path) -> None:
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, trainable_split_tables(5, 2, 1))
    with pytest.raises(ValueError, match="motor_history has no usable"):
        run_train(engine, CONFIG, artifact_dir=tmp_path)
