"""Parquet reload, unlabeled assembly, status fixtures, and empty SQLite checks."""

from datetime import date, datetime
from pathlib import Path

import polars as pl
from sqlalchemy import create_engine

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.datasets.loader import load_processed_dataset
from boatrace_predictor.features.builder import build_features
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.build_inference import run_build_inference_dataset
from tests.fixtures.sample_tables import (
    empty_collector_tables,
    sample_tables,
    status_condition_tables,
    write_tables_to_sqlite,
)

CONFIG = Path("configs/experiments/v001_baseline.yaml")
V001_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
}


def test_parquet_loader_round_trips_pipeline_output(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    written = run_build_dataset(engine, CONFIG, output_dir=tmp_path / "processed")
    loaded = load_processed_dataset(tmp_path / "processed")
    assert loaded.entries.height == written.entries.height
    assert loaded.races.height == written.races.height
    assert loaded.features.height == written.features.height
    assert loaded.exclusions["race_count"] == written.races.height
    assert loaded.features["race_id"].to_list() == written.features["race_id"].to_list()


def test_unlabeled_inference_assembly_omits_finish_labels() -> None:
    labeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=True)
    unlabeled = build_race_dataset(sample_tables(), stadium_numbers=[24], include_labels=False)
    assert "finish_place" in labeled.entries.columns
    assert "finish_place" not in unlabeled.entries.columns
    race_101 = unlabeled.races.filter(pl.col("race_id") == 101)
    assert race_101["is_predictable"][0] is True
    assert race_101["is_trainable"][0] is False
    assert race_101["first_place"][0] is None
    features = build_features(unlabeled.entries, V001_FLAGS)
    labeled_features = build_features(labeled.entries, V001_FLAGS)
    assert features.feature_columns == labeled_features.feature_columns
    assert features.frame.filter(pl.col("race_id") == 101).height == 6


def test_pipeline_inference_path_writes_unlabeled_rows(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    result = run_build_inference_dataset(engine, CONFIG, output_dir=tmp_path / "infer")
    assert result.entries.height > 0
    assert "finish_place" not in result.entries.columns
    loaded = load_processed_dataset(tmp_path / "infer")
    assert loaded.entries.height == result.entries.height


def test_cancelled_and_withdrawn_races_are_excluded() -> None:
    result = build_race_dataset(
        status_condition_tables(),
        stadium_numbers=[24],
        include_labels=True,
    )
    reasons = {
        int(row["race_id"]): row["exclusion_reason"] for row in result.races.iter_rows(named=True)
    }
    assert reasons[105] == "cancelled"
    assert reasons[106] == "withdrawn"
    assert result.exclusion_counts["cancelled"] == 1
    assert result.exclusion_counts["withdrawn"] == 1
    withdrawn = result.races.filter(pl.col("race_id") == 106)
    assert withdrawn["withdrawn_entries"].to_list() == [[6]]
    assert withdrawn["is_predictable"][0] is False


def test_deadline_change_updates_prediction_time() -> None:
    result = build_race_dataset(status_condition_tables(), stadium_numbers=[24])
    race_102 = result.races.filter(pl.col("race_id") == 102)
    assert race_102["deadline_changed"][0] is True
    assert race_102["closed_at_utc_first"][0] == datetime(2024, 6, 1, 4, 0, 0)
    assert race_102["closed_at_utc"][0] == datetime(2024, 6, 1, 4, 20, 0)
    assert race_102["prediction_at_utc"][0] == datetime(2024, 6, 1, 4, 15, 0)


def test_optional_date_range_limits_pipeline_races(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, sample_tables())
    result = run_build_dataset(
        engine,
        CONFIG,
        output_dir=tmp_path / "window",
        start_date=date(2024, 6, 1),
        end_date=date(2024, 6, 1),
    )
    race_ids = set(result.races["race_id"].to_list())
    assert race_ids == {101, 102}
    written = (tmp_path / "window" / "exclusions.json").read_text(encoding="utf-8")
    assert '"start_date": "2024-06-01"' in written
    assert '"end_date": "2024-06-01"' in written


def test_empty_sqlite_tables_produce_zero_races(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, empty_collector_tables())
    result = run_build_dataset(engine, CONFIG, output_dir=tmp_path / "empty")
    assert result.races.height == 0
    assert result.entries.height == 0
    assert result.features.height == 0
    assert result.exclusion_counts["eligible_trainable"] == 0


def test_v001_features_build_when_motor_and_boat_ids_are_null() -> None:
    tables = sample_tables()
    assert tables["entry_programs"]["motor_id"].null_count() == tables["entry_programs"].height
    assert tables["entry_programs"]["boat_id"].null_count() == tables["entry_programs"].height
    entries = build_race_dataset(tables, stadium_numbers=[24]).entries
    features = build_features(entries, V001_FLAGS)
    race_101 = features.frame.filter(pl.col("race_id") == 101)
    assert race_101.height == 6
    assert race_101["motor_top_2_percent"].null_count() == 0
    assert race_101["boat_top_2_percent"].null_count() == 0
