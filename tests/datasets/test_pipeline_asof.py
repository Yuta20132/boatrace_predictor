"""Pipeline as-of mode selection against SQLite fixtures."""

from pathlib import Path

from sqlalchemy import create_engine

from boatrace_predictor.datasets.modes import EVALUATION_EXPLORATORY, EVALUATION_RECONSTRUCTED
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from tests.fixtures.sample_tables import (
    bulk_historical_tables,
    bulk_missing_result_tables,
    write_tables_to_sqlite,
)

CONFIG = Path("configs/experiments/v001_baseline.yaml")


def test_pipeline_historical_default_and_point_in_time_override(tmp_path: Path) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, bulk_historical_tables())

    strict = run_build_dataset(
        engine,
        CONFIG,
        output_dir=tmp_path / "strict",
        as_of_mode="point_in_time",
    )
    default = run_build_dataset(engine, CONFIG, output_dir=tmp_path / "default")
    exploratory = run_build_dataset(
        engine,
        CONFIG,
        output_dir=tmp_path / "exploratory",
        as_of_mode="exploratory",
    )

    assert strict.as_of_mode == "strict"
    assert strict.evaluation_counts[EVALUATION_EXPLORATORY] == 0
    assert strict.races.filter(strict.races["race_id"] == 301)["exclusion_reason"][0] == (
        "missing_deadline"
    )
    bulk_strict = strict.features.filter(strict.features["race_id"] == 301)
    assert bulk_strict["national_win_rate"].null_count() == bulk_strict.height

    assert default.as_of_mode == "exploratory"
    assert default.evaluation_counts[EVALUATION_EXPLORATORY] == 1
    assert exploratory.as_of_mode == "exploratory"
    assert exploratory.evaluation_counts[EVALUATION_EXPLORATORY] == 1
    assert exploratory.evaluation_counts[EVALUATION_RECONSTRUCTED] >= 1
    bulk_features = exploratory.features.filter(exploratory.features["race_id"] == 301)
    assert bulk_features["national_win_rate"].null_count() == 0
    assert bulk_features["wind_speed_mps"].to_list() == [4] * 6
    written = (tmp_path / "exploratory" / "exclusions.json").read_text(encoding="utf-8")
    assert '"as_of_mode": "exploratory"' in written
    assert EVALUATION_EXPLORATORY in written
    assert (tmp_path / "exploratory" / "features.parquet").exists()


def test_pipeline_exploratory_completes_when_later_race_is_missing_result(
    tmp_path: Path,
) -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    write_tables_to_sqlite(engine, bulk_missing_result_tables(completed_races=120))
    result = run_build_dataset(
        engine,
        CONFIG,
        output_dir=tmp_path / "exploratory-missing-result",
        as_of_mode="exploratory",
    )
    reasons = result.races.sort("race_id")["exclusion_reason"].to_list()
    assert reasons[:120] == [None] * 120
    assert reasons[-1] == "missing_result"
    assert result.exclusion_counts["missing_result"] == 1
    assert result.features.height == result.entries.height
    written = (tmp_path / "exploratory-missing-result" / "exclusions.json").read_text(
        encoding="utf-8"
    )
    assert '"missing_result": 1' in written
    assert (tmp_path / "exploratory-missing-result" / "features.parquet").exists()
