from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor import notebook
from boatrace_predictor.features.derived import DERIVED_LABELS, add_derived_features
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite


def boats():
    return pl.DataFrame(
        {
            "race_id": [1] * 6,
            "entry_number": range(1, 7),
            "exhibition_course": [1, 3, 2, 4, 6, 5],
            "national_win_rate": [6.0, 7.0, 4.0, 3.0, 5.0, 2.0],
            "local_win_rate": [0.0, 8.0, 5.0, 6.0, 7.0, 6.0],
            "average_st": [0.17, 0.14, 0.15, 0.19, 0.16, 0.18],
            "exhibition_st": [None, -0.02, 0.0, 0.1, 0.1, 0.2],
            "national_top_2_percent": [35.0] * 6,
            "national_top_3_percent": [56.0] * 6,
        }
    )


def test_derived_direction_order_and_race_isolation():
    frame = boats()
    other = frame.with_columns(race_id=2, national_win_rate=9.0, average_st=0.1)
    rows = add_derived_features(pl.concat([frame, other], how="vertical_relaxed").reverse())
    race = rows.filter(pl.col("race_id") == 1).sort("entry_number")
    assert race.select(list(DERIVED_LABELS)).row(1) == pytest.approx(
        (1.0, 21.0, -1.0, -0.16, 1.0, 0.01, 2.0, 0.02)
    )
    assert race["inside_win_margin"][0] is None
    assert race["outside_st_margin"][4] is None
    assert race["local_national_win_diff"][0] is None
    assert race["exhibition_st_delta"][0] is None


@pytest.mark.parametrize("bad_lane", [None, 2, 7])
def test_ambiguous_courses_and_missing_statistics(bad_lane):
    frame = boats().with_columns(
        exhibition_course=pl.when(pl.col("entry_number") == 1)
        .then(bad_lane)
        .otherwise(pl.col("exhibition_course")),
        average_st=0.0,
        actual_st=0.17,
        actual_course=pl.col("entry_number"),
    )
    result = add_derived_features(frame)
    for name in list(DERIVED_LABELS)[3:]:
        assert result[name].null_count() == 6
    minimal = add_derived_features(frame.select("race_id", "entry_number"))
    assert minimal.select(list(DERIVED_LABELS)).null_count().row(0) == (6,) * 8


def test_saved_data_and_inference_match(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(notebook, "OUTPUT", tmp_path / "runs")
    db = create_engine("sqlite://")
    write_tables_to_sqlite(db, trainable_split_tables())
    data = tmp_path / "v008"
    configs = Path("configs/experiments")
    old = run_build_dataset(
        db, configs / "v008_weather.yaml", output_dir=data, as_of_mode="exploratory"
    )
    old.races.with_columns(evaluation_kind=pl.lit("exploratory_bulk")).write_parquet(
        data / "races.parquet"
    )
    _, new, _ = notebook.prepare("v011", {}, 42, data)
    saved = pl.read_parquet(new / "features.parquet")
    assert saved.width == 53
    assert saved.select(old.features.columns).equals(old.features)
    assert pl.read_parquet(data / "features.parquet").equals(old.features)
    for labels in (True, False):
        built = run_build_dataset(
            db, configs / "v011_derived.yaml", as_of_mode="exploratory", include_labels=labels
        )
        assert built.features.equals(saved)
