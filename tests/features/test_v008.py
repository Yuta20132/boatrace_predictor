from math import cos, hypot, pi, sin
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.features.schema import WIND_COMPONENT_COLUMNS
from boatrace_predictor.features.weather import add_wind_components
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v008_weather.yaml")


def test_start_line_axes_and_speed() -> None:
    rows = pl.DataFrame({"wind_direction_number": range(1, 18), "wind_speed_mps": [4] * 16 + [0]})
    components = add_wind_components(rows).select(WIND_COMPONENT_COLUMNS).rows()
    assert components[::4] == [(0, 4), (4, 0), (0, -4), (-4, 0), (0, 0)]
    assert components[2] == pytest.approx((8**0.5, 8**0.5))
    for pair in components[:-1]:
        assert hypot(*pair) == pytest.approx(4)


def test_missing_and_invalid_wind_stay_unknown() -> None:
    rows = pl.DataFrame(
        {
            "wind_direction_number": [None, 0.0, 1.5, 18.0, 17.0, 1.0, 1.0, 1.0],
            "wind_speed_mps": [0.0, 4.0, 4.0, 4.0, 4.0, None, -1.0, float("inf")],
        }
    )
    for frame in (rows, rows.drop("wind_speed_mps"), rows.drop("wind_direction_number")):
        components = add_wind_components(frame).select(WIND_COMPONENT_COLUMNS)
        assert components.null_count().row(0) == (len(frame), len(frame))


@pytest.mark.parametrize("preview_fetch", [2, 3])
def test_only_timely_preview_in_training_and_inference(preview_fetch: int) -> None:
    tables = sample_tables()
    tables["race_weather"] = tables["race_weather"].with_columns(
        fetch_id=pl.when(pl.col("fetch_id") == 2)
        .then(preview_fetch)
        .when(pl.col("fetch_id") == 4)
        .then(1)
        .otherwise(pl.col("fetch_id"))
    )
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, tables)
    for labels in (True, False):
        built = run_build_dataset(engine, CONFIG, include_labels=labels)
        pairs = built.features.filter(built.entries["race_id"] == 101).select(
            WIND_COMPONENT_COLUMNS
        )
        assert len(pairs) == 6
        if preview_fetch == 2:
            for pair in pairs.rows():
                assert pair == pytest.approx((3 * cos(pi / 8), 3 * sin(pi / 8)))
        else:
            assert pairs.null_count().row(0) == (6, 6)
