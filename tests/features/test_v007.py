from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.features.interaction import add_interaction_features
from boatrace_predictor.features.schema import INTERACTION_COLUMNS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from tests.fixtures.sample_tables import sample_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v007_interaction.yaml")


def test_neighbors_follow_exhibition_order_and_exclude_self() -> None:
    rows = pl.DataFrame(
        {
            "race_id": [10, 11, 10, 10, 11],
            "entry_number": [1, 1, 2, 3, 2],
            "exhibition_course": [2, 1, 3, 1, 2],
            "exhibition_st": [0.12, 0.2, 0.18, -0.01, None],
            "average_st": [0.16, 0.1, 0.15, 0.17, 0.14],
            "national_win_rate": [7.0, 8.0, 6.0, 5.0, 8.0],
        }
    )
    out = add_interaction_features(rows)
    assert out.select(INTERACTION_COLUMNS).row(0) == pytest.approx(
        (0.13, -0.06, -0.01, 0.01, -2.0, -1.0, -1.0)
    )
    assert out["best_rival_win_rate_diff"].to_list() == [-1.0, 0.0, 1.0, 2.0, 0.0]
    assert out["inner_exhibition_st_diff"][1] is None
    assert out["outer_exhibition_st_diff"][1] is None
    assert out["outer_average_st_diff"][1] == pytest.approx(-0.04)
    assert out["outer_win_rate_diff"][2] is None
    assert out["inner_win_rate_diff"][3] is None


@pytest.mark.parametrize("lanes", [[1, None, 3, None], [1, 2, 2, 3], [0, 1, 6, 7]])
def test_no_neighbor_across_missing_or_ambiguous_courses(lanes: list[int | None]) -> None:
    entries = pl.DataFrame(
        {
            "exhibition_course": lanes,
            "national_win_rate": [5.0, None, None, None],
            "race_id": [1] * 4,
            "entry_number": [1, 2, 3, 4],
            "exhibition_st": [0.1] * 4,
            "average_st": [0.2] * 4,
            "actual_course": [1, 2, 3, 4],
        }
    )
    result = add_interaction_features(entries).select(INTERACTION_COLUMNS)
    assert result.null_count().row(0) == (4,) * len(INTERACTION_COLUMNS)


def test_strict_without_labels_matches_training_and_excludes_late_preview() -> None:
    tables = sample_tables()
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, tables)
    training = run_build_dataset(engine, CONFIG)
    tables["entry_previews"] = tables["entry_previews"].filter(pl.col("fetch_id") != 3)
    other = create_engine("sqlite://")
    write_tables_to_sqlite(other, tables)
    inference = run_build_dataset(other, CONFIG, include_labels=False)
    assert training.features.equals(inference.features)
    assert training.features.columns[-7:] == INTERACTION_COLUMNS
    assert training.features["inner_exhibition_st_diff"].count() > 0
    assert "actual_st" not in training.features.columns
