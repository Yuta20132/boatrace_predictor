from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.features.schema import COMMENT_ANALYSIS_COLUMNS
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite
from tests.repositories.test_snapshot_live_schema import _live_engine

CONFIG = Path("configs/experiments/v009_comment.yaml")


def test_daily_comment_uses_latest_eligible_analysis_for_same_racer() -> None:
    engine = _live_engine()
    with engine.begin() as conn:
        conn.exec_driver_sql(
            "UPDATE racer_comments SET race_id=NULL, comment_type='update', published_at_utc=NULL"
        )
        for model, score, time in [("current", 2, "03:25:00"), ("late", -2, "03:25:01")]:
            conn.exec_driver_sql(
                """
            INSERT INTO racer_comment_analyses VALUES(62,0,?,'hash',?,NULL,0,1,?)
            """,
                (model, score, "2024-06-01 " + time),
            )
    for labels in (True, False):
        result = run_build_dataset(engine, CONFIG, include_labels=labels)
        race = result.features.filter(pl.col("race_id") == 101)
        assert race.columns[-4:] == COMMENT_ANALYSIS_COLUMNS
        assert race.select(COMMENT_ANALYSIS_COLUMNS).rows() == [(2, None, 0, 1)] + [(None,) * 4] * 5


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE racer_comments SET comment_type='post_race'",
        "UPDATE racer_comments SET published_at_utc='2024-06-01 03:25:01'",
        "UPDATE racer_comment_analyses SET analyzed_at_utc='2024-06-01 03:25:01'",
        "UPDATE source_fetches SET available_at_utc='2024-06-01 03:25:01' WHERE id=62",
        "UPDATE source_fetches SET fetched_at_utc='2024-06-01 03:25:01' WHERE id=62",
        "UPDATE racer_comments SET stadium_number=12",
        "UPDATE racer_comments SET race_id=NULL,page_date='2024-05-31'",
    ],
)
def test_ineligible_comment_is_excluded(sql: str) -> None:
    engine = _live_engine()
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)
    result = run_build_dataset(engine, CONFIG)
    race = result.features.filter(pl.col("race_id") == 101)
    assert len(race) == 6
    assert race.select(COMMENT_ANALYSIS_COLUMNS).null_count().row(0) == (6,) * 4


def test_empty_training_comments_cannot_produce_v009_model(tmp_path: Path) -> None:
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, trainable_split_tables())
    with pytest.raises(ValueError, match="comment_analysis has no usable scores"):
        run_train(engine, CONFIG, artifact_dir=tmp_path)


def test_training_requires_scores_in_train_even_if_validation_has_data(tmp_path: Path) -> None:
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, trainable_split_tables())
    for fetch, day in [(31, "2025-03-01"), (30, "2024-06-01")]:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                """
                INSERT INTO racer_comments
                (fetch_id,item_index,stadium_number,racer_number,page_date,comment_type,body)
                VALUES (?,0,24,4001,?,'before_race','fixture')
            """,
                (fetch, day),
            )
            conn.exec_driver_sql(
                """
                INSERT INTO racer_comment_analyses VALUES(?,0,'fixture','hash',0,NULL,NULL,NULL,?)
            """,
                (fetch, day + " 02:01:00"),
            )
        if fetch == 31:
            with pytest.raises(ValueError, match="comment_analysis has no usable scores"):
                run_train(engine, CONFIG, artifact_dir=tmp_path)
    trained = run_train(engine, CONFIG, artifact_dir=tmp_path)
    assert (trained.run_dir / "features.json").is_file()
