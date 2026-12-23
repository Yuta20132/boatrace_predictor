import json
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.predict import run_predict
from boatrace_predictor.pipelines.predict_job import run_predict_job
from boatrace_predictor.pipelines.train import run_train
from boatrace_predictor.training.auxiliary import AuxiliaryTimeCutError
from boatrace_predictor.training.start_timing import SCORE, fit_start_timing, score_start_timing
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite

CONFIG = Path("configs/experiments/v006_start_timing.yaml")


def test_fold_excludes_current_quarter_and_late_revisions(tmp_path: Path) -> None:
    entries = pl.DataFrame(
        {
            "race_id": [1, 2, 3],
            "entry_number": [1] * 3,
            "race_date": [date(2024, 1, 1), date(2024, 4, 1), date(2025, 1, 1)],
            "prediction_at_utc": [datetime(2024, 1, 1), datetime(2024, 4, 1), datetime(2025, 1, 1)],
            "split": ["train", "train", "validation"],
        }
    )
    features = entries.select("race_id", "entry_number").with_columns(
        exhibition_st=0.12, exhibition_time_sec=6.8, average_st=0.18
    )
    labels = pl.DataFrame(
        {
            "race_id": [1, 1, 2, 3],
            "entry_number": [1] * 4,
            "fetch_id": [1, 2, 3, 4],
            "actual_st": [0.1, 0.3, 0.5, 0.9],
            "result_status": ["confirmed"] * 4,
            "available_at_utc": [
                datetime(2024, 1, 2),
                datetime(2024, 3, 31, 15),
                datetime(2024, 4, 2),
                datetime(2024, 1, 1),
            ],
        }
    )
    with pytest.raises(ValueError, match="no prior-quarter"):
        fit_start_timing(
            entries, features, labels, date(2024, 12, 31), "strict", 42, tmp_path / "one"
        )

    def two_boats(frame: pl.DataFrame) -> pl.DataFrame:
        return pl.concat([frame, frame.with_columns(entry_number=pl.lit(2, dtype=pl.Int64))])

    entries, features, labels = map(two_boats, (entries, features, labels))
    scores = fit_start_timing(
        entries, features, labels, date(2024, 12, 31), "strict", 42, tmp_path / "models"
    )
    assert scores[SCORE][0] is None
    assert scores[SCORE][1] == pytest.approx(0.1)
    assert scores[SCORE][2] == pytest.approx(0.4)
    assert "actual_st" not in scores.columns
    with pytest.raises(AuxiliaryTimeCutError):
        score_start_timing(features, tmp_path / "models", date(2024, 12, 31))
    late = labels.with_columns(available_at_utc=pl.lit(datetime(2026, 1, 1)))
    with pytest.raises(ValueError, match="no prior-quarter"):
        fit_start_timing(
            entries, features, late, date(2024, 12, 31), "strict", 42, tmp_path / "models"
        )
    bulk = fit_start_timing(
        entries, features, late, date(2024, 12, 31), "exploratory", 42, tmp_path / "bulk"
    )
    assert bulk[SCORE][1] == pytest.approx(0.3)


def test_saved_start_model_predicts_without_labels(tmp_path: Path) -> None:
    tables = trainable_split_tables(10, 2, 2)
    tables["races"] = tables["races"].with_columns(
        pl.when(pl.col("id").is_between(405, 409))
        .then(pl.lit(date(2024, 9, 1)))
        .otherwise(pl.col("race_date"))
        .alias("race_date")
    )
    tables["entry_results"] = tables["entry_results"].with_columns(
        actual_st=pl.col("entry_number") * 0.03
    )
    engine = create_engine("sqlite://")
    write_tables_to_sqlite(engine, tables)
    data = run_build_dataset(
        engine, CONFIG, output_dir=tmp_path / "dataset", as_of_mode="exploratory"
    )
    assert "actual_st" not in data.features.columns
    run = run_train(
        engine, CONFIG, dataset_dir=data.output_dir, artifact_dir=tmp_path, as_of_mode="exploratory"
    )
    models = run.run_dir / "models"
    assert json.loads((models / "start_timing.json").read_text())["training_rows"] == 60
    params = dict(stadium=24, race_date=date(2026, 2, 1), race_number=1, config_path=CONFIG)
    prediction = run_predict(engine, run.experiment, run.run_id, artifact_dir=tmp_path, **params)
    tables["entry_results"] = tables["entry_results"].head(0)
    job = run_predict_job(tables=tables, model_dir=models, **params)
    assert prediction.as_of_mode == "strict"
    assert len(job.probabilities) == 120
    assert job.probabilities == prediction.probabilities
