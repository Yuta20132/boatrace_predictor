"""Auxiliary model wiring on synthetic rows. Not generation-aware performance."""

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from boatrace_predictor.models.entry_course.predictor import EntryCoursePredictor
from boatrace_predictor.models.motor.evaluator import evaluate_motors
from boatrace_predictor.models.start_timing.predictor import StartTimingPredictor, start_timing_mae
from boatrace_predictor.training.auxiliary import (
    AuxiliaryTimeCutError,
    attach_auxiliary_scores,
    require_trained_before,
)


def _aux_frame(race_count: int = 12) -> pl.DataFrame:
    rows = []
    for race_id in range(1, race_count + 1):
        for boat in range(1, 7):
            rows.append(
                {
                    "race_id": race_id,
                    "entry_number": boat,
                    "race_date": date(2024, 6, 1) if race_id <= 8 else date(2025, 3, 1),
                    "exhibition_course": boat,
                    "exhibition_st": 0.10 + boat * 0.01,
                    "exhibition_time_sec": 6.7 + boat * 0.01,
                    "average_st": 0.16,
                    "actual_st": 0.11 + boat * 0.01,
                    "actual_course": boat,
                    "motor_top_2_percent": 35.0,
                    "national_win_rate": 6.0,
                    "motor_id": None,
                    "motor_number": 10 + boat,
                }
            )
    return pl.DataFrame(rows)


def test_motor_evaluator_does_not_invent_generation_scores() -> None:
    scored = evaluate_motors(_aux_frame(2))
    assert scored["motor_generation_id"].null_count() == scored.height
    assert scored["motor_generation_score"].null_count() == scored.height
    assert scored["motor_published_top2"].null_count() == 0
    assert scored["motor_driver_adjust"][0] == 29.0


def test_start_timing_and_course_models_round_trip(tmp_path: Path) -> None:
    frame = _aux_frame()
    st_model = StartTimingPredictor.train(
        frame,
        frame["actual_st"].to_list(),
        seed=42,
    )
    predicted = st_model.predict(frame)
    assert predicted.shape[0] == frame.height
    assert start_timing_mae(predicted, frame["actual_st"].to_list()) >= 0
    st_model.save(tmp_path / "st.txt")
    reloaded = StartTimingPredictor.load(tmp_path / "st.txt")
    assert abs(float(reloaded.predict(frame.head(1))[0]) - float(predicted[0])) < 1e-9

    course_model = EntryCoursePredictor.train(frame, frame["actual_course"].to_list(), seed=42)
    courses = course_model.predict(frame.head(6))
    assert all(1 <= course <= 6 for course in courses)
    course_model.save(tmp_path / "course.txt")
    assert EntryCoursePredictor.load(tmp_path / "course.txt").predict(frame.head(6)) == courses


def test_auxiliary_outputs_require_earlier_training_period() -> None:
    frame = _aux_frame()
    with pytest.raises(AuxiliaryTimeCutError):
        require_trained_before(date(2024, 12, 31), date(2024, 6, 1))
    require_trained_before(date(2024, 12, 31), date(2025, 3, 1))
    later = frame.filter(pl.col("race_date") == date(2025, 3, 1))
    scores = later.select("race_id", "entry_number").with_columns(pl.lit(0.15).alias("pred_st"))
    attached = attach_auxiliary_scores(
        later,
        scores,
        model_train_end=date(2024, 12, 31),
        score_columns=["pred_st"],
    )
    assert attached["pred_st"].null_count() == 0
    with pytest.raises(AuxiliaryTimeCutError):
        attach_auxiliary_scores(
            frame,
            frame.select("race_id", "entry_number").with_columns(pl.lit(0.15).alias("pred_st")),
            model_train_end=date(2024, 12, 31),
            score_columns=["pred_st"],
        )
