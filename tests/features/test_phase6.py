"""Phase 6 feature modules on synthetic history. Not measured lift."""

from datetime import date, datetime

import polars as pl

from boatrace_predictor.datasets.builder import build_race_dataset
from boatrace_predictor.features.builder import build_features
from tests.fixtures.sample_tables import sample_tables

PHASE6_FLAGS = {
    "basic": True,
    "racer": True,
    "motor": True,
    "boat": True,
    "exhibition": True,
    "weather": True,
    "relative": True,
    "racer_history": True,
    "course": True,
    "original_exhibition": True,
    "start_timing": True,
    "tide": True,
    "meeting": True,
    "interaction": True,
    "comment": True,
}


def _history_tables() -> dict[str, pl.DataFrame]:
    tables = sample_tables()
    # Race 102 is later on the same day. Racers 4001-4006 also ran race 101.
    extra_results = tables["entry_results"].with_columns(
        pl.col("entry_number").alias("actual_course"),
        (0.12 + pl.col("entry_number") * 0.01).alias("actual_st"),
    )
    tables["entry_results"] = extra_results
    original_rows = []
    standing_rows = []
    comment_rows = []
    for race_id, fetch_id in ((101, 2), (102, 5)):
        for entry in range(1, 7):
            original_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "lap_time_sec": 36.0 + entry * 0.1,
                    "half_lap_time_sec": 18.0 + entry * 0.05,
                    "turn_time_sec": 5.5 + entry * 0.02,
                    "straight_time_sec": 7.1 + entry * 0.03,
                }
            )
            standing_rows.append(
                {
                    "race_id": race_id,
                    "racer_number": 4000 + entry,
                    "fetch_id": fetch_id,
                    "meeting_points": 10.0 - entry,
                    "meeting_rank": entry,
                }
            )
            comment_rows.append(
                {
                    "race_id": race_id,
                    "entry_number": entry,
                    "fetch_id": fetch_id,
                    "comment_score": 0.5 + entry * 0.01,
                }
            )
    # Late original exhibition after race 101 prediction must be ignored.
    for entry in range(1, 7):
        original_rows.append(
            {
                "race_id": 101,
                "entry_number": entry,
                "fetch_id": 3,
                "lap_time_sec": 30.0,
                "half_lap_time_sec": 15.0,
                "turn_time_sec": 4.0,
                "straight_time_sec": 6.0,
            }
        )
    tables["original_exhibitions"] = pl.DataFrame(original_rows)
    tables["meeting_standings"] = pl.DataFrame(standing_rows)
    tables["racer_comment_analyses"] = pl.DataFrame(comment_rows)
    tables["tide_observations"] = pl.DataFrame(
        {
            "stadium_number": [24, 24, 24],
            "fetch_id": [1, 2, 3],
            "observed_at_utc": [
                datetime(2024, 6, 1, 1, 0, 0),
                datetime(2024, 6, 1, 3, 0, 0),
                datetime(2024, 6, 1, 3, 40, 0),
            ],
            "tide_cm": [120.0, 135.0, 180.0],
        }
    )
    return tables


def test_phase6_history_uses_only_results_available_by_prediction() -> None:
    tables = _history_tables()
    built = build_race_dataset(tables, stadium_numbers=[24])
    features = build_features(built.entries, PHASE6_FLAGS, tables=tables)
    race_102 = features.frame.filter(pl.col("race_id") == 102).sort("entry_number")
    # Race 101 results use fetch 4 at 05:00, after race 102 prediction 03:55, so history stays null.
    assert race_102["racer_win_rate_5"].null_count() == 6

    early_results = tables["race_results"].with_columns(
        pl.when(pl.col("race_id") == 101).then(1).otherwise(pl.col("fetch_id")).alias("fetch_id")
    )
    early_entries = tables["entry_results"].with_columns(
        pl.when(pl.col("race_id") == 101).then(1).otherwise(pl.col("fetch_id")).alias("fetch_id")
    )
    tables["race_results"] = early_results
    tables["entry_results"] = early_entries
    rebuilt = build_features(
        build_race_dataset(tables, stadium_numbers=[24]).entries,
        PHASE6_FLAGS,
        tables=tables,
    )
    race_102_ready = rebuilt.frame.filter(pl.col("race_id") == 102).sort("entry_number")
    assert race_102_ready["racer_win_rate_5"].null_count() == 0
    assert race_102_ready["racer_win_rate_5"][0] == 1.0


def test_late_original_exhibition_and_tide_are_ignored() -> None:
    tables = _history_tables()
    built = build_race_dataset(tables, stadium_numbers=[24])
    features = build_features(built.entries, PHASE6_FLAGS, tables=tables)
    race_101 = features.frame.filter(pl.col("race_id") == 101).sort("entry_number")
    assert race_101["orig_lap_rank"].to_list() == [1, 2, 3, 4, 5, 6]
    assert race_101["tide_cm"].to_list() == [135.0] * 6
    assert race_101["comment_score"].null_count() == 0
    assert race_101["meeting_rank"].to_list() == [1, 2, 3, 4, 5, 6]
    assert race_101["inner_exhibition_st_diff"][0] is None


def test_current_race_results_are_not_history_features() -> None:
    tables = _history_tables()
    built = build_race_dataset(tables, stadium_numbers=[24], include_labels=False)
    features = build_features(built.entries, PHASE6_FLAGS, tables=tables)
    assert "finish_place" not in features.frame.columns
    assert "actual_st" not in features.frame.columns
    race_101 = features.frame.filter(pl.col("race_id") == 101)
    assert race_101["past_st_mean"].null_count() == 6
    _ = date(2024, 6, 1)
