from pathlib import Path

import polars as pl
import pytest
from sqlalchemy import create_engine

from boatrace_predictor import notebook
from boatrace_predictor.evaluation.importance_report import importance_report
from boatrace_predictor.feature_comparison import Comparison
from boatrace_predictor.pipelines.build_dataset import run_build_dataset
from boatrace_predictor.pipelines.train import run_train
from tests.fixtures.sample_tables import trainable_split_tables, write_tables_to_sqlite


def test_notebook_local_replay(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(notebook, "OUTPUT", tmp_path / "runs")
    db = create_engine("sqlite://")
    write_tables_to_sqlite(db, trainable_split_tables())
    data = tmp_path / "data"
    built = run_build_dataset(
        db, Path("configs/experiments/v008_weather.yaml"), output_dir=data, as_of_mode="exploratory"
    )
    # Emulate later collection on fixture races for the historical notebook.
    races = built.races.with_columns(evaluation_kind=pl.lit("exploratory_bulk"))
    races.write_parquet(data / "races.parquet")
    pay = tmp_path / "payouts.csv"
    races.select(
        "race_id",
        "race_date",
        combination=pl.concat_str("first_place", "second_place", "third_place", separator="-"),
        amount_yen=pl.lit(700),
        refund_entries=pl.lit("[]"),
        fetch_id=pl.lit(1),
    ).write_csv(pay)
    engine, payouts = notebook.local_payouts(pay)
    cfg, directory, target = notebook.prepare("v008", {"n_estimators": 3, "n_jobs": 1}, 42, data)
    trained = run_train(engine, cfg, artifact_dir=notebook.OUTPUT, dataset_dir=directory)
    report = importance_report(trained.run_dir)
    for i, stage in enumerate(("first", "second", "third")):
        rows = report.filter(pl.col("stage") == stage)
        assert rows.height == 44 + i
        assert rows["label"].n_unique() == rows.height
        assert rows.filter(pl.col("label") == pl.col("feature")).is_empty()
        assert rows["gain"].is_sorted(descending=True)
        expected = 100 if rows["gain"].sum() else 0
        assert rows["gain_pct"].sum() == pytest.approx(expected)
        assert rows["splits"].min() >= 0
    for split in ("validation", "test"):
        metrics, bets = notebook.evaluate_split(engine, trained, data, target, payouts, split)
        assert metrics["race_count"] == len(bets) > 0
        assert bets["payout_yen"].sum() == bets["hit"].sum() * 700
    assert (trained.run_dir / "metrics_validation.json").exists()
    assert (trained.run_dir / "metrics_test.json").exists()
    comparison = Comparison("v008", pay, {"n_estimators": 3, "n_jobs": 1}, dataset=data)
    for invalid in ([], ["race_id"], ["actual_st"], ["age", "age"], ["conditioned_first"]):
        with pytest.raises(ValueError):
            comparison.compare(invalid)
    assert not comparison.models
    result, csv = comparison.compare(["age", "rank_number"], gap=1)
    assert csv.exists()
    assert result["columns"].to_list() == [44, 44, 2, 2]
    assert result["features"][-1] == "rank_number,age"
    assert result["return_pct"][-1] is None
    assert result["delta_return_pct"][-1] is None
    assert result["delta_return_pct"][2] == pytest.approx(
        result["return_pct"][2] - result["return_pct"][0]
    )
    subset = comparison.models["rank_number", "age"]
    assert set(importance_report(subset.run_dir)["feature"]) == {
        "rank_number",
        "age",
        "conditioned_first",
        "conditioned_second",
    }
    repeat, _ = comparison.compare(["rank_number", "age"], low=0, high=None)
    assert repeat["run_id"].equals(result["run_id"])
    assert repeat["bets"][3] == repeat["bets"][2]
    assert len(comparison.scores) == 2
    test, _ = comparison.compare(["age", "rank_number"], split="test")
    assert test["run_id"].equals(result["run_id"])
    assert len(comparison.scores) == 4
    with pytest.raises(ValueError, match="期間"):
        races.with_columns(split=pl.lit("test")).write_parquet(data / "races.parquet")
        notebook.prepare("v008", {}, 42, data)
