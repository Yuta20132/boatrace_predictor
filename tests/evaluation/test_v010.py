import json
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from boatrace_predictor.models.finish_order.trifecta import trifecta_combinations
from boatrace_predictor.pipelines.ensemble import KIND, combine_saved, run_ensemble


def races():
    return pl.DataFrame(
        dict(
            race_id=[1, 2],
            race_date=[date(2025, 1, 1), date(2026, 1, 1)],
            prediction_at_utc=[datetime(2025, 1, 1, 5), datetime(2026, 1, 1, 5)],
            evaluation_kind=[KIND] * 2,
            is_trainable=[True] * 2,
            first_place=[1, 1],
            second_place=[2, 2],
            third_place=[4, 4],
            split=["validation", "test"],
        )
    )


def member(name, idx):
    combos = pl.DataFrame(
        trifecta_combinations(), schema=["first", "second", "third"], orient="row"
    )
    return (
        races()
        .select("race_id", "prediction_at_utc", "evaluation_kind")
        .join(
            combos.with_columns(
                probability=pl.Series([float(i == idx) for i in range(120)]), run_id=pl.lit(name)
            ),
            how="cross",
        )
    )


def test_align_by_combo_and_keep_only_shared_races():
    left = member("a", 0)
    right = member("b", 1).head(120).reverse()
    orig, mixed = combine_saved(races(), {"a": left, "b": right}, "a")
    assert set(orig) == set(mixed) == {1}
    probs = {(r.first, r.second, r.third): r.probability for r in mixed[1]}
    assert len(probs) == 120 and sum(probs.values()) == 1
    assert probs[1, 2, 3] == probs[1, 2, 4] == 0.5


@pytest.mark.parametrize(
    "bad",
    [
        member("b", 1).slice(1),
        member("b", 1).with_columns(probability=pl.lit(float("nan"))),
        member("b", 1).with_columns(evaluation_kind=pl.lit("reconstructed_pre_deadline")),
        member("b", 1).with_columns(prediction_at_utc=pl.lit(datetime(2026, 2, 1))),
    ],
)
def test_reject_invalid_inputs(bad):
    with pytest.raises(ValueError):
        combine_saved(races(), {"a": member("a", 0), "b": bad}, "a")


def test_replay_settles_payout_and_refund_and_skips_unrelated_ties(tmp_path: Path):
    config = tmp_path / "config.yaml"
    truth = tmp_path / "races.parquet"
    races().write_parquet(truth)
    payouts = tmp_path / "payouts.csv"
    payouts.write_text(
        "race_id,race_date,combination,amount_yen,refund_entries\n"
        "1,2025-01-01,1-2-4,900,[3]\n2,2026-01-01,1-2-4,700,[]\n"
        "3,2026-01-01,1-2-3,500,[]\n3,2026-01-01,1-3-2,600,[]\n"
    )
    spec = yaml.safe_load(Path("configs/experiments/v010_ensemble.yaml").read_text())
    spec["dataset"].update(races=str(truth), payouts=str(payouts))
    spec["experiment"]["baseline"] = "a"
    spec["model"]["members"] = {"a": "a", "b": "b", "c": "c"}
    config.write_text(yaml.safe_dump(spec))
    for name, idx in [("a", 0), ("b", 1), ("c", 1)]:
        dest = tmp_path / "experiments" / name / name / "predictions"
        dest.mkdir(parents=True)
        for rid, split in [(1, "validation"), (2, "test")]:
            member(name, idx).filter(pl.col("race_id") == rid).write_parquet(
                dest / f"{split}.parquet"
            )
    out = run_ensemble(config, tmp_path)
    assert json.loads((out / "metrics_test.json").read_text())["trifecta_top1"] == 1
    report = pl.read_csv(out / "reports/trifecta_returns.csv")
    assert report.filter(pl.col("top") == 1)["return_pct"].to_list() == [100, 900, 0, 700]
    assert report.filter(pl.col("top") == 5)["refund_yen"].to_list() == [200, 200, 0, 0]
