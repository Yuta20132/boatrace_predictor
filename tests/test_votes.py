from datetime import date

import polars as pl
import pytest

from boatrace_predictor.backtesting.votes import MODELS, RULES, VoteRule, collect_votes


def frames():
    return {
        model: pl.DataFrame(
            {
                "race_id": [1, 2, 3],
                "race_number": [1, 2, 3],
                "race_date": [date(2025, 1, 1), date(2026, 1, 2), date(2026, 1, 2)],
                "split": ["validation", "test", "test"],
                "ticket": ["1-2-3" if i < 6 else "1-3-2", "1-2-3" if i < 4 else "2-1-3", "2-3-4"],
                "probability": [[0.12, 0.12, 0.13, 0.14, 0.15, 0.11, 0.16, 0.12][i], 0.13, 0.14],
                "actual": ["1-2-3"] * 3,
                "amount_yen": [500] * 3,
                "refund_entries": ["[]", "[]", "[4]"],
            }
        )
        for i, model in enumerate(MODELS)
    }


def test_votes_count_ties_band_and_refunds():
    races = collect_votes(frames())
    assert sorted(races["race_id"]) == [1, 3]
    summary, bets = VoteRule().compare(races, 4)
    assert bets.sort("race_id")["count"].to_list() == [4, 8]
    row = summary.filter(pl.col("票数") == 4).row(0, named=True)
    assert row["合計件数"] == 2 and row["合計回収率"] == 300
    assert row["収支円"] == 400
    exact, selected = VoteRule(mode="ちょうど").compare(races, 4)
    assert selected["race_id"].to_list() == [1]
    assert exact.filter(pl.col("票数") == 4)["2026年1〜11月回収率"][0] is None
    assert VoteRule(method=RULES[1]).compare(races, 4)[1]["race_id"].to_list() == [3]
    assert len(VoteRule(method=RULES[2]).compare(races, 6)[1]) == 2
    assert len(VoteRule(10, 16, method=RULES[1]).compare(races, 6)[1]) == 2
    assert len(VoteRule(20, 30, method=RULES[3]).compare(races, 6)[1]) == 2
    empty, selected = VoteRule(20, 30).compare(races, 4)
    assert selected.is_empty() and empty["合計回収率"].null_count() == 7


def test_invalid_vote_inputs():
    with pytest.raises(ValueError):
        VoteRule(15, 12)
    models = frames()
    models[69] = models[69].head(2)
    with pytest.raises(ValueError, match="69"):
        collect_votes(models)
    del models[69]
    with pytest.raises(ValueError, match="8モデル"):
        collect_votes(models)
