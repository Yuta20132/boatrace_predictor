import polars as pl
import pytest

from boatrace_predictor.backtesting.vote_search import (
    VoteGrid,
    finalists,
    replay_votes,
    search_votes,
)
from boatrace_predictor.backtesting.votes import RULES, VoteRule, collect_votes
from tests.test_votes import frames


@pytest.mark.parametrize("method", RULES[:3])
@pytest.mark.parametrize("mode", ["以上", "ちょうど"])
def test_search_matches_manual_and_does_not_rank_on_test(method, mode):
    races = collect_votes(frames())
    grid = VoteGrid(11, 15, 2, 4, 8, 1, method, mode)
    ranking = search_votes(races, grid)
    assert ranking.height == 15
    assert ranking.equals(search_votes(races.filter(pl.col("split") == "validation"), grid))
    replay = replay_votes(races, ranking)
    for row in replay.iter_rows(named=True):
        rule = VoteRule(row["low"], row["high"], method, mode)
        comparison, _ = rule.compare(races, row["threshold"])
        expected = comparison.filter(pl.col("票数") == row["threshold"]).row(0, named=True)
        assert row["bets"] == expected["2025件数"]
        assert row["return_pct"] == expected["2025回収率"]
        assert row["test_bets"] == expected["2026年1〜11月件数"]
        assert row["test_return_pct"] == expected["2026年1〜11月回収率"]


def test_thresholds_and_selection():
    assert VoteGrid(12.1, 12.4, 0.1).boundaries() == [12.1, 12.2, 12.3, 12.4]
    races = collect_votes(frames())
    result = search_votes(races, VoteGrid(10, 16, 2, 4, 6, 1))
    winners = finalists(result, 1)
    assert winners["threshold"].to_list() == [4, 5, 6]
    assert winners["rank"].is_sorted()
    assert winners["eligible"].all()
    no_match = search_votes(races, VoteGrid(30, 40, 5))
    assert no_match["return_pct"].null_count() == no_match.height
    assert replay_votes(races, finalists(no_match)).is_empty()
    with pytest.raises(ValueError):
        search_votes(races.filter(pl.col("split") == "test"), VoteGrid())


@pytest.mark.parametrize(
    "grid",
    [
        VoteGrid(step=0),
        VoteGrid(step=0.01),
        VoteGrid(step=3),
        VoteGrid(first=6, last=4),
        VoteGrid(minimum=0),
        VoteGrid(start=30, stop=25),
        VoteGrid(method="一致のみ"),
    ],
)
def test_invalid_grid(grid):
    with pytest.raises(ValueError):
        grid.boundaries()
