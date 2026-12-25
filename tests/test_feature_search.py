from types import SimpleNamespace

import polars as pl
import pytest

from boatrace_predictor.feature_search import FeatureSearch, SearchSettings, rank_trials, subsets


def test_subsets():
    assert list(subsets(["a", "b", "c"], ["b", "c"], 10, 42)) == [
        ["a", "b", "c"],
        ["a", "c"],
        ["a", "b"],
        ["a"],
    ]
    columns = [str(i) for i in range(44)]
    sample = list(subsets(columns, columns, 20, 42))
    assert sample == list(subsets(columns, columns, 20, 42))
    assert len(set(map(tuple, sample))) == 21
    assert [] not in list(subsets(["a", "b"], ["a", "b"], 3, 42))
    for invalid in ([], ["a", "a"], ["actual_st"]):
        with pytest.raises(ValueError):
            list(subsets(["a", "b"], invalid, 2, 42))
    with pytest.raises(ValueError):
        list(subsets(["a", "b"], ["a"], 0, 42))


def test_ranking_strict_threshold_and_minimum():
    frame = pl.DataFrame(
        {
            "trial": list(range(6)),
            "split": ["validation"] * 6,
            "bets": [300, 299, 300, 0, 400, 400],
            "net_yen": [0, 29900, 300, 0, 400, 400],
            "return_pct": [100.0, 200.0, 101.0, None, 101.0, 101.0],
        }
    )
    ranked = rank_trials(frame, 300)
    assert ranked.filter(pl.col("qualified"))["trial"].to_list() == [4, 5, 2]
    with pytest.raises(ValueError, match="validation"):
        rank_trials(frame.with_columns(split=pl.lit("test")), 300)


def test_search_only_tests_validation_winner(tmp_path):
    calls = []

    def compare(columns, split, **filters):
        calls.append((columns, split, filters))
        rate = {"abc": 120, "ac": 102, "ab": 103, "a": 90}["".join(columns)]
        return pl.DataFrame(
            [
                dict(
                    model="選択",
                    rule=rule,
                    split=split,
                    bets=300,
                    return_pct=roi,
                    net_yen=(roi - 100) * 300,
                )
                for rule, roi in [("全件", 90), ("絞り込み", rate)]
            ]
        ), None

    session = SimpleNamespace(directory=tmp_path, columns=list("abc"), compare=compare)
    search = FeatureSearch(session, ["b", "c"], SearchSettings())
    with pytest.raises(ValueError):
        search.confirm()
    ranking = search.run()
    assert ranking["all_return_pct"].to_list() == [90] * 4
    assert search.winner == 2
    assert [split for _, split, _ in calls] == ["validation"] * 4
    assert (search.directory / "validation.csv").is_file()
    search.confirm()
    assert calls[-1] == (["a", "b"], "test", calls[2][2])
    assert (search.directory / "test.csv").is_file()
    other = FeatureSearch(session, ["b", "c"], SearchSettings(rule="全件"))
    other.run()
    assert other.winner is None
    with pytest.raises(ValueError):
        other.confirm()
    assert sum(split == "test" for _, split, _ in calls) == 1
