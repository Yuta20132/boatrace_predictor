from datetime import datetime

import polars as pl
import pytest

from boatrace_predictor.backtesting.conditions import (
    KIND,
    select_filter,
    settle,
    summarize,
    top_tickets,
    unanimous,
)
from boatrace_predictor.models.finish_order.trifecta import trifecta_combinations


def test_rank_is_independent_of_order_and_rejects_time_mismatch():
    races = pl.DataFrame(
        dict(race_id=[1], prediction_at_utc=[datetime(2025, 1, 1)], evaluation_kind=[KIND])
    )
    combos = pl.DataFrame(
        trifecta_combinations(), schema=["first", "second", "third"], orient="row"
    )
    frame = races.join(combos, how="cross").with_columns(
        probability=pl.lit(1 / 120), run_id=pl.lit("a")
    )
    top = top_tickets(frame.reverse(), races, "a")
    assert top["ticket"][0] == "1-2-3"
    assert top["gap"][0] == 0
    with pytest.raises(ValueError):
        top_tickets(frame, races.with_columns(prediction_at_utc=pl.lit(datetime(2025, 1, 2))), "a")
    with pytest.raises(ValueError):
        top_tickets(frame.head(119), races, "a")


def test_consensus_requires_same_race_and_order():
    one = pl.DataFrame({"race_id": [1, 2, 3], "ticket": ["1-2-3"] * 3})
    other = pl.DataFrame({"race_id": [3, 1], "ticket": ["1-3-2", "1-2-3"]})
    assert unanimous({"a": one, "b": one, "c": other})["race_id"].to_list() == [1]


def test_settlement_and_validation_only_selection():
    paid = pl.DataFrame(
        dict(
            race_id=[1, 2, 3],
            race_date=["2025-01-01"] * 3,
            race_number=[2, 3, 1],
            split=["validation"] * 3,
            actual=["1-2-3"] * 3,
            amount_yen=[700] * 3,
            refund_entries=["[]", "[4]", "[]"],
        )
    )
    tickets = pl.DataFrame(
        dict(
            race_id=[1, 2, 3],
            ticket=["1-2-3", "1-2-4", "2-1-3"],
            probability=[0.20, 0.12, 0.11],
            gap=[0.02, 0.01, 0.0],
        )
    )
    bets = settle(tickets, paid)
    stats = summarize(bets)
    assert stats["net_yen"] == 500
    assert stats["refund_yen"] == 100
    assert stats["max_drawdown_yen"] == 100
    assert summarize(bets.head(0))["return_pct"] is None
    assert select_filter(bets, minimum=2)[0] == "gap>=0.01"
    with pytest.raises(ValueError, match="only validation"):
        select_filter(bets.with_columns(split=pl.lit("test")), minimum=2)
    with pytest.raises(ValueError, match="no qualifying"):
        select_filter(bets)
    with pytest.raises(ValueError, match="unsettled"):
        settle(tickets, paid.head(2))
