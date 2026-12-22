"""Backtest engine on synthetic odds and payouts. Not a real return rate."""

from datetime import datetime

import polars as pl

from boatrace_predictor.backtesting.simulator import run_backtest, select_pre_deadline_odds
from tests.evaluation.test_metrics import _peaked_rows


def test_post_deadline_odds_are_not_used_to_fill_gaps() -> None:
    odds = pl.DataFrame(
        {
            "race_id": [1, 1],
            "fetch_id": [1, 2],
            "first": [1, 1],
            "second": [2, 2],
            "third": [3, 3],
            "odds": [12.0, 8.0],
        }
    )
    fetches = pl.DataFrame(
        {
            "id": [1, 2],
            "available_at_utc": [
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 3, 40, 0),
            ],
        }
    )
    times = pl.DataFrame(
        {"race_id": [1], "prediction_at_utc": [datetime(2026, 2, 1, 3, 25, 0)]}
    )
    selected = select_pre_deadline_odds(odds, fetches, times)
    assert selected.height == 1
    assert selected["odds"][0] == 12.0
    assert selected["fetch_id"][0] == 1


def test_backtest_skips_races_without_pre_deadline_odds_and_settles_refunds() -> None:
    predictions = {
        1: _peaked_rows((1, 2, 3)),
        2: _peaked_rows((1, 2, 3)),
        3: _peaked_rows((2, 1, 3)),
    }
    odds = pl.DataFrame(
        {
            "race_id": [1, 1, 3],
            "fetch_id": [1, 2, 1],
            "first": [1, 1, 2],
            "second": [2, 2, 1],
            "third": [3, 3, 3],
            "odds": [15.0, 4.0, 20.0],
        }
    )
    fetches = pl.DataFrame(
        {
            "id": [1, 2],
            "available_at_utc": [
                datetime(2026, 2, 1, 3, 20, 0),
                datetime(2026, 2, 1, 3, 40, 0),
            ],
        }
    )
    times = pl.DataFrame(
        {
            "race_id": [1, 2, 3],
            "prediction_at_utc": [datetime(2026, 2, 1, 3, 25, 0)] * 3,
        }
    )
    payouts = pl.DataFrame(
        {
            "race_id": [1],
            "first": [1],
            "second": [2],
            "third": [3],
            "payout_yen": [1500.0],
        }
    )
    refunds = pl.DataFrame({"race_id": [3], "refund_yen": [100.0]})
    result = run_backtest(predictions, odds, fetches, times, payouts, refunds)
    assert result.skipped_no_odds == 1
    assert result.skipped_no_ticket == 0
    assert result.bets.height == 2
    assert result.refunds == 1
    race_1 = result.bets.filter(pl.col("race_id") == 1)
    assert race_1["odds"][0] == 15.0
    assert race_1["returned"][0] == 1500.0
    race_3 = result.bets.filter(pl.col("race_id") == 3)
    assert race_3["refunded"][0] is True
    assert result.return_rate > 0
    assert result.max_drawdown >= 0


def test_refund_entries_refund_only_tickets_that_include_those_boats() -> None:
    predictions = {1: _peaked_rows((1, 2, 3))}
    odds = pl.DataFrame(
        {
            "race_id": [1],
            "fetch_id": [1],
            "first": [1],
            "second": [2],
            "third": [3],
            "odds": [15.0],
        }
    )
    fetches = pl.DataFrame(
        {"id": [1], "available_at_utc": [datetime(2026, 2, 1, 3, 20, 0)]}
    )
    times = pl.DataFrame(
        {"race_id": [1], "prediction_at_utc": [datetime(2026, 2, 1, 3, 25, 0)]}
    )
    payouts = pl.DataFrame(
        {
            "race_id": [1],
            "first": [1],
            "second": [2],
            "third": [3],
            "payout_yen": [1500.0],
        }
    )
    refunds = pl.DataFrame(
        {"race_id": [1], "refund_yen": [None], "refund_entries": ["[6]"]}
    )
    kept = run_backtest(predictions, odds, fetches, times, payouts, refunds)
    assert kept.refunds == 0
    assert kept.bets["returned"][0] == 1500.0
    refunds = pl.DataFrame(
        {"race_id": [1], "refund_yen": [None], "refund_entries": ["[1]"]}
    )
    refunded = run_backtest(predictions, odds, fetches, times, payouts, refunds)
    assert refunded.refunds == 1
    assert refunded.bets["returned"][0] == 100.0
