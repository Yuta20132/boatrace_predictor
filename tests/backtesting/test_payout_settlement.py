"""Confirmed payout settlement on synthetic tickets. Not a real return rate."""

import polars as pl

from boatrace_predictor.backtesting.payout_settlement import settle_confirmed_payouts
from tests.evaluation.test_metrics import _peaked_rows


def test_top_ticket_settles_with_confirmed_payout_without_odds() -> None:
    predictions = {1: _peaked_rows((1, 2, 3)), 2: _peaked_rows((1, 2, 3))}
    payouts = pl.DataFrame(
        {
            "race_id": [1],
            "first": [1],
            "second": [2],
            "third": [3],
            "payout_yen": [1500.0],
        }
    )
    result = settle_confirmed_payouts(predictions, payouts)
    assert result.skipped_no_payout == 1
    assert result.bets.height == 1
    assert result.hits == 1
    assert result.bets["returned"][0] == 1500.0
    assert "odds" not in result.bets.columns
    assert result.return_rate == 15.0


def test_refund_entries_refund_only_selected_tickets_that_include_those_boats() -> None:
    predictions = {1: _peaked_rows((1, 2, 3))}
    payouts = pl.DataFrame(
        {
            "race_id": [1],
            "first": [1],
            "second": [2],
            "third": [3],
            "payout_yen": [1500.0],
        }
    )
    kept = settle_confirmed_payouts(
        predictions,
        payouts,
        pl.DataFrame({"race_id": [1], "refund_yen": [None], "refund_entries": ["[6]"]}),
    )
    assert kept.refunds == 0
    assert kept.bets["returned"][0] == 1500.0
    refunded = settle_confirmed_payouts(
        predictions,
        payouts,
        pl.DataFrame({"race_id": [1], "refund_yen": [None], "refund_entries": ["[1]"]}),
    )
    assert refunded.refunds == 1
    assert refunded.bets["returned"][0] == 100.0
