"""Settle the top predicted trifecta with confirmed payouts. Not an odds return."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from boatrace_predictor.backtesting.metrics import max_drawdown, return_rate
from boatrace_predictor.backtesting.simulator import _refund_lookup, _ticket_refunded
from boatrace_predictor.evaluation.metrics import ranked_combinations
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability

EVALUATION_KIND = "confirmed_payout_settlement"
TICKET_RULE = "top_probability"


@dataclass(frozen=True)
class PayoutSettlementResult:
    bets: pl.DataFrame
    skipped_no_payout: int
    stake: float
    returned: float
    return_rate: float
    max_drawdown: float
    refunds: int
    hits: int


def _combo(row: dict[str, object]) -> tuple[int, int, int]:
    return (int(row["first"]), int(row["second"]), int(row["third"]))


def settle_confirmed_payouts(
    predictions: dict[int, list[TrifectaProbability]],
    payouts: pl.DataFrame,
    refunds: pl.DataFrame | None = None,
    *,
    stake_per_bet: float = 100.0,
) -> PayoutSettlementResult:
    """Buy the highest-probability ticket and settle with confirmed payouts.

    Confirmed payouts are result amounts. They are not converted into odds.
    """
    payout_lookup: dict[tuple[int, tuple[int, int, int]], float] = {}
    races_with_payout: set[int] = set()
    if payouts.height:
        for row in payouts.iter_rows(named=True):
            race_id = int(row["race_id"])
            races_with_payout.add(race_id)
            payout_lookup[(race_id, _combo(row))] = float(row["payout_yen"])
    refund_lookup = _refund_lookup(refunds)

    rows = []
    skipped_no_payout = 0
    refund_count = 0
    hit_count = 0
    equity = [0.0]
    total_stake = 0.0
    total_return = 0.0
    for race_id, combos in sorted(predictions.items()):
        if race_id not in races_with_payout and race_id not in refund_lookup:
            skipped_no_payout += 1
            continue
        combo = ranked_combinations(combos)[0]
        returned = 0.0
        refunded = race_id in refund_lookup and _ticket_refunded(combo, refund_lookup[race_id])
        hit = False
        if refunded:
            returned = stake_per_bet
            refund_count += 1
        else:
            returned = payout_lookup.get((race_id, combo), 0.0)
            hit = returned > 0
            if hit:
                hit_count += 1
        total_stake += stake_per_bet
        total_return += returned
        equity.append(equity[-1] + returned - stake_per_bet)
        rows.append(
            {
                "race_id": race_id,
                "first": combo[0],
                "second": combo[1],
                "third": combo[2],
                "stake": stake_per_bet,
                "returned": returned,
                "refunded": refunded,
                "hit": hit,
            }
        )
    bets = (
        pl.DataFrame(rows)
        if rows
        else pl.DataFrame(
            schema={
                "race_id": pl.Int64,
                "first": pl.Int64,
                "second": pl.Int64,
                "third": pl.Int64,
                "stake": pl.Float64,
                "returned": pl.Float64,
                "refunded": pl.Boolean,
                "hit": pl.Boolean,
            }
        )
    )
    return PayoutSettlementResult(
        bets=bets,
        skipped_no_payout=skipped_no_payout,
        stake=total_stake,
        returned=total_return,
        return_rate=return_rate(total_stake, total_return),
        max_drawdown=max_drawdown(equity),
        refunds=refund_count,
        hits=hit_count,
    )
