"""Settle tickets with pre-deadline odds and confirmed payouts."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from boatrace_predictor.backtesting.metrics import max_drawdown, return_rate
from boatrace_predictor.backtesting.strategies import select_top_ev_ticket
from boatrace_predictor.datasets.asof import ensure_datetime_column
from boatrace_predictor.models.finish_order.trifecta import TrifectaProbability


@dataclass(frozen=True)
class BacktestResult:
    bets: pl.DataFrame
    skipped_no_odds: int
    stake: float
    returned: float
    return_rate: float
    max_drawdown: float
    refunds: int


def _combo(row: dict[str, object]) -> tuple[int, int, int]:
    return (int(row["first"]), int(row["second"]), int(row["third"]))


def select_pre_deadline_odds(
    odds: pl.DataFrame,
    fetches: pl.DataFrame,
    prediction_times: pl.DataFrame,
) -> pl.DataFrame:
    """Keep the latest odds snapshot available by prediction time.

    Later snapshots are ignored. Missing pre-deadline odds stay missing.
    """
    if odds.height == 0:
        return odds
    fetch_cols = fetches.select(pl.col("id").alias("fetch_id"), "available_at_utc")
    fetch_cols = ensure_datetime_column(fetch_cols, "available_at_utc")
    times = ensure_datetime_column(
        prediction_times.select("race_id", "prediction_at_utc"),
        "prediction_at_utc",
    )
    joined = odds.join(fetch_cols, on="fetch_id", how="left").join(times, on="race_id", how="inner")
    eligible = joined.filter(
        pl.col("available_at_utc").is_not_null()
        & pl.col("prediction_at_utc").is_not_null()
        & (pl.col("available_at_utc") <= pl.col("prediction_at_utc"))
    )
    if eligible.height == 0:
        return odds.head(0)
    return eligible.sort(["available_at_utc", "fetch_id"]).unique(
        subset=["race_id", "first", "second", "third"],
        keep="last",
        maintain_order=True,
    )


def run_backtest(
    predictions: dict[int, list[TrifectaProbability]],
    odds: pl.DataFrame,
    fetches: pl.DataFrame,
    prediction_times: pl.DataFrame,
    payouts: pl.DataFrame,
    refunds: pl.DataFrame | None = None,
    *,
    stake_per_bet: float = 100.0,
) -> BacktestResult:
    usable = select_pre_deadline_odds(odds, fetches, prediction_times)
    payout_lookup = {}
    if payouts.height:
        for row in payouts.iter_rows(named=True):
            payout_lookup[(int(row["race_id"]), _combo(row))] = float(row["payout_yen"])
    refund_races = set()
    if refunds is not None and refunds.height:
        refund_races = {int(v) for v in refunds["race_id"].to_list()}

    rows = []
    skipped = 0
    refund_count = 0
    equity = [0.0]
    total_stake = 0.0
    total_return = 0.0
    for race_id, combos in sorted(predictions.items()):
        race_odds_frame = (
            usable.filter(pl.col("race_id") == race_id) if usable.height else usable
        )
        if race_odds_frame.height == 0:
            skipped += 1
            continue
        odds_map = {
            _combo(row): float(row["odds"])
            for row in race_odds_frame.iter_rows(named=True)
        }
        selected = select_top_ev_ticket(combos, odds_map)
        if selected is None:
            skipped += 1
            continue
        combo, observed_odds, ev = selected
        returned = 0.0
        refunded = race_id in refund_races
        if refunded:
            returned = stake_per_bet
            refund_count += 1
        else:
            returned = payout_lookup.get((race_id, combo), 0.0)
        total_stake += stake_per_bet
        total_return += returned
        equity.append(equity[-1] + returned - stake_per_bet)
        rows.append(
            {
                "race_id": race_id,
                "first": combo[0],
                "second": combo[1],
                "third": combo[2],
                "odds": observed_odds,
                "expected_value": ev,
                "stake": stake_per_bet,
                "returned": returned,
                "refunded": refunded,
            }
        )
    bets = pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={
            "race_id": pl.Int64,
            "first": pl.Int64,
            "second": pl.Int64,
            "third": pl.Int64,
            "odds": pl.Float64,
            "expected_value": pl.Float64,
            "stake": pl.Float64,
            "returned": pl.Float64,
            "refunded": pl.Boolean,
        }
    )
    return BacktestResult(
        bets=bets,
        skipped_no_odds=skipped,
        stake=total_stake,
        returned=total_return,
        return_rate=return_rate(total_stake, total_return),
        max_drawdown=max_drawdown(equity),
        refunds=refund_count,
    )
