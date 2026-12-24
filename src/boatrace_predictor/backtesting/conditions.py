"""Validation-only selection of probability filters for historical top tickets."""

import json
from itertools import accumulate, groupby

import polars as pl

from boatrace_predictor.backtesting.metrics import max_drawdown
from boatrace_predictor.models.finish_order.trifecta import (
    TrifectaProbability,
    validate_trifecta_probs,
)

CONTEXT = ["race_id", "prediction_at_utc", "evaluation_kind"]
KIND = "exploratory_bulk"

FILTERS = {
    "all": pl.lit(True),
    **{f"probability>={p}": pl.col("probability") >= p for p in (0.10, 0.125, 0.15, 0.175, 0.20)},
    **{f"gap>={g}": pl.col("gap") >= g for g in (0.01, 0.02, 0.03, 0.05)},
}


def top_tickets(frame: pl.DataFrame, races: pl.DataFrame, version: str) -> pl.DataFrame:
    expected = races.select(CONTEXT).sort("race_id")
    actual = frame.select(CONTEXT).unique().sort("race_id")
    if (
        frame.is_empty()
        or set(frame["run_id"]) != {version}
        or set(frame["evaluation_kind"]) != {KIND}
        or not expected.equals(actual)
        or actual["prediction_at_utc"].null_count()
    ):
        raise ValueError("wrong run, race coverage, prediction time or evaluation kind")
    rows = frame.select("race_id", "first", "second", "third", "probability").sort("race_id")
    if any(rows.null_count().row(0)):
        raise ValueError("incomplete distribution")
    results = []
    for rid, group in groupby(rows.iter_rows(), key=lambda r: r[0]):
        combos = [TrifectaProbability(*r[1:]) for r in group]
        validate_trifecta_probs(combos)
        combos.sort(key=lambda c: (-c.probability, c.first, c.second, c.third))
        top = combos[0]
        results.append(
            dict(
                race_id=rid,
                ticket=f"{top.first}-{top.second}-{top.third}",
                probability=top.probability,
                gap=top.probability - combos[1].probability,
            )
        )
    return pl.DataFrame(results)


def unanimous(tickets: dict[str, pl.DataFrame]) -> pl.DataFrame:
    first, *others = tickets.values()
    common = first.select("race_id", "ticket")
    for other in others:
        common = common.join(other, on=["race_id", "ticket"], how="semi")
    return common


def outcomes(races: pl.DataFrame, payouts: pl.DataFrame) -> pl.DataFrame:
    expected = races.select(
        "race_id",
        "race_date",
        "race_number",
        "split",
        actual=pl.concat_str(["first_place", "second_place", "third_place"], separator="-"),
    )
    paid = expected.join(payouts, on=["race_id", "race_date"], how="inner")
    if (
        paid.height != expected.height
        or paid["race_id"].n_unique() != expected.height
        or not paid["actual"].equals(paid["combination"])
        or paid["amount_yen"].null_count()
        or paid["amount_yen"].min() <= 0
    ):
        raise ValueError("missing, inconsistent or duplicate payout")
    return paid


def settle(tickets: pl.DataFrame, paid: pl.DataFrame) -> pl.DataFrame:
    joined = tickets.join(paid, on="race_id", validate="1:1")
    if len(joined) != len(tickets):
        raise ValueError("unsettled tickets")
    refunds = []
    for ticket, actual, entries in joined.select("ticket", "actual", "refund_entries").iter_rows():
        boats = {str(n) for n in json.loads(entries)}
        if boats.intersection(actual.split("-")) or not boats <= set("123456"):
            raise ValueError("invalid refund")
        refunds.append(100 if boats.intersection(ticket.split("-")) else 0)
    return (
        joined.with_columns(
            hit=pl.col("ticket") == pl.col("actual"), refund_yen=pl.Series(refunds, dtype=pl.Int64)
        )
        .with_columns(payout_yen=pl.when("hit").then("amount_yen").otherwise(0))
        .with_columns(net_yen=pl.col("refund_yen") + pl.col("payout_yen") - 100)
    )


def summarize(bets: pl.DataFrame) -> dict:
    net = bets.sort("race_date", "race_number")["net_yen"].to_list()
    return dict(
        bets=len(net),
        hits=bets["hit"].sum(),
        stake_yen=100 * len(net),
        payout_yen=bets["payout_yen"].sum(),
        refund_yen=bets["refund_yen"].sum(),
        net_yen=sum(net),
        return_pct=100 * (bets["payout_yen"].sum() + bets["refund_yen"].sum()) / (100 * len(net))
        if net
        else None,
        max_drawdown_yen=max_drawdown(list(accumulate(net, initial=0))),
    )


def select_filter(validation: pl.DataFrame, minimum: int = 500) -> tuple[str, list[dict]]:
    if set(validation["split"]) != {"validation"}:
        raise ValueError("only validation may select a filter")
    grid = [dict(rule=name, **summarize(validation.filter(expr))) for name, expr in FILTERS.items()]
    valid = [r for r in grid if r["rule"] != "all" and r["bets"] >= minimum]
    if not valid:
        raise ValueError("no qualifying filter")
    return max(valid, key=lambda r: (r["return_pct"], r["bets"]))["rule"], grid
