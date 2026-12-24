"""Replay fixed 100-yen top tickets without odds. Run from repository root."""

from pathlib import Path

import polars as pl

from boatrace_predictor.backtesting.conditions import (
    FILTERS,
    KIND,
    outcomes,
    select_filter,
    settle,
    summarize,
    top_tickets,
    unanimous,
)
from boatrace_predictor.training.artifacts import git_commit, new_run_id, write_metadata

ROOT = Path("artifacts/experiments")
RUNS = {
    "v001_baseline": "20261223_004506",
    "v006_start_timing": "20261224_004638",
    "v010_ensemble": "20261225_010021",
}
RACES = Path("data/processed/v001_baseline/20261223_004447_historical/races.parquet")
PAYOUTS = ROOT / "v001_baseline" / RUNS["v001_baseline"] / "reports/payouts.csv"


def main():
    races = pl.read_parquet(RACES)
    payouts = pl.read_csv(
        PAYOUTS,
        schema_overrides={
            "race_date": pl.Date,
            "combination": pl.String,
            "refund_entries": pl.String,
        },
    )
    dest = ROOT / "purchase_conditions" / new_run_id()
    dest.mkdir(parents=True)
    summary, monthly, grid = [], [], []
    chosen = {}
    for split in ("validation", "test"):
        target = races.filter(pl.col("is_trainable"), pl.col("split") == split)
        tickets = {
            name: top_tickets(
                pl.read_parquet(ROOT / name / version / "predictions" / f"{split}.parquet"),
                target,
                version,
            )
            for name, version in RUNS.items()
        }
        agreement = unanimous(tickets)
        paid = outcomes(target, payouts)
        groups = []
        for model, rows in tickets.items():
            settled = settle(rows, paid)
            if split == "validation":
                chosen[model], candidates = select_filter(settled)
                grid.extend(dict(model=model, **row) for row in candidates)
            rule = chosen[model]
            groups.extend([(model, "all", settled), (model, rule, settled.filter(FILTERS[rule]))])
        groups.append(("consensus", "same_top1", settle(agreement, paid)))
        if split == "validation":
            pl.DataFrame(grid).write_csv(dest / "validation_grid.csv")
            write_metadata(
                dest / "selection.json",
                dict(
                    models=RUNS,
                    selected=chosen,
                    minimum_bets=500,
                    evaluation_kind=KIND,
                    git_commit=git_commit(),
                    odds_used=False,
                    races=str(RACES),
                    payouts=str(PAYOUTS),
                ),
            )
        for model, rule, bets in groups:
            info = dict(split=split, model=model, rule=rule)
            summary.append(dict(**info, eligible=len(target), **summarize(bets)))
            for month in sorted(target["race_date"].dt.strftime("%Y-%m").unique()):
                subset = bets.filter(pl.col("race_date").dt.strftime("%Y-%m") == month)
                monthly.append(dict(**info, month=month, **summarize(subset)))
            bets.sort("race_date", "race_number").write_csv(dest / f"{split}_{model}_{rule}.csv")
    pl.DataFrame(summary).write_csv(dest / "summary.csv", float_precision=3)
    pl.DataFrame(monthly).write_csv(dest / "monthly.csv", float_precision=3)
    print(dest)


if __name__ == "__main__":
    main()
