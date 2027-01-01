"""As-of nationwide makuri survival, chase and boat 4-5-6 form."""

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

DATE = "race_date"
RACER = "racer_number"


def makuri_rows(raw):
    return technique_rows(raw, "まくり")


def technique_rows(raw, technique):
    code = {"まくり": 3, "まくり差し": 4}[technique]
    rows = raw.filter(
        pl.col("technique_label") == technique, pl.col("technique_number").fill_null(code) == code
    )
    if rows.select(KEY).is_duplicated().any():
        raise ValueError("duplicate results")
    races = (
        rows.group_by("race_id")
        .agg(
            pl.col("entry_number").sort().alias("boats"),
            *[(pl.col("place_code") == k).sum().alias(str(k)) for k in [1, 2, 3]],
            pl.col("entry_number").filter(pl.col("place_code") == 1).first().alias("winner"),
            pl.col("actual_course")
            .filter(pl.col("place_code") == 1)
            .first()
            .alias("winning_course"),
            ((pl.col("entry_number") >= 5) & pl.col("place_code").is_in([2, 3]))
            .sum()
            .eq(2)
            .alias("pair"),
        )
        .filter(pl.col("boats") == list(range(1, 7)), *[pl.col(str(k)) == 1 for k in [1, 2, 3]])
    )
    return rows.join(
        races.select("race_id", "winner", "winning_course", "pair"), on="race_id", validate="m:1"
    )


def _prior(query, hist, by, columns, prefix):
    names = [prefix + k for k in columns]
    daily = (
        hist.group_by(*by, DATE)
        .agg(*[pl.col(k).sum().alias(name) for k, name in zip(columns, names, strict=True)])
        .sort(DATE)
    )
    sums = pl.col(names).cum_sum()
    daily = daily.with_columns(sums.over(by) if by else sums)
    return (
        query.sort(DATE)
        .join_asof(daily, on=DATE, by=by or None, allow_exact_matches=False, check_sortedness=False)
        .with_columns(pl.col(names).fill_null(0))
    )


def prior_form(entries, rows):
    if set(rows["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected all 24 venues")
    query = entries.select(*KEY, DATE, RACER)
    hist = rows.filter(
        pl.col("actual_course").is_between(1, 6),
        pl.col("winning_course").is_between(1, 6),
        pl.col("actual_course") != pl.col("winning_course"),
        pl.col("place_code").is_not_null(),
        pl.col(RACER) > 0,
    ).with_columns(
        n=pl.lit(1, dtype=pl.Int64),
        p2=pl.col("place_code").eq(2).cast(pl.Int64),
        p3=pl.col("place_code").eq(3).cast(pl.Int64),
    )
    # Estimate expected places by actual course matchup using earlier days only.
    sums = ["n", "p2", "p3"]
    hist = _prior(hist, hist, ["actual_course", "winning_course"], sums, "pool_")
    hist = hist.with_columns(
        *[
            (pl.col(k) - (pl.col("pool_" + k) + 1) / (pl.col("pool_n") + 5)).alias("delta" + k)
            for k in sums[1:]
        ]
    )
    for prefix, cond in [
        ("inside_", pl.col("actual_course") < pl.col("winning_course")),
        ("chase_", pl.col("actual_course") > pl.col("winning_course")),
    ]:
        query = _prior(query, hist.filter(cond), [RACER], sums + ["deltap2", "deltap3"], prefix)
        query = query.with_columns(
            *[
                (pl.col(prefix + "delta" + k) / (pl.col(prefix + "n") + 16)).alias(
                    prefix + "edge" + k
                )
                for k in sums[1:]
            ]
        )
    four = rows.filter(pl.col("winner") == 4, pl.col("entry_number").is_in([4, 5, 6])).with_columns(
        n=pl.lit(1, dtype=pl.Int64),
        pair=pl.col("pair").cast(pl.Int64),
        placed=pl.col("place_code").is_in([2, 3]).cast(pl.Int64),
    )
    query = _prior(query, four, ["entry_number"], ["n", "pair", "placed"], "four_")
    query = _prior(query, four, ["entry_number", RACER], ["n", "pair", "placed"], "player_")
    for k in ["pair", "placed"]:
        rate = (pl.col("four_" + k) + 1) / (pl.col("four_n") + 5)
        query = query.with_columns(
            rate.alias("rate_" + k),
            ((pl.col("player_" + k) - pl.col("player_n") * rate) / (pl.col("player_n") + 12)).alias(
                "edge_" + k
            ),
        )
    return query.sort(KEY)


def design(frame, stats, mode):
    if mode not in {"all", "inside", "chase", "four"}:
        raise ValueError("unknown mode")
    rates = frame.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")
    lane = courses(frame)

    def col(name):
        a = rates[name].to_numpy().astype(float).reshape(-1, 6)
        if not np.isfinite(a).all():
            raise ValueError("missing race form")
        return a

    def make(cand):
        winner = np.arange(6).reshape((6,) + (1,) * (cand.ndim - 1))
        gap = lane[:, cand] - lane[:, winner]
        values = []
        for role, condition in [("inside", gap < 0), ("chase", gap > 0)]:
            if mode in ("all", role):
                for k in ["2", "3"]:
                    edge = col(role + "_edgep" + k)[:, cand]
                    values.extend(
                        [
                            edge * condition,
                            edge * (gap == 1 if role == "chase" else (condition & (cand == 0))),
                        ]
                    )
        if mode in ("all", "four"):
            outer = (winner == 3) & (cand >= 4)
            values.extend(
                [col(name)[:, cand] * outer for name in ["rate_placed", "edge_placed", "edge_pair"]]
            )
            if cand.ndim == 3:
                pair = outer & (SECOND[:, :, None] >= 4)
                values.extend(
                    [
                        col("rate_pair")[:, cand] * pair,
                        col("edge_pair")[:, winner] * pair,
                        (col("edge_pair")[:, cand] + col("edge_pair")[:, SECOND[:, :, None]])
                        * pair,
                    ]
                )
        return np.stack(values, axis=-1) * 10

    return make(SECOND), make(THIRD)
