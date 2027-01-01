"""Third-place chase outside a makurizashi winner with an inside runner-up."""

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, KEY, TIMES, matrix
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_makurizashi import METHOD
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def history(entries, ms):
    rows = ms.filter(pl.col("technique_label") == METHOD)
    if set(rows["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected 24 venues")
    # ms comes from technique_rows, with unique first, second and third.
    runner = rows.filter(pl.col("place_code") == 2).select(
        "race_id", runner=pl.col("actual_course")
    )
    hist = (
        rows.join(runner, on="race_id", validate="m:1")
        .filter(
            pl.col("runner").is_between(1, 6),
            pl.col("runner") < pl.col("winning_course"),
            pl.col("actual_course") > pl.col("winning_course"),
            pl.col("actual_course") <= 6,
            pl.col("racer_number") > 0,
            pl.col("place_code").is_not_null(),
        )
        .with_columns(n=pl.lit(1, dtype=pl.Int64), hit=(pl.col("place_code") == 3).cast(pl.Int64))
    )
    query = entries.select(*KEY, "race_date", "racer_number")
    for tag, part in [
        ("all", hist),
        ("near", hist.filter(pl.col("actual_course") == pl.col("winning_course") + 1)),
        ("far", hist.filter(pl.col("actual_course") > pl.col("winning_course") + 1)),
    ]:
        query = _prior(query, part, [], ["n", "hit"], tag + "_pool_")
        query = _prior(query, part, ["racer_number"], ["n", "hit"], tag + "_")
        mean = (pl.col(tag + "_pool_hit") + 1) / (pl.col(tag + "_pool_n") + 4)
        edge = (pl.col(tag + "_hit") - mean * pl.col(tag + "_n")) / (pl.col(tag + "_n") + 12)
        query = query.with_columns(edge.alias(tag + "_edge"))
    return query.sort(KEY), hist


def masks(frame):
    lane = courses(frame)
    win = lane[:, :, None]
    return lane[:, SECOND] < win, lane[:, THIRD] > win[..., None]


def features(frame, formation, stats):
    x = matrix(frame, original=True)
    h = frame.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")

    def edge(k):
        return h[k + "_edge"].to_numpy().reshape(-1, 6)[:, THIRD] * 10

    def z(k):
        return x[:, :, 6 + (BASE + TIMES).index(k)]

    lane = courses(frame)
    w = np.arange(6)[:, None, None]
    c = THIRD
    gap = lane[:, c] - lane[:, w]
    speed = -z("straight_time_sec")
    turn = -z("turn_time_sec")
    st = formation[:, 8:14]
    pace = (st[:, w] - st[:, c]) / 0.03
    dv = speed[:, c] - speed[:, w]
    near = gap == 1
    form = edge("all")
    specific = np.where(near, edge("near"), edge("far"))
    values = [
        gap > 0,
        near,
        gap >= 2,
        pace,
        np.exp(-abs(pace)),
        turn[:, c],
        z("national_win_rate")[:, c],
        z("motor_top_2_percent")[:, c],
        -z("lap_time_sec")[:, c],
        speed[:, c],
        dv,
        speed[:, c] - speed[:, SECOND][..., None],
        dv * pace,
        near * dv,
        form,
        specific,
        form * dv,
    ]
    data = np.stack(values, axis=-1)
    if not np.isfinite(data).all():
        raise ValueError("invalid trailer features")
    return data


def replace(base, proposal, inside, outer, weight, *, rank_only):
    """Keep inner third-place ratios fixed, optionally also the total outer mass."""
    if not 0 <= weight <= 1:
        raise ValueError("invalid weight")
    old = (base * outer).sum(-1, keepdims=True)
    new = (proposal * outer).sum(-1, keepdims=True)
    mass = old if rank_only else new
    revised = np.where(
        outer, proposal * mass / new.clip(1e-15), base * (1 - mass) / (1 - old).clip(1e-15)
    )
    active = inside[..., None] & outer.any(-1, keepdims=True)
    return np.where(active, base + weight * (revised - base), base)
