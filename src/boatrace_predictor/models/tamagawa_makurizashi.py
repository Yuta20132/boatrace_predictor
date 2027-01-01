"""Makurizashi runner-up/third-place distributions and racer survival history."""

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, KEY, TIMES, matrix
from boatrace_predictor.models.tamagawa_chase import _prior, technique_rows
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

METHOD = "まくり差し"


def history(entries, raw):
    rows = technique_rows(raw, METHOD)
    if set(rows["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected all venues")
    hist = rows.filter(
        pl.col("racer_number") > 0,
        pl.col("actual_course").is_between(1, 6),
        pl.col("winning_course").is_between(1, 6),
        pl.col("actual_course") != pl.col("winning_course"),
        pl.col("place_code").is_not_null(),
    ).with_columns(
        n=pl.lit(1, dtype=pl.Int64),
        second=(pl.col("place_code") == 2).cast(pl.Int64),
        third=(pl.col("place_code") == 3).cast(pl.Int64),
    )
    query = entries.select(*KEY, "race_date", "racer_number")
    cols = ["n", "second", "third"]
    inside = pl.col("actual_course") < pl.col("winning_course")
    for role, criteria in [
        ("inner", inside),
        ("outer", ~inside),
        ("one", inside & (pl.col("entry_number") == 1)),
    ]:
        part = hist.filter(criteria)
        query = _prior(query, part, [], cols, role + "_total_")
        query = _prior(query, part, ["racer_number"], cols, role + "_")
        for k in ("second", "third"):
            mean = (pl.col(role + "_total_" + k) + 1) / (pl.col(role + "_total_n") + 5)
            rate = (pl.col(role + "_" + k) + 16 * mean) / (pl.col(role + "_n") + 16)
            query = query.with_columns(
                rate.alias(role + "_" + k + "_rate"), (rate - mean).alias(role + "_" + k + "_edge")
            )
    return rows, query.sort(KEY)


def design(frame, stats, formation, mode="all"):
    if mode not in {"all", "rates", "one", "race"}:
        raise ValueError("invalid mode")
    x = matrix(frame, original=True)
    if len(x) != len(formation) or not np.isfinite(formation).all():
        raise ValueError("invalid formation")
    hist = frame.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")

    def col(k):
        a = hist[k].to_numpy().reshape(-1, 6)
        if not np.isfinite(a).all():
            raise ValueError("missing history")
        return a

    def z(k):
        return x[:, :, 6 + (BASE + TIMES).index(k)]

    lane = courses(frame)
    turn = -z("turn_time_sec")
    straight = -z("straight_time_sec")
    st = formation[:, 8:14]

    def build(c):
        i = np.arange(6).reshape((6,) + (1,) * (c.ndim - 1))
        gap = lane[:, c] - lane[:, i]
        inner = gap < 0
        one = inner & (c == 0)
        values = []
        if mode in ("all", "rates"):
            for role, mask in [("inner", inner), ("outer", gap > 0)]:
                for place in ["second", "third"]:
                    values.append(mask * col(role + "_" + place + "_edge")[:, c] * 10)
        if mode in ("all", "rates", "one"):
            for place in ["second", "third"]:
                values.append(one * col("one_" + place + "_edge")[:, c] * 10)
        if mode in ("all", "one", "race"):
            wall = formation[:, 0].reshape((-1,) + (1,) * c.ndim)
            values.extend(
                [
                    one,
                    one * (turn[:, c] - turn[:, i]),
                    one * (st[:, c] - st[:, i]) / 0.03,
                    one * wall,
                    one * z("national_win_rate")[:, c],
                    one * straight[:, c],
                ]
            )
        if mode in ("all", "race"):
            values.extend(
                [
                    gap == 1,
                    gap == -1,
                    inner,
                    turn[:, c],
                    straight[:, c],
                    -z("lap_time_sec")[:, c],
                    (st[:, c] - st[:, i]) / 0.03,
                    (gap == 1) * (straight[:, c] - straight[:, i]),
                ]
            )
            if c.ndim == 3:
                s = SECOND[:, :, None]
                values.extend(
                    [inner & (s == 0), one & (lane[:, s] > lane[:, i]), (gap > 0) & (s == 0)]
                )
        return np.stack(values, axis=-1).astype(float)

    return build(SECOND), build(THIRD)


def blend(prior, makuri, special, q_m, q_s):
    """Mix the two mutually exclusive techniques while preserving winner mass."""
    p = prior.reshape(-1, 6, 5, 4)
    win = p.sum((2, 3))
    if (
        any(q.shape != win.shape or not ((q >= 0) & (q <= 1)).all() for q in (q_m, q_s))
        or (q_m + q_s > 1 + 1e-10).any()
    ):
        raise ValueError("invalid technique probabilities")
    remaining = np.maximum(0, 1 - q_m - q_s)
    result = p * remaining[..., None, None]
    for q, (second, third) in ((q_m, makuri), (q_s, special)):
        result += (win * q)[..., None, None] * second[..., None] * third
    return result.reshape(-1, 120)
