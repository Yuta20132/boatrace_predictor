"""Conditional placings behind each possible makurizashi winner."""

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_softmax

from boatrace_predictor.models.tamagawa import BASE, ORDER, TIMES, matrix
from boatrace_predictor.models.tamagawa_follow import Follow, courses
from boatrace_predictor.models.tamagawa_makurizashi import METHOD, design
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def course_prior(ms, frame):
    """Before-day national course triples, mapped to today's exhibition order."""
    rows = (
        ms.filter(pl.col("technique_label") == METHOD, pl.col("place_code").is_between(1, 3))
        .group_by("race_id", "race_date")
        .agg(
            pl.col("actual_course").sort_by("place_code").alias("order"),
            pl.col("actual_course").n_unique().alias("distinct"),
            pl.col("actual_course").is_between(1, 6).fill_null(False).all().alias("valid"),
            pl.col("place_code").sort().alias("places"),
        )
        .filter(pl.col("distinct") == 3, "valid", pl.col("places") == [1, 2, 3])
        .sort("race_date")
    )
    days = frame["race_date"].to_numpy()[::6]
    lane = courses(frame) - 1
    code = np.array([36, 6, 1])
    triples = rows["order"].to_numpy()
    ids = (np.stack(triples) - 1) @ code if len(rows) else np.array([], dtype=int)
    dates = rows["race_date"].to_numpy()
    counts = np.zeros((len(days), 216))
    for k in np.unique(ids):
        counts[:, k] = np.searchsorted(dates[ids == k], days, side="left")
    hits = np.take_along_axis(counts, lane[:, ORDER] @ code, axis=1).reshape(-1, 6, 5, 4)
    # Smooth each of the twenty orders under a possible winner.
    weights = hits + 2
    return (weights / weights.sum((2, 3), keepdims=True) / 6).reshape(-1, 120)


def features(frame, stats, formation):
    base = design(frame, stats, formation)
    lane = courses(frame)
    x = matrix(frame, original=True)
    st = formation[:, 8:14]

    def z(key):
        return x[:, :, 6 + (BASE + TIMES).index(key)]

    turn = -z("turn_time_sec")
    speed = -z("straight_time_sec")

    def build(c, raw):
        i = np.arange(6).reshape((6,) + (1,) * (c.ndim - 1))
        gap = lane[:, c] - lane[:, i]
        timing = (st[:, i] - st[:, c]) / 0.03
        close = np.exp(-abs(timing))
        values = [
            z("national_win_rate")[:, c],
            z("motor_top_2_percent")[:, c],
            -z("average_st")[:, c],
            -z("exhibition_time_sec")[:, c],
        ]
        for role in [gap <= -2, gap == -1, gap == 1, gap >= 2]:
            values.extend(
                [
                    role,
                    role * timing,
                    role * close,
                    role * turn[:, c],
                    role * speed[:, c],
                    role * z("national_win_rate")[:, c],
                ]
            )
        if c.ndim == 3:
            s = SECOND[:, :, None]
            left = lane[:, s] - lane[:, i]
            same = gap * left > 0
            adjacent = abs(gap - left) == 1
            values.extend(
                [
                    same,
                    same & adjacent,
                    same & (abs(gap) < abs(left)),
                    (left < 0) & (gap > 0),
                    (left > 0) & (gap < 0),
                    (left < 0) & (gap < 0) & (gap > left),
                    (left > 0) & (gap > left),
                    adjacent * (st[:, s] - st[:, c]) / 0.03,
                    same * (turn[:, c] - turn[:, s]),
                    same * (speed[:, c] - speed[:, s]),
                ]
            )
        return np.concatenate([raw, np.stack(values, axis=-1)], axis=-1)

    return build(SECOND, base[0]), build(THIRD, base[1])


def fit(prior, x, orders, penalty=80.0):
    """Fit on makurizashi races only. Orders are 1-based boat numbers."""
    lookup = {tuple(t): k for k, t in enumerate(ORDER + 1)}
    if not len(prior) or len(prior) != len(orders) or penalty <= 0:
        raise ValueError("invalid races")
    i, j, k = np.unravel_index([lookup[tuple(row)] for row in orders], (6, 5, 4))
    p = prior.reshape(-1, 6, 5, 4)
    n = np.arange(len(p))

    def solve(base, data, target):
        offset = np.log(base)

        def objective(w):
            lp = log_softmax(offset + data @ w, axis=1)
            err = np.exp(lp)
            err[n, target] -= 1
            return -lp[n, target].sum() + penalty * (w @ w) / 2, np.einsum(
                "nc,ncf->f", err, data
            ) + penalty * w

        result = minimize(objective, np.zeros(data.shape[-1]), jac=True, method="L-BFGS-B")
        if not result.success:
            raise ValueError(result.message)
        return result.x

    return Follow(solve(p[n, i].sum(-1), x[0][n, i], j), solve(p[n, i, j], x[1][n, i, j], k))
