"""Tamagawa escape scenarios and previous-day racer/course form."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, KEY, TIMES, matrix
from boatrace_predictor.models.tamagawa_places import _conditional, _fit

DATE = "race_date"
RACER = "racer_number"


def course_rates(entries, results):
    """Historical replay only. Past actual courses, today's exhibition or lane."""
    rows = entries.select(*KEY, DATE, RACER, "exhibition_course", "finish_place", "is_trainable")
    if rows.select(KEY).is_duplicated().any():
        raise ValueError("duplicate entries")
    hist = (
        rows.filter("is_trainable")
        .join(results.select(*KEY, "actual_course"), on=KEY, validate="1:1")
        .filter(pl.col("actual_course").is_between(1, 6), pl.col(RACER) > 0)
        .with_columns(course=pl.col("actual_course").cast(pl.Int64))
    )
    query = rows.select(
        *KEY,
        DATE,
        RACER,
        course=pl.when(pl.col("exhibition_course").is_between(1, 6))
        .then(pl.col("exhibition_course"))
        .otherwise(pl.col("entry_number"))
        .cast(pl.Int64),
    ).sort(DATE)
    for group, prefix in [(["course"], "pool"), ([RACER, "course"], "personal")]:
        cols = [prefix + s for s in ("_n", "_2", "_3")]
        daily = (
            hist.group_by(*group, DATE)
            .agg(
                pl.len().alias(cols[0]),
                *[(pl.col("finish_place") == i).sum().alias(cols[i - 1]) for i in [2, 3]],
            )
            .sort(DATE)
            .with_columns(pl.col(cols).cum_sum().over(group))
        )
        query = query.join_asof(
            daily, on=DATE, by=group, allow_exact_matches=False, check_sortedness=False
        ).with_columns(pl.col(cols).fill_null(0))
    for i in (2, 3):
        prior = (pl.col(f"pool_{i}") + 1) / (pl.col("pool_n") + 6)
        rate = (pl.col(f"personal_{i}") + 12 * prior) / (pl.col("personal_n") + 12)
        query = query.with_columns(rate.alias(f"rate{i}"), (rate - prior).alias(f"edge{i}"))
    return query.sort(KEY)


def context(frame):
    x = matrix(frame, original=True)

    def z(name):
        return x[:, :, 6 + (BASE + TIMES).index(name)]

    tempo = -(z("average_st") + z("exhibition_st")) / 2
    turn = -(z("turn_time_sec") + z("lap_time_sec")) / 2
    drive = (z("motor_top_2_percent") - z("straight_time_sec") - z("exhibition_time_sec")) / 3
    score = tempo + turn + drive + z("national_win_rate")
    # Most competitive challenger among lanes 2, 3, 4 and 5-6.
    group = np.minimum(score[:, 1:].argmax(1), 3)
    style = np.eye(4)[group]
    local = np.stack([tempo, turn, drive, z("national_win_rate")], axis=-1)
    interactions = (
        style[:, None, :, None] * np.concatenate([x[:, :, :6], local], axis=2)[:, :, None, :]
    ).reshape(len(x), 6, -1)
    return group, interactions


def design(frame, split, rates):
    x = matrix(frame, original=True)
    if split:
        x = np.concatenate([x, context(frame)[1]], axis=2)
    if rates:
        history = frame.select("edge2", "edge3", "rate2", "rate3").to_numpy().reshape(len(x), 6, 4)
        if not np.isfinite(history).all():
            raise ValueError("missing course rates")
        x = np.concatenate([x, history * 10], axis=2)
    return x


@dataclass
class Escape:
    second: np.ndarray
    third: np.ndarray
    split: bool
    rates: bool

    @classmethod
    def fit(cls, frame, orders, methods, places, split=True, rates=True):
        mask = np.asarray(methods) == "逃げ"
        x = design(frame, split, rates)[mask]
        y = np.asarray(orders)[mask] - 1
        if (
            not len(x)
            or len(y) != len(x)
            or not np.isin(y, np.arange(6)).all()
            or (np.diff(np.sort(y, axis=1)) == 0).any()
        ):
            raise ValueError("invalid escape orders")
        fitted = []
        for place, base in enumerate([places.second[1], places.third[1]], 1):
            width = len(base) - 36 * place
            center = np.r_[base[:width], np.zeros(x.shape[-1] - width), base[width:]]
            fitted.append(_fit(x, y, place, 80.0, center))
        return cls(*fitted, split, rates)

    def predict(self, frame):
        x = design(frame, self.split, self.rates)
        return _conditional(x, self.second, 1), _conditional(x, self.third, 2)


def combine(prior, escape, prob, a, b):
    if (
        not (0 <= a <= 1 and 0 <= b <= 1)
        or prob.shape != (len(prior), 6)
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("invalid escape weights")
    p = prior.reshape(-1, 6, 5, 4)
    pair = p.sum(3)
    win = pair.sum(2)
    s, t = escape
    second = pair / win[:, :, None]
    third = p / pair[:, :, :, None]
    q = prob[:, :, None]
    posterior = q * s / (q * s + (1 - q) * second)
    mixed = second + a * q * (s - second)
    last = third + b * posterior[..., None] * (t - third)
    return (win[:, :, None, None] * mixed[..., None] * last).reshape(-1, 120)
