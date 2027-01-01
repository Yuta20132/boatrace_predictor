"""Winning techniques for boats 3–5. Attempts are not observed."""

from dataclasses import dataclass

import numpy as np
import polars as pl

from boatrace_predictor.models.tamagawa import BASE, KEY, TIMES, matrix
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_tactics import LABELS, classifier, distribution

TECHNIQUES = ("まくり", "まくり差し")


def form(entries, raw):
    if set(raw["stadium_number"]) != set(range(1, 25)):
        raise ValueError("expected 24 venues")
    valid = (
        raw.group_by("race_id")
        .agg(
            pl.len().alias("n"),
            pl.col("entry_number").n_unique().alias("boats"),
            (pl.col("place_code") == 1).sum().alias("wins"),
            pl.col("technique_label").n_unique().alias("labels"),
        )
        .filter(pl.col("n") == 6, pl.col("boats") == 6, pl.col("wins") == 1, pl.col("labels") == 1)
    )
    hist = (
        raw.join(valid.select("race_id"), on="race_id", how="semi")
        .filter(
            pl.col("racer_number") > 0,
            pl.col("actual_course").is_between(1, 6),
            pl.col("technique_label").is_in(LABELS),
        )
        .select(
            "race_date",
            "racer_number",
            "entry_number",
            "stadium_number",
            n=pl.lit(1, dtype=pl.Int64),
            course=pl.col("actual_course"),
            **{
                k: ((pl.col("place_code") == 1) & (pl.col("technique_label") == label)).cast(
                    pl.Int64
                )
                for k, label in zip(["m", "ms"], TECHNIQUES, strict=True)
            },
        )
    )
    q = (
        entries.select(*KEY, "race_date", "racer_number")
        .sort(KEY)
        .with_columns(course=pl.Series(courses(entries.sort(KEY)).ravel()))
    )
    for group, prefix in [
        (["course"], "pool_"),
        (["racer_number"], "all_"),
        (["course", "racer_number"], "own_"),
    ]:
        q = _prior(q, hist, group, ["n", "m", "ms"], prefix)
    for k in ["m", "ms"]:
        avg = (pl.col("pool_" + k) + 1) / (pl.col("pool_n") + 24)
        q = q.with_columns(
            ((pl.col("own_" + k) + 32 * avg) / (pl.col("own_n") + 32)).alias(k + "_rate"),
            ((pl.col("all_" + k) + 1) / (pl.col("all_n") + 24)).alias(k + "_overall"),
        )
    ratio = (pl.col("pool_ms") + 1) / (pl.col("pool_ms") + pl.col("pool_m") + 2)
    q = q.with_columns(
        ((pl.col("own_ms") + 8 * ratio) / (pl.col("own_m") + pl.col("own_ms") + 8)).alias("share")
    )
    return q.sort(KEY), hist


def design(f, formation, stats):
    x = matrix(f, original=True)
    if len(x) != len(formation) or not np.isfinite(formation).all():
        raise ValueError("unaligned formation")
    hist = f.select(KEY).join(stats, on=KEY, how="left", validate="1:1", maintain_order="left")

    def z(k):
        return x[:, :, 6 + (BASE + TIMES).index(k)]

    st = formation[:, 8:14]
    speed = -z("straight_time_sec")
    turn = -z("turn_time_sec")
    idx = np.arange(2, 5)
    gap = st[:, idx - 1] - st[:, idx]
    lane = courses(f)
    values = [
        lane[:, idx],
        gap,
        st[:, 0, None] - st[:, idx],
        st[:, 1, None] - st[:, idx],
        speed[:, idx] - speed[:, idx - 1],
        turn[:, idx] - turn[:, idx - 1],
        turn[:, idx] - turn[:, 0, None],
        turn[:, idx] - speed[:, idx],
        gap * speed[:, idx],
        formation[:, 0, None] * turn[:, idx],
        (st[:, 1, None] - st[:, 0, None]) * turn[:, idx],
    ]
    for a in [
        speed,
        turn,
        -z("lap_time_sec"),
        z("national_win_rate"),
        z("motor_top_2_percent"),
        z("average_st"),
    ]:
        values.extend([a[:, idx], a[:, idx] - a[:, 0, None]])
    for k in ["m_rate", "ms_rate", "share", "m_overall", "ms_overall"]:
        values.append(hist[k].to_numpy().reshape(-1, 6)[:, idx])
    values.append(np.broadcast_to(formation[:, 0, None], gap.shape))
    return np.stack(values, axis=2)


@dataclass
class Attack:
    winner: object
    split: object

    @classmethod
    def fit(cls, x, winners, methods):
        y = np.asarray(winners)
        ms = np.asarray(methods)
        ok = np.isin(y, [3, 4, 5]) & np.isin(ms, TECHNIQUES)
        if not ok.any() or len(x) != len(y):
            raise ValueError("missing attack races")
        lanes = y[ok] - 3
        candidate = x[ok, lanes]
        hot = np.eye(3)[lanes]
        # Interactions allow the relationship with the inner boat to vary by lane.
        features = np.column_stack(
            [candidate, hot, (candidate[:, None, :6] * hot[:, :, None]).reshape(len(hot), -1)]
        )
        return cls(
            classifier(0.003).fit(x.reshape(len(x), -1), np.where(ok, y - 2, 0)),
            classifier(0.01).fit(features, (ms[ok] == TECHNIQUES[1]).astype(int)),
        )

    def predict(self, x):
        win = distribution(self.winner, x.reshape(len(x), -1), 4)[:, 1:]
        share = []
        for i in range(3):
            hot = np.broadcast_to(np.eye(3)[i], (len(x), 3))
            features = np.column_stack(
                [x[:, i], hot, (x[:, i, None, :6] * hot[:, :, None]).reshape(len(x), -1)]
            )
            share.append(self.split.predict_proba(features)[:, 1])
        return win, np.stack(share, axis=1)


def redistribute(prior, qm, qs, win, share, a, b):
    """Scale the six targeted outcomes jointly; retain relative odds elsewhere."""
    if (
        not 0 <= a <= 1
        or not 0 <= b <= 1
        or not (win.sum(1) < 1).all()
        or not ((win >= 0) & (share >= 0) & (share <= 1)).all()
    ):
        raise ValueError("invalid probabilities or weights")
    mass = prior.reshape(-1, 6, 20).sum(2)
    m, s = mass * qm, mass * qs
    old = m[:, 2:5] + s[:, 2:5]
    new = (1 - a) * old + a * win
    ratio = (1 - b) * s[:, 2:5] / old.clip(1e-15) + b * share
    scale = (1 - new.sum(1, keepdims=True)) / (1 - old.sum(1, keepdims=True))
    rest = mass * scale
    rest[:, 2:5] += new - old * scale
    m *= scale
    s *= scale
    m[:, 2:5] = new * (1 - ratio)
    s[:, 2:5] = new * ratio
    p = prior.reshape(-1, 6, 20) * (rest / mass)[:, :, None]
    return p.reshape(-1, 120), m / rest, s / rest
