"""Venue-relative thermal history and conditional second/third mixture weights."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from boatrace_predictor.models.tamagawa import KEY
from boatrace_predictor.models.tamagawa_chase import _prior
from boatrace_predictor.models.tamagawa_follow import courses
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD

DATE = "race_date"
VENUE = "stadium_number"
RACER = "racer_number"
TEMP = "water_temperature_c"
TURN = "turn_time_sec"


def cooling(weather):
    t = weather.with_columns(pl.col(TEMP).cast(pl.Float64))
    daily = (
        t.group_by(VENUE, DATE)
        .agg(pl.col(TEMP).mean().alias("avg"))
        .sort(VENUE, DATE)
        .with_columns(
            pl.col("avg").shift(1).rolling_mean(7, min_samples=1).over(VENUE).alias("prior")
        )
    )
    return t.join(
        daily.select(VENUE, DATE, "prior"), on=[VENUE, DATE], validate="m:1"
    ).with_columns((pl.col("prior") - pl.col(TEMP)).alias("drop"))


def turn_score():
    time = pl.when(pl.col(TURN) > 0).then(pl.col(TURN).cast(pl.Float64))
    return (
        pl.when(time.count().over("race_id") == 6)
        .then(
            ((time.mean().over("race_id") - time) / time.std().over("race_id").clip(0.01)).clip(
                -3, 3
            )
        )
        .alias("speed")
    )


def history(frame, raw, weather, turn):
    if set(weather.filter(pl.col(TEMP).is_not_null())[VENUE]) != set(range(1, 25)):
        raise ValueError("water history needs all 24 venues")
    keys = [VENUE, DATE, "race_id"]
    obs = cooling(weather.select(*keys, TEMP))
    t = turn.select(*keys, "entry_number", TURN).with_columns(turn_score())
    base = (
        raw.select(*keys, "entry_number", RACER, "actual_course", "place_code")
        .filter(
            pl.col("actual_course").is_between(1, 6),
            pl.col(RACER) > 0,
            pl.col("place_code").is_not_null(),
        )
        .join(obs.select(*keys, TEMP, "drop"), on=keys, how="left", validate="m:1")
    )
    season = ((pl.col(DATE).dt.month() % 12) // 3).alias("season")
    band = (pl.col(TEMP).cast(pl.Float64) / 5).floor().cast(pl.Int32).alias("band")
    base = base.with_columns(
        season,
        band,
        course=pl.col("actual_course"),
        n=pl.lit(1, dtype=pl.Int64),
        p2=(pl.col("place_code") == 2).cast(pl.Int64),
        p3=(pl.col("place_code") == 3).cast(pl.Int64),
    )
    # Current Tamagawa readings come from the existing preview selector.
    ordered = frame.sort(KEY)
    q = ordered.select(*KEY, DATE, VENUE, RACER, TEMP, TURN).with_columns(
        season, band, turn_score(), course=pl.Series(courses(ordered).ravel())
    )
    q = q.join(obs.select(*keys, "prior"), on=keys, how="left", validate="m:1").with_columns(
        (pl.col("prior") - pl.col(TEMP).cast(pl.Float64)).alias("drop")
    )
    for tag, group, part in [
        ("normal", ["course"], base),
        ("season", ["course", "season"], base),
        ("water", ["course", "band"], base.filter(pl.col("band").is_not_null())),
        ("cold", ["course"], base.filter(pl.col(TEMP) <= 15)),
    ]:
        for label, by in [("pool", group), ("own", [*group, RACER])]:
            q = _prior(q, part, by, ["n", "p2", "p3"], tag + "_" + label + "_")
        for k in ["p2", "p3"]:
            mean = (pl.col(tag + "_pool_" + k) + 1) / (pl.col(tag + "_pool_n") + 6)
            n = pl.col(tag + "_own_n")
            q = q.with_columns(
                ((pl.col(tag + "_own_" + k) - mean * n) / (n + 15) * 10).alias(tag + "_" + k)
            )
    h = base.join(
        t.select(*keys, "entry_number", "speed"),
        on=[*keys, "entry_number"],
        how="inner",
        validate="1:1",
    ).filter(pl.col("speed").is_not_null())
    for tag, part in [("turn", h), ("cool", h.filter(pl.col("drop") >= 1))]:
        q = _prior(q, part, [RACER], ["n", "speed"], tag + "_")
        q = q.with_columns(
            (pl.col(tag + "_speed") / (pl.col(tag + "_n") + 10)).alias(tag + "_edge")
        )
    return q.sort(KEY)


def features(frame, stats):
    h = frame.select(KEY).join(stats, on=KEY, how="left", maintain_order="left", validate="1:1")

    def a(col, default=0.0):
        return h[col].cast(pl.Float64).fill_null(default).to_numpy().reshape(-1, 6)

    cold = np.clip((20 - a(TEMP, 20)) / 5, 0, 2)
    drop = np.clip(a("drop") / 2, 0, 2)
    cooling_edge = a("cool_edge") - a("turn_edge")
    x = [
        a("turn_edge"),
        a("cool_edge") * drop,
        cooling_edge * drop,
        a("speed") * drop,
        a("speed") * cold,
        drop * cooling_edge * a("speed"),
    ]
    for k in ["p2", "p3"]:
        norm = a("normal_" + k)
        x.extend(
            [
                norm,
                a("water_" + k),
                a("season_" + k),
                cold * (a("cold_" + k) - norm),
                a("water_" + k) * drop,
                a("season_" + k) * a("water_" + k),
            ]
        )
    values = np.stack(x, axis=-1)
    meta = np.column_stack(
        [
            np.ones(len(x[0])),
            cold[:, 0],
            drop[:, 0],
            a("speed").std(1),
            np.log1p(a("water_own_n")).mean(1) / 3,
            np.log1p(a("cool_n")).mean(1) / 3,
            cooling_edge.std(1) * 5,
            a("water_p2").std(1),
            a("water_p3").std(1),
            h[DATE].dt.month().is_between(9, 11).to_numpy()[::6],
            h[TURN].is_null().to_numpy().reshape(-1, 6).any(1),
        ]
    )
    if not np.isfinite(values).all() or not np.isfinite(meta).all():
        raise ValueError("invalid water history")
    return (values[:, SECOND], values[:, THIRD]), meta


def parts(p):
    q = p.reshape(-1, 6, 5, 4)
    pair = q.sum(3)
    return pair / pair.sum(2, keepdims=True), q / pair[..., None]


def mix(p, cond, weights):
    if weights.shape != (len(p), 2) or not ((weights >= 0) & (weights <= 1)).all():
        raise ValueError("invalid weights")
    s, t = parts(p)
    s = s + weights[:, 0, None, None] * (cond[0] - s)
    t = t + weights[:, 1, None, None, None] * (cond[1] - t)
    win = p.reshape(-1, 6, 20).sum(2)
    return (win[:, :, None, None] * s[..., None] * t).reshape(-1, 120)


@dataclass
class Gate:
    center: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    @classmethod
    def fit(cls, p, cond, meta, actual, penalty=3.0):
        center = meta.mean(0)
        center[0] = 0
        scale = meta.std(0).clip(0.15)
        scale[0] = 1
        x = ((meta - center) / scale).clip(-3, 3)
        n = np.arange(len(p))
        i, j, k = np.unravel_index(actual, (6, 5, 4))
        weights = []
        for stage, idx in enumerate([(n, i, j), (n, i, j, k)]):
            base = parts(p)[stage][idx]
            delta = cond[stage][idx] - base

            def objective(w, base=base, delta=delta):
                a = expit(x @ w)
                prob = base + a * delta
                return -np.log(prob).sum() + penalty * (w @ w) / 2, penalty * w - x.T @ (
                    a * (1 - a) * delta / prob
                )

            fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
            if not fit.success:
                raise ValueError(fit.message)
            weights.append(fit.x)
        return cls(center, scale, np.column_stack(weights))

    def predict(self, meta):
        return expit(((meta - self.center) / self.scale).clip(-3, 3) @ self.coef)
