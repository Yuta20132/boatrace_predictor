"""As-of regime estimates and environment-dependent trifecta calibration."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from boatrace_predictor.features.weather import add_wind_components
from boatrace_predictor.models.tamagawa import ORDER


def environment(entries):
    # Only completed earlier dates may signal a reset. A zero-rate meet spans days.
    work = add_wind_components(entries)
    days = (
        work.group_by("race_date")
        .agg(
            ((pl.len() >= 36) & pl.col("motor_top_2_percent").eq(0).fill_null(False).all()).alias(
                "zero"
            )
        )
        .sort("race_date")
    )
    resets = []
    for day, zero in days.iter_rows():
        if zero and (not resets or (day - resets[-1]).days > 180):
            resets.append(day)
    dates = work["race_date"].to_numpy().astype("datetime64[D]")
    starts = np.array(resets, dtype="datetime64[D]")
    generation = np.searchsorted(starts, dates, side="left")
    age = (dates - np.r_[np.datetime64("NaT", "D"), starts][generation]).astype("timedelta64[D]")
    work = work.with_columns(
        era=pl.Series(generation), age=pl.Series(age.astype(float))
    ).with_columns(pl.when(pl.col("era") > 0).then(pl.col("age")).alias("age"))
    # Include the first zero-rate day in subsequent counts, never today's results.
    obs = work.with_columns(era=pl.Series(np.searchsorted(starts, dates, side="right")))
    by = ["era", "motor_number"]
    runs = (
        obs.group_by(*by, "race_date")
        .len()
        .sort("race_date")
        .with_columns(runs=pl.col("len").cum_sum().over(by).cast(pl.Float64))
    )
    work = work.sort("race_date").join_asof(
        runs, on="race_date", by=by, allow_exact_matches=False, check_sortedness=False
    )
    cols = ["wind_speed_mps", "tailwind_mps", "crosswind_mps", "water_temperature_c", "age"]
    return work.group_by("race_id", "race_date").agg(
        pl.col(cols).first(),
        pl.col("runs").fill_null(0).mean().alias("avg_runs"),
        pl.col("motor_top_2_percent").std().alias("motor_sd"),
    ).sort("race_date", "race_id"), resets


def design(env):
    def val(name, default):
        a = env[name].to_numpy().astype(float)
        return np.where(np.isfinite(a), a, default)

    phase = (env["race_date"].dt.ordinal_day().to_numpy() - 1) * (2 * np.pi / 365.25)
    temp = (val("water_temperature_c", 20) - 20) / 10
    speed = val("wind_speed_mps", 2)
    tail = val("tailwind_mps", 0) / 3
    cross = val("crosswind_mps", 0) / 3
    age = val("age", 180)
    return np.column_stack(
        [
            np.ones(len(env)),
            np.sin(phase),
            np.cos(phase),
            temp,
            temp**2,
            (speed - 2) / 3,
            tail,
            cross,
            abs(cross),
            tail * temp,
            (age - 180) / 180,
            (age < 60).astype(float),
            (val("avg_runs", 80) - 80) / 100,
            (val("motor_sd", 7) - 7) / 12,
        ]
    ).clip(-3, 3)


def _stages(p):
    if p.ndim != 2 or p.shape[1] != 120 or not (p > 0).all() or not np.allclose(p.sum(1), 1):
        raise ValueError("expected positive ticket probabilities")
    a = p.reshape(-1, 6, 5, 4)
    return a.sum((2, 3)), a.sum(3), a


def _terms(base, boats):
    log = np.log(base)
    centered = log - log.mean(-1, keepdims=True)
    return log, np.stack([centered, np.broadcast_to((2.5 - boats) / 2.5, base.shape)], axis=-1)


BOATS = [np.arange(6), ORDER[::4, 1].reshape(6, 5), ORDER[:, 2].reshape(6, 5, 4)]


@dataclass
class Calibration:
    coef: np.ndarray

    @classmethod
    def fit(cls, p, env, actual, penalty=600.0, *, group="full"):
        x = design(env)
        # Leave the intercept penalty unchanged in each ablation.
        groups = {
            "constant": [],
            "season": [1, 2],
            "weather": list(range(3, 10)),
            "motor": list(range(10, 14)),
            "full": list(range(1, 14)),
        }
        x[:, ~np.isin(np.arange(x.shape[1]), [0, *groups[group]])] = 0
        if len(x) != len(p) or len(actual) != len(p) or penalty <= 0:
            raise ValueError("invalid calibration data")
        idx = np.unravel_index(actual, (6, 5, 4))
        n = np.arange(len(x))
        weights = []
        for stage, base in enumerate(_stages(p)):
            log, h = _terms(base, BOATS[stage])
            prefix = (n, *idx[:stage])
            offset = log[prefix]
            features = h[prefix]
            target = idx[stage]

            def objective(flat, offset=offset, features=features, target=target):
                w = flat.reshape(-1, 2)
                lp = log_softmax(offset + np.einsum("nkj,nj->nk", features, x @ w), axis=1)
                err = np.exp(lp)
                err[n, target] -= 1
                grad = x.T @ np.einsum("nk,nkj->nj", err, features)
                return -lp[n, target].sum() + penalty * (
                    flat @ flat
                ) / 2, grad.ravel() + penalty * flat

            opt = minimize(objective, np.zeros(2 * x.shape[1]), jac=True, method="L-BFGS-B")
            if not opt.success:
                raise ValueError(opt.message)
            weights.append(opt.x.reshape(-1, 2))
        return cls(np.stack(weights))

    def predict(self, p, env):
        x = design(env)
        if len(x) != len(p):
            raise ValueError("unaligned races")
        parts = []
        for stage, base in enumerate(_stages(p)):
            log, h = _terms(base, BOATS[stage])
            delta = np.einsum("n...j,nj->n...", h, x @ self.coef[stage])
            parts.append(softmax(log + delta, axis=-1))
        return (parts[0][:, :, None, None] * parts[1][:, :, :, None] * parts[2]).reshape(-1, 120)
