"""Prior-day racer form outside Tamagawa and local conditional-place calibration."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from boatrace_predictor.models.tamagawa import ORDER
from boatrace_predictor.models.tamagawa_places import SECOND, THIRD


def national_rates(local, other):
    if set(other["stadium_number"]) != set(range(1, 25)) - {5}:
        raise ValueError("expected all 23 non-Tamagawa venues")
    if other.select("race_id", "entry_number").is_duplicated().any():
        raise ValueError("duplicate result")
    history = other.filter(
        pl.col("actual_course").is_between(1, 6),
        pl.col("racer_number") > 0,
        pl.col("place_code").is_not_null(),
    ).rename({"actual_course": "course"})
    query = local.sort("race_date")
    for group, prefix in [(["course"], "away_pool"), (["course", "racer_number"], "away")]:
        names = [prefix + s for s in ("_n", "_2", "_3")]
        daily = (
            history.group_by(*group, "race_date")
            .agg(
                pl.len().alias(names[0]),
                *[(pl.col("place_code") == i).sum().alias(names[i - 1]) for i in [2, 3]],
            )
            .sort("race_date")
            .with_columns(pl.col(names).cum_sum().over(group))
        )
        query = query.join_asof(
            daily, on="race_date", by=group, allow_exact_matches=False, check_sortedness=False
        ).with_columns(pl.col(names).fill_null(0))
    for i in (2, 3):
        avg = (pl.col(f"away_pool_{i}") + 1) / (pl.col("away_pool_n") + 6)
        rate = (pl.col(f"away_{i}") + 24 * avg) / (pl.col("away_n") + 24)
        combined = (pl.col(f"personal_{i}") + 12 * rate) / (pl.col("personal_n") + 12)
        query = query.with_columns(
            (rate - avg).alias(f"away_edge{i}"),
            (combined - rate).alias(f"local_diff{i}"),
            combined.alias(f"combined{i}"),
        )
    return query.sort("race_id", "entry_number")


def features(frame, mode):
    names = {
        "local": ["edge"],
        "away": ["away_edge"],
        "joint": ["away_edge", "local_diff"],
        "pooled": ["combined"],
    }[mode]
    x = frame.select([f"{s}{k}" for s in names for k in (2, 3)]).to_numpy()
    if (
        len(x) % 6
        or not np.isfinite(x).all()
        or not np.array_equal(
            frame["entry_number"].to_numpy(), np.tile(np.arange(1, 7), len(x) // 6)
        )
    ):
        raise ValueError("invalid racer form")
    return x.reshape(-1, 6, x.shape[1]) * 10


@dataclass
class Correction:
    coef: np.ndarray

    @classmethod
    def fit(cls, prior, x, rows, penalty):
        if (
            set(rows["split"]) != {"validation"}
            or {d.year for d in rows["race_date"]} != {2025}
            or not penalty > 0
            or len(rows) != len(x)
            or len(prior) != len(x)
        ):
            raise ValueError("expected aligned 2025 validation data")
        tickets = {"-".join(map(str, t)): i for i, t in enumerate(ORDER + 1)}
        i, j, k = np.unravel_index([tickets[t] for t in rows["actual"]], (6, 5, 4))
        n = np.arange(len(rows))
        p = prior.reshape(-1, 6, 5, 4)

        def fit_stage(base, design, target):
            logits = np.log(base)

            def objective(w):
                lp = log_softmax(logits + design @ w, axis=1)
                error = np.exp(lp)
                error[n, target] -= 1
                return -lp[n, target].sum() + penalty * (w @ w) / 2, np.einsum(
                    "nc,ncf->f", error, design
                ) + penalty * w

            result = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
            if not result.success:
                raise ValueError(result.message)
            return result.x

        return cls(
            np.stack(
                [
                    fit_stage(p[n, i].sum(-1), x[n[:, None], SECOND[i]], j),
                    fit_stage(p[n, i, j], x[n[:, None], THIRD[i, j]], k),
                ]
            )
        )

    def predict(self, prior, x):
        p = prior.reshape(-1, 6, 5, 4)
        pair = p.sum(-1)
        win = pair.sum(-1)
        second = softmax(np.log(pair) + (x @ self.coef[0])[:, SECOND], axis=-1)
        third = softmax(np.log(p) + (x @ self.coef[1])[:, THIRD], axis=-1)
        return (win[:, :, None, None] * second[..., None] * third).reshape(-1, 120)
